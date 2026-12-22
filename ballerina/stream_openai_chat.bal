// Copyright (c) 2026 WSO2 LLC. (http://www.wso2.com).
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import ballerina/ai;

// OpenAI `chat.completion.chunk` -> `ai:ChatMessageChunk`. Serves the Chat Completions
// API (SSE), and on InvokeModelWithResponseStream the OpenAI-shaped models (gpt-oss, Qwen,
// DeepSeek V3, Gemma, GLM) and Mistral chat, whose chunks differ only in spelling the
// stop reason `stop_reason`. The events have no name; everything is in the payload.

# Decodes one `chat.completion.chunk` stream. The chunk with a finish reason completes the
# answer; on the Chat Completions API a usage-only chunk and `[DONE]` follow it.
class OpenAIChatStreamDecoder {
    *StreamChunkDecoder;

    // Tool-call indexes whose first fragment has gone out. Some models repeat the id and
    // name on later fragments; they are sent once.
    private final map<boolean> announced = {};
    // The index given to the latest call that came without one, and the next free index for
    // such a call.
    private int lastUnindexed = 0;
    private int nextUnindexed = 0;
    private string? lastUnindexedId = ();

    isolated function decode(string eventType, json payload) returns StreamUpdate|ai:Error? {
        map<json> p = payload is map<json> ? payload : {};
        if p.hasKey("error") {
            return modelStreamError(p);
        }

        StreamUpdate update = {};
        ai:ChatMessageChunk chunk = {role: ai:ASSISTANT};
        json[]? choices = arrField(p, "choices");
        string? stopReason = ();
        if choices is json[] && choices.length() > 0 {
            json first = choices[0];
            if first is map<json> {
                // `message` too: some InvokeModel models send their buffered shape.
                map<json>? delta = mapField(first, "delta") ?: mapField(first, "message");
                if delta is map<json> {
                    self.mapDelta(delta, chunk);
                }
                stopReason = strField(first, "finish_reason") ?: strField(first, "stop_reason");
            }
        }
        if stopReason is string {
            // The last fragment can come with the finish reason.
            update = finishUpdate(stopReason);
            chunk.finishReason = toFinishReason(stopReason);
            update.chunk = chunk;
        } else if chunk.length() > 1 {
            // More than the role: a role-only opener carries nothing for the caller.
            update.chunk = chunk;
        }
        // Usage comes on the last chunk: in `usage` on the Chat Completions API, in Bedrock's
        // invocation metrics on InvokeModel.
        StreamUsage? usage = openAIChatUsage(p) ?: invocationMetricsUsage(p);
        if usage is StreamUsage {
            update.usage = usage;
        }
        string? id = strField(p, "id");
        if id is string {
            update.responseId = id;
        }
        return orNothing(update);
    }

    private isolated function mapDelta(map<json> delta, ai:ChatMessageChunk chunk) {
        string? content = strField(delta, "content");
        if content is string && content != "" {
            chunk.content = content;
        }
        // Reasoning models (DeepSeek, Qwen, gpt-oss) stream their reasoning in its own member.
        string? reasoning = strField(delta, "reasoning_content") ?: strField(delta, "reasoning");
        if reasoning is string && reasoning != "" {
            chunk.reasoning = reasoning;
        }
        json[]? toolCalls = arrField(delta, "tool_calls");
        if toolCalls is () {
            return;
        }
        ai:ToolCallChunk[] calls = [];
        foreach json call in toolCalls {
            if call is map<json> {
                ai:ToolCallChunk? mapped = self.mapToolCall(call);
                if mapped is ai:ToolCallChunk {
                    calls.push(mapped);
                }
            }
        }
        if calls.length() > 0 {
            chunk.toolCalls = calls;
        }
    }

    // `tool_calls[].index` already numbers the tool calls from 0. For a model that leaves it
    // out, a fragment with a new id, or a name and no id, starts the next call; any other
    // fragment continues the latest call. That holds whether the calls arrive together or in
    // separate chunks, and when a model repeats the id on later fragments.
    private isolated function mapToolCall(map<json> call) returns ai:ToolCallChunk? {
        map<json> fn = mapField(call, "function") ?: {};
        int index;
        int? given = intField(call, "index");
        if given is int {
            index = given;
        } else {
            string? callId = strField(call, "id");
            boolean startsACall = callId is string ? callId != self.lastUnindexedId
                : strField(fn, "name") is string;
            if startsACall || self.nextUnindexed == 0 {
                self.lastUnindexed = self.nextUnindexed;
                self.nextUnindexed += 1;
                self.lastUnindexedId = callId;
            }
            index = self.lastUnindexed;
        }
        string key = index.toString();
        boolean first = !self.announced.hasKey(key);
        string? id = first ? strField(call, "id") : ();
        string? name = first ? strField(fn, "name") : ();
        if id is string || name is string {
            self.announced[key] = true;
        }
        ai:ToolCallChunk mapped = toolCallChunk(index, id, name, strField(fn, "arguments"));
        // Only the index: nothing to send.
        return mapped.length() == 1 ? () : mapped;
    }
}

// The OpenAI `usage` object, on the last chunk when `stream_options.include_usage` is set.
// Other chunks send `"usage": null`.
isolated function openAIChatUsage(map<json> payload) returns StreamUsage? {
    map<json>? usage = mapField(payload, "usage");
    if usage is () {
        return ();
    }
    return streamUsage(intField(usage, "prompt_tokens"), intField(usage, "completion_tokens"));
}
