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

// Anthropic stream events -> `ai:ChatMessageChunk`, on InvokeModelWithResponseStream and
// on the Messages API. The event is named by the payload's `type`.
// https://platform.claude.com/docs/en/build-with-claude/streaming

const ANTHROPIC_EVT_MESSAGE_START = "message_start";
const ANTHROPIC_EVT_CONTENT_BLOCK_START = "content_block_start";
const ANTHROPIC_EVT_CONTENT_BLOCK_DELTA = "content_block_delta";
const ANTHROPIC_EVT_MESSAGE_DELTA = "message_delta";
const ANTHROPIC_EVT_MESSAGE_STOP = "message_stop";
const ANTHROPIC_EVT_ERROR = "error";

# Decodes one Anthropic stream. `message_delta` carries the stop reason and `message_stop`
# ends the message; either completes the answer.
class AnthropicStreamDecoder {
    *StreamChunkDecoder;

    private final ToolIndexMap toolIndex = new;
    private boolean finished = false;

    isolated function decode(string eventType, json payload) returns StreamUpdate|ai:Error? {
        map<json> p = payload is map<json> ? payload : {};
        match strField(p, "type") ?: eventType {
            ANTHROPIC_EVT_MESSAGE_START => {
                return self.decodeMessageStart(p);
            }
            ANTHROPIC_EVT_CONTENT_BLOCK_START => {
                return self.decodeBlockStart(p);
            }
            ANTHROPIC_EVT_CONTENT_BLOCK_DELTA => {
                return self.decodeBlockDelta(p);
            }
            ANTHROPIC_EVT_MESSAGE_DELTA => {
                return self.decodeMessageDelta(p);
            }
            ANTHROPIC_EVT_MESSAGE_STOP => {
                if self.finished {
                    return {completed: true};
                }
                // No `message_delta` stop reason arrived; the final chunk still goes out.
                self.finished = true;
                return finishUpdate(());
            }
            ANTHROPIC_EVT_ERROR => {
                return modelStreamError(p);
            }
        }
        // `ping`, `content_block_stop`, and events added later.
        return ();
    }

    // The message id and the input token count. Nothing for the caller.
    private isolated function decodeMessageStart(map<json> p) returns StreamUpdate? {
        map<json>? message = mapField(p, "message");
        if message is () {
            return ();
        }
        StreamUpdate update = {};
        string? id = strField(message, "id");
        if id is string {
            update.responseId = id;
        }
        map<json>? usage = mapField(message, "usage");
        StreamUsage? mapped = usage is map<json> ? streamUsage(intField(usage, "input_tokens"), ()) : ();
        if mapped is StreamUsage {
            update.usage = mapped;
        }
        return update;
    }

    // Only a `tool_use` block has something to announce: the call's id and name.
    private isolated function decodeBlockStart(map<json> p) returns StreamUpdate? {
        map<json>? block = mapField(p, "content_block");
        if block is () || strField(block, "type") != "tool_use" {
            return ();
        }
        int index = self.toolIndex.indexFor(intField(p, "index") ?: 0);
        return toolCallUpdate(toolCallChunk(index, strField(block, "id"), strField(block, "name")));
    }

    private isolated function decodeBlockDelta(map<json> p) returns StreamUpdate? {
        map<json>? delta = mapField(p, "delta");
        if delta is () {
            return ();
        }
        match strField(delta, "type") {
            "text_delta" => {
                return contentUpdate(strField(delta, "text"));
            }
            "input_json_delta" => {
                string? partial = strField(delta, "partial_json");
                if partial is () || partial == "" {
                    return ();
                }
                int index = self.toolIndex.indexFor(intField(p, "index") ?: 0);
                return toolCallUpdate(toolCallChunk(index, arguments = partial));
            }
            "thinking_delta" => {
                return reasoningUpdate(strField(delta, "thinking"));
            }
        }
        // `signature_delta` is encrypted, not readable text.
        return ();
    }

    // The stop reason and the output token count.
    private isolated function decodeMessageDelta(map<json> p) returns StreamUpdate? {
        map<json>? delta = mapField(p, "delta");
        string? stopReason = delta is map<json> ? strField(delta, "stop_reason") : ();
        StreamUpdate update = {};
        if stopReason is string {
            self.finished = true;
            update = finishUpdate(stopReason);
        }
        map<json>? usage = mapField(p, "usage");
        StreamUsage? mapped = usage is map<json>
            ? streamUsage(intField(usage, "input_tokens"), intField(usage, "output_tokens"))
            : ();
        if mapped is StreamUsage {
            update.usage = mapped;
        }
        return orNothing(update);
    }
}
