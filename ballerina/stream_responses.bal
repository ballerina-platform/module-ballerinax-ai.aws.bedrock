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

// OpenAI Responses stream events -> `ai:ChatMessageChunk`.
//
// Responses streams the lifecycle of a list of output items rather than deltas of one
// message:
//
//     response.created                          the response object, with its id
//     response.output_item.added                a new `message`, `reasoning` or `function_call` item
//     response.output_text.delta                a text fragment
//     response.function_call_arguments.delta    an argument fragment of a call
//     response.reasoning_text.delta             a fragment of the full reasoning
//     response.reasoning_summary_text.delta     a fragment of the reasoning summary
//     response.completed / .incomplete          the finished response, with `usage`
//
// There is no finish reason: it is derived from the final `status`. A tool call's id and
// name and its arguments arrive on different events, matched by `output_index`.
// https://platform.openai.com/docs/api-reference/responses-streaming

const RESPONSES_EVT_CREATED = "response.created";
const RESPONSES_EVT_OUTPUT_ITEM_ADDED = "response.output_item.added";
const RESPONSES_EVT_OUTPUT_TEXT_DELTA = "response.output_text.delta";
const RESPONSES_EVT_FUNCTION_ARGS_DELTA = "response.function_call_arguments.delta";
const RESPONSES_EVT_REASONING_SUMMARY_DELTA = "response.reasoning_summary_text.delta";
const RESPONSES_EVT_REASONING_TEXT_DELTA = "response.reasoning_text.delta";
const RESPONSES_EVT_COMPLETED = "response.completed";
const RESPONSES_EVT_INCOMPLETE = "response.incomplete";
const RESPONSES_EVT_FAILED = "response.failed";
const RESPONSES_EVT_ERROR = "error";

# Decodes one Responses stream. `response.completed` or `response.incomplete` completes it.
class ResponsesStreamDecoder {
    *StreamChunkDecoder;

    private final ToolIndexMap toolIndex = new;
    // A completed response that called tools finishes with `TOOL_CALLS`, not `STOP`.
    private boolean sawToolCall = false;
    // A model can stream both its full reasoning and a summary of it. The full text is sent;
    // the summary only until the full text starts, so a model that sends just a summary
    // still shows its reasoning.
    private boolean sawReasoningText = false;

    isolated function decode(string eventType, json payload) returns StreamUpdate|ai:Error? {
        map<json> p = payload is map<json> ? payload : {};
        match strField(p, "type") ?: eventType {
            RESPONSES_EVT_CREATED => {
                map<json>? response = mapField(p, "response");
                string? id = response is map<json> ? strField(response, "id") : ();
                return id is string ? {responseId: id} : ();
            }
            RESPONSES_EVT_OUTPUT_ITEM_ADDED => {
                return self.decodeItemAdded(p);
            }
            RESPONSES_EVT_OUTPUT_TEXT_DELTA => {
                return contentUpdate(strField(p, "delta"));
            }
            RESPONSES_EVT_FUNCTION_ARGS_DELTA => {
                string? partial = strField(p, "delta");
                if partial is () || partial == "" {
                    return ();
                }
                int index = self.toolIndex.indexFor(intField(p, "output_index") ?: 0);
                return toolCallUpdate(toolCallChunk(index, arguments = partial));
            }
            RESPONSES_EVT_REASONING_TEXT_DELTA => {
                self.sawReasoningText = true;
                return reasoningUpdate(strField(p, "delta"));
            }
            RESPONSES_EVT_REASONING_SUMMARY_DELTA => {
                return self.sawReasoningText ? () : reasoningUpdate(strField(p, "delta"));
            }
            RESPONSES_EVT_COMPLETED|RESPONSES_EVT_INCOMPLETE => {
                return self.decodeTerminal(p);
            }
            RESPONSES_EVT_FAILED => {
                return modelStreamError(mapField(p, "response") ?: p);
            }
            RESPONSES_EVT_ERROR => {
                return modelStreamError(p);
            }
        }
        // The other lifecycle events restate what a delta already delivered.
        return ();
    }

    // The only event with a call's id and name. `call_id` is what the tool result is sent to.
    private isolated function decodeItemAdded(map<json> p) returns StreamUpdate? {
        map<json>? item = mapField(p, "item");
        if item is () || strField(item, "type") != "function_call" {
            return ();
        }
        self.sawToolCall = true;
        int index = self.toolIndex.indexFor(intField(p, "output_index") ?: 0);
        return toolCallUpdate(toolCallChunk(index, strField(item, "call_id") ?: strField(item, "id"),
                strField(item, "name")));
    }

    private isolated function decodeTerminal(map<json> p) returns StreamUpdate {
        map<json> response = mapField(p, "response") ?: {};
        // The status, or why the response is incomplete. A completed response that called tools
        // ends with `tool_calls`.
        string stopReason = responsesStopReason(response);
        StreamUpdate update = finishUpdate(stopReason == "completed" && self.sawToolCall ? "tool_calls" : stopReason);
        map<json>? usage = mapField(response, "usage");
        StreamUsage? mapped = usage is map<json>
            ? streamUsage(intField(usage, "input_tokens"), intField(usage, "output_tokens"))
            : ();
        if mapped is StreamUsage {
            update.usage = mapped;
        }
        return update;
    }
}

