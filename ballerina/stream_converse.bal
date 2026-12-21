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

// ConverseStream events -> `ai:ChatMessageChunk`. Serves every model on the Converse API,
// and Nova on InvokeModelWithResponseStream, whose events are Converse-shaped.
// https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html

const CONVERSE_EVT_MESSAGE_START = "messageStart";
const CONVERSE_EVT_CONTENT_BLOCK_START = "contentBlockStart";
const CONVERSE_EVT_CONTENT_BLOCK_DELTA = "contentBlockDelta";
const CONVERSE_EVT_CONTENT_BLOCK_STOP = "contentBlockStop";
const CONVERSE_EVT_MESSAGE_STOP = "messageStop";
const CONVERSE_EVT_METADATA = "metadata";

# Decodes one ConverseStream response. `messageStop` carries the stop reason and completes
# the answer; the `metadata` event with the token usage follows it.
class ConverseStreamDecoder {
    *StreamChunkDecoder;

    private final ToolIndexMap toolIndex = new;

    isolated function decode(string eventType, json payload) returns StreamUpdate|ai:Error? {
        map<json> p = payload is map<json> ? payload : {};
        match eventType {
            CONVERSE_EVT_CONTENT_BLOCK_START => {
                return self.decodeBlockStart(p);
            }
            CONVERSE_EVT_CONTENT_BLOCK_DELTA => {
                return self.decodeBlockDelta(p);
            }
            CONVERSE_EVT_MESSAGE_STOP => {
                return finishUpdate(strField(p, "stopReason"));
            }
            CONVERSE_EVT_METADATA => {
                map<json>? usage = mapField(p, "usage");
                StreamUsage? mapped = usage is map<json>
                    ? streamUsage(intField(usage, "inputTokens"), intField(usage, "outputTokens"))
                    : ();
                return mapped is StreamUsage ? {usage: mapped} : ();
            }
        }
        // `messageStart` only restates the role, `contentBlockStop` has no counterpart, and an
        // event AWS adds later must not break the stream.
        return ();
    }

    // Only a tool-use block has a start payload: the call's id and name.
    private isolated function decodeBlockStart(map<json> p) returns StreamUpdate? {
        map<json>? 'start = mapField(p, "start");
        map<json>? toolUse = 'start is map<json> ? mapField('start, "toolUse") : ();
        if toolUse is () {
            return ();
        }
        int index = self.toolIndex.indexFor(intField(p, "contentBlockIndex") ?: 0);
        return toolCallUpdate(toolCallChunk(index, strField(toolUse, "toolUseId"), strField(toolUse, "name")));
    }

    // The `delta` has exactly one member: `text`, `toolUse`, `reasoningContent`, or one
    // this connector doesn't surface, such as `citation`.
    private isolated function decodeBlockDelta(map<json> p) returns StreamUpdate? {
        map<json>? delta = mapField(p, "delta");
        if delta is () {
            return ();
        }
        if delta.hasKey("text") {
            return contentUpdate(strField(delta, "text"));
        }
        map<json>? toolUse = mapField(delta, "toolUse");
        if toolUse is map<json> {
            // The arguments, as fragments of a JSON string.
            string? input = strField(toolUse, "input");
            if input is () || input == "" {
                return ();
            }
            int index = self.toolIndex.indexFor(intField(p, "contentBlockIndex") ?: 0);
            return toolCallUpdate(toolCallChunk(index, arguments = input));
        }
        map<json>? reasoning = mapField(delta, "reasoningContent");
        if reasoning is map<json> {
            // `signature` and `redactedContent` are encrypted, not readable text.
            return reasoningUpdate(strField(reasoning, "text"));
        }
        return ();
    }
}
