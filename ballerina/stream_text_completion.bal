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

// The InvokeModel text-completion formats -> `ai:ChatMessageChunk`:
//
//     Mistral text  {"outputs": [{"text": "...", "stop_reason": null}]}
//     DeepSeek R1   {"choices": [{"text": "...", "stop_reason": null}]}
//
// Each streamed event repeats the buffered body with a partial `text`; the last one has
// the stop reason and Bedrock's invocation metrics. Neither format has tools.
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-mistral-text-completion.html
// https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-deepseek.html

# Decodes one text-completion stream. The event with a stop reason completes it.
class TextCompletionStreamDecoder {
    *StreamChunkDecoder;

    isolated function decode(string eventType, json payload) returns StreamUpdate|ai:Error? {
        map<json> p = payload is map<json> ? payload : {};
        json[]? items = arrField(p, "outputs") ?: arrField(p, "choices");
        string? text = ();
        string? stopReason = ();
        if items is json[] && items.length() > 0 {
            json first = items[0];
            if first is map<json> {
                text = strField(first, "text");
                stopReason = strField(first, "stop_reason") ?: strField(first, "finish_reason");
            }
        }
        StreamUpdate update = contentUpdate(text) ?: {};
        if stopReason is string {
            ai:ChatMessageChunk chunk = update?.chunk ?: {role: ai:ASSISTANT};
            update = finishUpdate(stopReason);
            chunk.finishReason = toFinishReason(stopReason);
            update.chunk = chunk;
        }
        StreamUsage? usage = invocationMetricsUsage(p);
        if usage is StreamUsage {
            update.usage = usage;
        }
        return orNothing(update);
    }
}
