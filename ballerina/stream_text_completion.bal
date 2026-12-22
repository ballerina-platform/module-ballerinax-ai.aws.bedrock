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

    // Text before `</think>` is reasoning while this is set; it clears when the tag passes.
    private boolean inReasoning;
    // The end of the text so far that could be the start of `</think>`, held until the next
    // fragment shows whether it is.
    private string held = "";
    // Whether answer text has gone out. After a reasoning opener, the whitespace that
    // follows `</think>` is dropped, as `chat()` trims it.
    private boolean answerStarted;

    # + opensWithReasoning - Whether the prompt opened `<think>`, so the text starts as reasoning
    isolated function init(boolean opensWithReasoning = false) {
        self.inReasoning = opensWithReasoning;
        self.answerStarted = !opensWithReasoning;
    }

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
        ai:ChatMessageChunk chunk = self.split(text ?: "", stopReason is string);
        StreamUpdate update = {};
        if stopReason is string {
            update = finishUpdate(stopReason);
            chunk.finishReason = toFinishReason(stopReason);
        }
        if chunk.length() > 1 {
            update.chunk = chunk;
        }
        StreamUsage? usage = invocationMetricsUsage(p);
        if usage is StreamUsage {
            update.usage = usage;
        }
        return orNothing(update);
    }

    // Splits a fragment into reasoning and answer text. `last` releases any held text.
    private isolated function split(string text, boolean last) returns ai:ChatMessageChunk {
        ai:ChatMessageChunk chunk = {role: ai:ASSISTANT};
        string answer = text;
        if self.inReasoning {
            string s = self.held + text;
            self.held = "";
            int? end = s.indexOf(DEEPSEEK_THINK_END);
            string reasoning;
            if end is int {
                reasoning = s.substring(0, end);
                answer = s.substring(end + DEEPSEEK_THINK_END.length());
                self.inReasoning = false;
            } else {
                int keep = last ? 0 : partialTagLength(s, DEEPSEEK_THINK_END);
                reasoning = s.substring(0, s.length() - keep);
                self.held = s.substring(s.length() - keep);
                answer = "";
            }
            if reasoning != "" {
                chunk.reasoning = reasoning;
            }
        }
        if !self.answerStarted {
            answer = re `^\s+`.replace(answer, "");
        }
        if answer != "" {
            self.answerStarted = true;
            chunk.content = answer;
        }
        return chunk;
    }
}

// The length of the longest end of `text` that is the start of `tag`, but not all of it.
isolated function partialTagLength(string text, string tag) returns int {
    int longest = int:min(text.length(), tag.length() - 1);
    foreach int n in int:range(longest, 0, -1) {
        if text.endsWith(tag.substring(0, n)) {
            return n;
        }
    }
    return 0;
}
