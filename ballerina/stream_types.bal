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
import ballerina/ai.observe;
import ballerina/log;

// Streaming plumbing shared by every API: the event source that hides the wire
// framing, the per-dialect decoder, and the span helpers.
//
// Two wire formats carry the streams:
//  - ConverseStream and InvokeModelWithResponseStream answer AWS's binary event stream
//    (`application/vnd.amazon.eventstream`), framed in `stream_eventstream.bal`.
//  - The Messages, Chat Completions and Responses APIs answer server-sent events
//    (`text/event-stream`) when the body asks for `"stream": true`.
// Above the framing, every dialect is decoded from the same pair: an event name and a
// JSON body.

# One stream event, lifted out of the framing that carried it.
type StreamEvent record {|
    # The event's name: the `:event-type` header on the event stream, the `event:` line on
    # SSE, or `""` where the dialect names its events inside the payload
    string eventType;
    # The event's JSON body
    json payload;
    # Whether the event carries Bedrock's `amazon-bedrock-guardrailAction: INTERVENED`: a
    # guardrail blocked the answer, and the text that follows is the guardrail's own message
    boolean guardrailIntervened = false;
|};

// The event an SSE source returns for the `[DONE]` sentinel, which ends the OpenAI
// dialects' streams. It is not JSON, so it never reaches a decoder.
const STREAM_DONE_EVENT = "[DONE]";

# Reads whole events off a live response, hiding the wire framing.
type StreamEventSource object {
    # Returns the next event.
    #
    # + return - The event, `()` when the response body ends, or an `ai:Error` if reading
    # failed, the framing is malformed, or the service sent an error event
    isolated function next() returns StreamEvent|ai:Error?;

    # Closes the response body. Safe to call more than once.
    #
    # + return - An error if the body could not be closed
    isolated function close() returns error?;
};

# The token counts a stream reports. They go to the span only: `ai:ChatMessageChunk` has
# no usage member.
type StreamUsage record {|
    # Prompt tokens
    int inputTokens?;
    # Completion tokens
    int outputTokens?;
|};

# What one stream event contributes to the response.
type StreamUpdate record {|
    # The chunk to hand to the caller. Absent for events that carry nothing for it
    ai:ChatMessageChunk chunk?;
    # Token counts for the span
    StreamUsage usage?;
    # The provider's own response id
    string responseId?;
    # The provider's stop reason as sent, recorded on the span
    string rawFinishReason?;
    # Whether this event is the model's signal that its answer is complete
    boolean completed = false;
|};

# Converts the events of one response into `StreamUpdate`s. An object, because tool-call
# fragments are matched up across events. One instance per response.
type StreamChunkDecoder object {
    # Decodes one event.
    #
    # + eventType - The event's name; empty where the dialect names its events in the body
    # + payload - The event's JSON body
    # + return - What the event contributes, `()` for an event that contributes nothing, or an
    # `ai:Error` for an error event or a malformed one
    isolated function decode(string eventType, json payload) returns StreamUpdate|ai:Error?;
};

# The event model a route's stream uses. Carried on `ModelConverter.streamDialect`, so it
# is chosen by the same selection that chooses the converter.
enum StreamDialect {
    # ConverseStream events, and Nova on InvokeModelWithResponseStream, whose payloads are
    # Converse-shaped
    CONVERSE_STREAM,
    # Anthropic's events: InvokeModelWithResponseStream and the Messages API
    ANTHROPIC_STREAM,
    # OpenAI `chat.completion.chunk` objects: the Chat Completions API, and the OpenAI-shaped
    # and Mistral chat models on InvokeModelWithResponseStream
    OPENAI_CHAT_STREAM,
    # OpenAI Responses events (`response.output_text.delta`, ...)
    RESPONSES_STREAM,
    # The InvokeModel text-completion formats: Mistral text (`outputs`) and DeepSeek R1
    # (`choices`)
    TEXT_COMPLETION_STREAM,
    # DeepSeek R1 text completion. The prompt opens `<think>`, so the text before `</think>` is
    # the model's reasoning and the text after it the answer
    REASONING_TEXT_COMPLETION_STREAM
}

// Whether an API streams server-sent events rather than AWS's binary event stream.
isolated function streamsSse(ApiFamily api) returns boolean
    => api == MESSAGES || api == CHAT_COMPLETIONS || api == RESPONSES;

// Builds a fresh decoder for one response.
isolated function newStreamDecoder(StreamDialect dialect) returns StreamChunkDecoder {
    match dialect {
        ANTHROPIC_STREAM => {
            return new AnthropicStreamDecoder();
        }
        OPENAI_CHAT_STREAM => {
            return new OpenAIChatStreamDecoder();
        }
        RESPONSES_STREAM => {
            return new ResponsesStreamDecoder();
        }
        TEXT_COMPLETION_STREAM => {
            return new TextCompletionStreamDecoder();
        }
        REASONING_TEXT_COMPLETION_STREAM => {
            return new TextCompletionStreamDecoder(opensWithReasoning = true);
        }
    }
    return new ConverseStreamDecoder();
}

# Maps a dialect's content-block or output-item index onto a tool-call index.
#
# Converse, Anthropic and Responses number content blocks (or output items), and a tool
# call is only one kind of block: an answer with text in block 0 and tool calls in blocks
# 1 and 2 would give the caller tool indexes 1 and 2. `ai:ToolCallChunk.index` numbers
# the tool calls from 0, so each new block index gets the next tool index.
class ToolIndexMap {
    private final map<int> byBlock = {};
    private int next = 0;

    # Returns the tool index for a block index, assigning the next one on first sight.
    #
    # + blockIndex - The dialect's block or item index
    # + return - The tool-call index
    isolated function indexFor(int blockIndex) returns int {
        string key = blockIndex.toString();
        int? existing = self.byBlock[key];
        if existing is int {
            return existing;
        }
        int assigned = self.next;
        self.byBlock[key] = assigned;
        self.next += 1;
        return assigned;
    }
}

// The update, or `()` if it contributes nothing.
isolated function orNothing(StreamUpdate update) returns StreamUpdate? =>
    update?.chunk is () && update?.usage is () && update?.responseId is () && update?.rawFinishReason is ()
        && !update.completed ? () : update;

// A text fragment as an update, or `()` for an absent or empty one.
isolated function contentUpdate(string? text) returns StreamUpdate? =>
    text is string && text != "" ? {chunk: {role: ai:ASSISTANT, content: text}} : ();

// A reasoning fragment as an update, or `()` for an absent or empty one.
isolated function reasoningUpdate(string? text) returns StreamUpdate? =>
    text is string && text != "" ? {chunk: {role: ai:ASSISTANT, reasoning: text}} : ();

// One tool-call fragment as an update.
isolated function toolCallUpdate(ai:ToolCallChunk call) returns StreamUpdate =>
    {chunk: {role: ai:ASSISTANT, toolCalls: [call]}};

// The final chunk of an answer, with the stop reason as sent and its `ai:FinishReason`.
isolated function finishUpdate(string? rawReason) returns StreamUpdate {
    StreamUpdate update = {
        chunk: {role: ai:ASSISTANT, finishReason: toFinishReason(rawReason)},
        completed: true
    };
    if rawReason is string {
        update.rawFinishReason = rawReason;
    }
    return update;
}

// A tool-call fragment. Absent values are left out, and an empty `arguments` string,
// which carries nothing, is dropped.
isolated function toolCallChunk(int index, string? id = (), string? name = (), string? arguments = ())
        returns ai:ToolCallChunk {
    ai:ToolCallChunk call = {index};
    if id is string {
        call.id = id;
    }
    if name is string {
        call.name = name;
    }
    if arguments is string && arguments != "" {
        call.arguments = arguments;
    }
    return call;
}

// Maps any API's stop reason to `ai:FinishReason`, through the same table `chat()` uses
// for its span. A missing or unknown reason, or one that means the model failed
// (`malformed_model_output`), is `OTHER`.
isolated function toFinishReason(string? rawReason) returns ai:FinishReason {
    if rawReason is () {
        return ai:OTHER;
    }
    match finishReason(rawReason) {
        FINISH_STOP => {
            return ai:STOP;
        }
        FINISH_LENGTH => {
            return ai:LENGTH;
        }
        FINISH_TOOL_CALLS => {
            return ai:TOOL_CALLS;
        }
        FINISH_CONTENT_FILTER => {
            return ai:CONTENT_FILTER;
        }
    }
    return ai:OTHER;
}

// A usage record from two optional counts, or `()` when neither is present.
isolated function streamUsage(int? inputTokens, int? outputTokens) returns StreamUsage? {
    if inputTokens is () && outputTokens is () {
        return ();
    }
    StreamUsage usage = {};
    if inputTokens is int {
        usage.inputTokens = inputTokens;
    }
    if outputTokens is int {
        usage.outputTokens = outputTokens;
    }
    return usage;
}

// The token counts Bedrock adds to the last event of an InvokeModelWithResponseStream
// response. For the text-completion and OpenAI-shaped InvokeModel formats it is the only
// usage reported:
//
//     {..., "amazon-bedrock-invocationMetrics": {"inputTokenCount": 12, "outputTokenCount": 34, ...}}
isolated function invocationMetricsUsage(map<json> payload) returns StreamUsage? {
    map<json>? metrics = mapField(payload, "amazon-bedrock-invocationMetrics");
    if metrics is () {
        return ();
    }
    return streamUsage(intField(metrics, "inputTokenCount"), intField(metrics, "outputTokenCount"));
}

// An error event from the model, with its message. The dialects nest the message
// differently: `{"error": {"message", "type"}}`, `{"type": "error", "error": {...}}`, or a
// bare `{"message"}`.
isolated function modelStreamError(json payload) returns ai:Error {
    map<json> p = payload is map<json> ? payload : {};
    map<json> err = mapField(p, "error") ?: p;
    string message = strField(err, "message") ?: strField(p, "message") ?: "unknown error";
    string? kind = strField(err, "type") ?: strField(err, "code");
    return error ai:LlmInvalidResponseError(kind is string && kind != "error"
        ? string `The model's stream returned an error (${kind}): ${message}`
        : string `The model's stream returned an error: ${message}`);
}

# The span of a streamed response: a chat span for `chatAsStream`, a generate-content span
# for `generateAsStream`. A union, because `observe:LlmSpan` has no public `close()`.
type StreamSpan observe:ChatSpan|observe:GenerateContentSpan;

// Closes the span, narrowing to the class that declares `close()`.
isolated function closeSpan(StreamSpan span, error? err = ()) {
    if span is observe:ChatSpan {
        span.close(err);
    } else if span is observe:GenerateContentSpan {
        span.close(err);
    }
}

// Closes the span of a streamed response on a separate strand. Closing a span makes its
// parent the current span of the strand that closes it, so closing it on the strand that
// reads the stream would nest that strand's later spans under the call that opened it.
isolated function closeStreamSpan(StreamSpan span, error? err = ()) {
    future<()> closed = start closeSpan(span, err);
    error? result = wait closed;
    if result is error {
        log:printError("Failed to close the span of a streaming response", result);
    }
}

# A tool call assembled from streamed `ai:ToolCallChunk` fragments that share an `index`.
type StreamedToolCall record {|
    # Index shared by the fragments of the call
    int index;
    # Identifier of the call, from its first fragment
    string id?;
    # Name of the function to call, from its first fragment
    string name?;
    # The JSON-string argument fragments, in the order they arrived
    string[] argumentFragments = [];
|};

// Converts streamed tool calls into the `ai:FunctionCall` values a span records.
// Arguments that are not a JSON object are recorded as empty.
isolated function toFunctionCalls(StreamedToolCall[] calls) returns ai:FunctionCall[] {
    ai:FunctionCall[] result = [];
    foreach StreamedToolCall call in calls {
        string arguments = string:'join("", ...call.argumentFragments);
        map<json>|error parsed = arguments == "" ? {} : arguments.fromJsonStringWithType();
        ai:FunctionCall functionCall = {name: call.name ?: "", arguments: parsed is map<json> ? parsed : {}};
        string? id = call.id;
        if id is string {
            functionCall.id = id;
        }
        result.push(functionCall);
    }
    return result;
}

// Whether an InvokeModel or Chat Completions event says a guardrail blocked the answer, in
// the body field that the buffered decoders read with `invokeGuardrailAction`. Converse
// reports it as the `guardrail_intervened` stop reason instead.
isolated function guardrailIntervened(json payload) returns boolean
    => payload is map<json> && invokeGuardrailAction(payload) == INTERVENED;
