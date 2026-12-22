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
import ballerina/http;
import ballerina/io;
import ballerina/log;
import ballerina/observe as tracing;

// `chatAsStream()` and `generateAsStream()`, shared by every provider class.

# What a provider class knows about its route, as one value that can be handed to the strand
# that opens a stream.
type StreamRoute record {|
    # The API the route calls
    ApiFamily api;
    # The model id sent on the wire
    string wireModelId;
    # The route's converter
    ModelConverter converter;
    # Headers the route adds to every request
    map<string> extraHeaders;
    # The inference parameters
    InferenceParams params;
|};

# Opens a streamed response. A type rather than the class, so tests can use a fake.
type StreamTransport isolated object {
    isolated function openStream(json body, map<string> extraHeaders, boolean sse)
        returns [http:Response, string?]|ai:Error;
};

// The messages are resolved here, on the caller's strand: a prompt is an object, which
// can't be handed to another strand. Resolution can fetch an image URL.
isolated function runChatAsStream(readonly & StreamRoute route, StreamTransport transport,
        ai:ChatMessage[]|ai:ChatUserMessage messages, ai:ChatCompletionFunctions[] tools, string? stop)
        returns stream<ai:ChatMessageChunk, ai:Error?>|ai:Error {
    [string?, ResolvedMessage[]]|ai:Error resolved =
        resolveMessages(messages is ai:ChatUserMessage ? ([messages]) : messages);
    // The span stays open while the stream is read, so it's started on a separate strand.
    // Started on the caller's strand, it would still be the strand's current span when this
    // function returns, and the caller's later spans would be nested under it.
    future<stream<ai:ChatMessageChunk, ai:Error?>|ai:Error> opened = start openChatStream(route, transport,
            resolved is ai:Error ? resolved : resolved.cloneReadOnly(), tools.cloneReadOnly(), stop);
    return wait opened;
}

// The request is built as `generate()` builds it for a `string` result: the prompt as one
// user message, with its images, and no system prompt or tools.
isolated function runGenerateAsStream(readonly & StreamRoute route, StreamTransport transport, ai:Prompt prompt)
        returns stream<string, ai:Error?>|ai:Error {
    ContentPart[]|ai:Error parts = contentToParts(prompt);
    // Started on a separate strand for the same reason as in `runChatAsStream`.
    future<stream<string, ai:Error?>|ai:Error> opened = start openGenerateStream(route, transport,
            parts is ai:Error ? parts : parts.cloneReadOnly());
    return wait opened;
}

// Starts the chat span and opens the stream; `runChatAsStream` runs it on a separate strand.
isolated function openChatStream(readonly & StreamRoute route, StreamTransport transport,
        readonly & [string?, ResolvedMessage[]]|ai:Error resolved, readonly & ai:ChatCompletionFunctions[] tools,
        string? stop) returns stream<ai:ChatMessageChunk, ai:Error?>|ai:Error {
    observe:ChatSpan span = observe:createChatSpan(route.wireModelId);
    span.addProvider(BEDROCK_PROVIDER_NAME);
    if stop is string {
        span.addStopSequence(stop);
    }
    decimal? temperature = route.params?.temperature;
    if temperature is decimal {
        span.addTemperature(temperature);
    }
    if tools.length() > 0 {
        span.addTools(tools);
    }
    if resolved is ai:Error {
        span.close(resolved);
        return resolved;
    }
    [string?, ResolvedMessage[]] [system, rest] = resolved;
    span.addInputMessages(messagesForSpan(system, rest));
    return openChunkStream(route, transport, system, rest, tools, stop, span);
}

// Starts the generate-content span and opens the text stream; `runGenerateAsStream` runs it
// on a separate strand.
isolated function openGenerateStream(readonly & StreamRoute route, StreamTransport transport,
        readonly & ContentPart[]|ai:Error parts) returns stream<string, ai:Error?>|ai:Error {
    observe:GenerateContentSpan span = observe:createGenerateContentSpan(route.wireModelId);
    span.addProvider(BEDROCK_PROVIDER_NAME);
    decimal? temperature = route.params?.temperature;
    if temperature is decimal {
        span.addTemperature(temperature);
    }
    if parts is ai:Error {
        span.close(parts);
        return parts;
    }
    ResolvedUserMessage userMsg = {parts};
    span.addInputMessages(messagesForSpan((), [userMsg]));
    stream<ai:ChatMessageChunk, ai:Error?> chunks =
        check openChunkStream(route, transport, (), [userMsg], [], (), span);
    // Yields the answer text, and ends with an `ai:LlmInvalidGenerationError` if the model
    // stopped at its token limit or its content filter.
    return ai:toTextStream(chunks);
}

// Encodes the request, opens the response and wraps it in a chunk stream, which owns the
// span from then on. Closes the span itself on a failure before that.
isolated function openChunkStream(readonly & StreamRoute route, StreamTransport transport, string? system,
        ResolvedMessage[] messages, ai:ChatCompletionFunctions[] tools, string? stop, StreamSpan span)
        returns stream<ai:ChatMessageChunk, ai:Error?>|ai:Error {
    do {
        // The same body as the buffered call; only how the stream is asked for differs.
        RequestEncoder encode = route.converter.encode;
        json encoded = check encode(system, messages, tools, stop, route.params);
        json body = check withStreamFields(route.api,
                isPathAddressed(route.api) ? encoded : injectModel(encoded, route.wireModelId));
        boolean sse = streamsSse(route.api);
        [http:Response, string?] [response, requestId] = check transport.openStream(body, route.extraHeaders, sse);
        StreamEventSource events = check openEventSource(response, sse, route.api == INVOKE);
        return new stream<ai:ChatMessageChunk, ai:Error?>(new BedrockChunkIterator(events,
                newStreamDecoder(route.converter.streamDialect), span, requestId));
    } on fail ai:Error err {
        closeSpan(span, err);
        return err;
    }
}

// Converse and InvokeModel stream from their own operation. The other APIs stream from the
// same path when the body sets `stream`; Chat Completions reports usage only when asked.
isolated function withStreamFields(ApiFamily api, json body) returns json|ai:Error {
    if !streamsSse(api) {
        return body;
    }
    if body !is map<json> {
        return error ai:Error(string `The ${api} request body is not a JSON object, so it can't ask for a stream`);
    }
    // Copied entry by entry: `clone()` of an immutable body returns the same immutable value.
    map<json> streaming = {};
    foreach [string, json] [k, v] in body.entries() {
        streaming[k] = v;
    }
    streaming["stream"] = true;
    if api == CHAT_COMPLETIONS {
        streaming["stream_options"] = {"include_usage": true};
    }
    return streaming;
}

// The event stream is read as bytes: `getSseEventStream()` rejects its content type.
isolated function openEventSource(http:Response response, boolean sse, boolean unwrapBytes)
        returns StreamEventSource|ai:Error {
    if sse {
        stream<http:SseEvent, error?>|http:ClientError events = response.getSseEventStream();
        if events is http:ClientError {
            return error ai:LlmConnectionError("Failed to read the Bedrock response as an event stream", events);
        }
        return new SseEventSource(events);
    }
    stream<byte[], io:Error?>|http:ClientError bytes = response.getByteStream(STREAM_READ_SIZE);
    if bytes is http:ClientError {
        return error ai:LlmConnectionError("Failed to read the Bedrock response stream", bytes);
    }
    return new EventStreamEventSource(bytes, unwrapBytes);
}

# Turns the events of one streamed response into `ai:ChatMessageChunk`s.
#
# The event source hides the wire format and the decoder the dialect. This iterator does what
# every stream needs:
# - Every chunk carries the same id: the provider's response id, or the request id where the
# provider sends none (Converse).
# - The decoder marks the response complete when the model signals its end. If the events run
# out before that, the connection dropped mid-answer, so the stream ends with an
# `ai:LlmConnectionError` rather than handing back a truncated answer. If reading fails after
# it, every chunk was already delivered, so the failure is only logged.
# - A complete response always ends with a chunk that has a finish reason: `OTHER` when the
# model sent none.
# - The response id, token usage and stop reason are recorded on the span, and, when tracing
# is on, the message assembled from the chunks.
# - The response and the span are closed exactly once: at the end, on the first error, or when
# the caller closes the stream. The span is closed on a separate strand, so the strand that
# reads the stream keeps its current span.
class BedrockChunkIterator {
    private final StreamEventSource events;
    private final StreamChunkDecoder decoder;
    private final StreamSpan span;
    private final string? requestId;
    // Off when tracing is disabled, so a stream doesn't hold the whole answer for a span that
    // records nothing.
    private final boolean recordOutput;
    private string? responseId = ();
    // The id on every chunk, fixed by the first one.
    private string? chunkId = ();
    private int? inputTokens = ();
    private int? outputTokens = ();
    private boolean done = false;
    // Whether the model signalled the end of its answer.
    private boolean completed = false;
    // Whether a chunk with a finish reason has gone out.
    private boolean finishSent = false;
    // Set when the last chunk has gone out; the next call ends the stream.
    private boolean ending = false;
    // Set once an event says a guardrail blocked the answer: the finish reason is then
    // `CONTENT_FILTER`, whatever the model's stop reason, as `chat()` reports it.
    private boolean guardrailIntervened = false;
    // The finish reason, held until the body ends: an event after the stop reason can still
    // say a guardrail intervened.
    private ai:FinishReason? pendingFinish = ();
    // The model's own stop reason, recorded on the span when the stream ends.
    private string? rawFinishReason = ();
    // An error that ended the stream after the finish reason arrived: the finish chunk goes out
    // first, and this on the next read.
    private ai:Error? deferredError = ();
    private final string[] contentFragments = [];
    private final map<StreamedToolCall> toolCalls = {};

    isolated function init(StreamEventSource events, StreamChunkDecoder decoder, StreamSpan span,
            string? requestId, boolean recordOutput = tracing:isTracingEnabled()) {
        self.events = events;
        self.decoder = decoder;
        self.span = span;
        self.requestId = requestId;
        self.recordOutput = recordOutput;
    }

    public isolated function next() returns record {|ai:ChatMessageChunk value;|}|ai:Error? {
        if self.done {
            return ();
        }
        ai:Error? deferred = self.deferredError;
        if deferred is ai:Error {
            self.deferredError = ();
            return self.failWith(deferred);
        }
        if self.ending {
            return self.endNormally();
        }
        while true {
            StreamEvent|ai:Error? event = self.events.next();
            if event is ai:Error {
                if self.completed && event is ai:LlmConnectionError {
                    log:printWarn("Failed to read the end of a completed Bedrock response stream", event);
                    return self.endNormally();
                }
                return self.failAfterFinish(event);
            }
            if event is () {
                if self.completed {
                    return self.endNormally();
                }
                return self.failAfterFinish(error ai:LlmConnectionError(
                    "The Bedrock response stream ended before the response was complete"));
            }
            if event.eventType == STREAM_DONE_EVENT {
                self.completed = true;
                return self.endNormally();
            }
            if event.guardrailIntervened {
                self.guardrailIntervened = true;
            }
            StreamUpdate|ai:Error? update = self.decoder.decode(event.eventType, event.payload);
            if update is ai:Error {
                return self.failAfterFinish(update);
            }
            if update is () {
                continue;
            }
            self.keep(update);
            ai:ChatMessageChunk? chunk = update?.chunk;
            if chunk is ai:ChatMessageChunk {
                ai:FinishReason? reason = chunk?.finishReason;
                if reason is ai:FinishReason {
                    self.pendingFinish = self.pendingFinish ?: reason;
                    _ = chunk.removeIfHasKey("finishReason");
                }
                // More than the role: the rest of a chunk that came with the finish reason.
                if chunk.length() > 1 {
                    return self.emit(chunk);
                }
            }
        }
    }

    public isolated function close() returns ai:Error? {
        return self.finish((), true);
    }

    # Returns the assistant message assembled from the chunks handed over so far.
    #
    # + return - The message, or `()` if no content or tool call was handed over, or the output
    # isn't being recorded
    isolated function outputMessage() returns ai:ChatAssistantMessage? {
        string content = string:'join("", ...self.contentFragments);
        if content.length() == 0 && self.toolCalls.length() == 0 {
            return ();
        }
        ai:ChatAssistantMessage message = {role: ai:ASSISTANT, content: content.length() > 0 ? content : ()};
        if self.toolCalls.length() > 0 {
            message.toolCalls = toFunctionCalls(self.toolCalls.toArray());
        }
        return message;
    }

    // Keeps what the span reports at the end.
    private isolated function keep(StreamUpdate update) {
        string? responseId = update?.responseId;
        if responseId is string && self.responseId is () {
            self.responseId = responseId;
        }
        StreamUsage? usage = update?.usage;
        if usage is StreamUsage {
            self.inputTokens = usage?.inputTokens ?: self.inputTokens;
            self.outputTokens = usage?.outputTokens ?: self.outputTokens;
        }
        self.rawFinishReason = self.rawFinishReason ?: update?.rawFinishReason;
        if update.completed {
            self.completed = true;
        }
    }

    // Hands a chunk to the caller, with the response id.
    private isolated function emit(ai:ChatMessageChunk chunk) returns record {|ai:ChatMessageChunk value;|} {
        string? id = self.chunkId ?: self.responseId ?: self.requestId;
        self.chunkId = id;
        if id is string {
            chunk.id = id;
        }
        if chunk?.finishReason is ai:FinishReason {
            self.finishSent = true;
            if self.guardrailIntervened {
                chunk.finishReason = ai:CONTENT_FILTER;
            }
        }
        if self.recordOutput {
            self.collectOutput(chunk);
        }
        return {value: chunk};
    }

    // Ends a complete response. If the model sent no finish reason, the final chunk goes out
    // first, with `OTHER`.
    private isolated function endNormally() returns record {|ai:ChatMessageChunk value;|}? {
        if !self.finishSent {
            self.ending = true;
            return self.emit({role: ai:ASSISTANT, finishReason: self.pendingFinish ?: ai:OTHER});
        }
        ai:Error? ignored = self.finish((), false);
        if ignored is ai:Error {
            // `finish` only returns an error when the caller closes the stream.
        }
        return ();
    }

    // Ends the stream with `err`. A finish reason that arrived before it goes out first, so the
    // caller still learns why the answer stopped, as `ai:toTextStream` needs.
    private isolated function failAfterFinish(ai:Error err) returns record {|ai:ChatMessageChunk value;|}|ai:Error {
        ai:FinishReason? reason = self.pendingFinish;
        if reason is ai:FinishReason && !self.finishSent {
            self.deferredError = err;
            return self.emit({role: ai:ASSISTANT, finishReason: reason});
        }
        return self.failWith(err);
    }

    // Ends the stream with `err` and returns it.
    private isolated function failWith(ai:Error err) returns ai:Error {
        ai:Error? ignored = self.finish(err, false);
        if ignored is ai:Error {
            // `err` is the root cause, so a failure to also close the response is not reported over it.
        }
        return err;
    }

    // Ends the stream once: closes the response, records the span's attributes, and closes the
    // span, with `err` when the stream failed. A failure to close the response is returned
    // only when the caller closed the stream; after a failure `err` is the root cause, and
    // after a complete response every chunk was already delivered, so it is only logged.
    private isolated function finish(ai:Error? err, boolean reportCloseError) returns ai:Error? {
        if self.done {
            return;
        }
        self.done = true;
        error? closeResult = self.events.close();
        observe:LlmSpan span = self.llmSpan();
        string? responseId = self.responseId ?: self.requestId;
        if responseId is string {
            span.addResponseId(responseId);
        }
        int? inputTokens = self.inputTokens;
        if inputTokens is int {
            span.addInputTokenCount(inputTokens);
        }
        int? outputTokens = self.outputTokens;
        if outputTokens is int {
            span.addOutputTokenCount(outputTokens);
        }
        string? rawFinishReason = self.rawFinishReason;
        if rawFinishReason is string {
            // The same value `chat()` records: an unknown reason is kept as sent.
            span.addFinishReason(self.guardrailIntervened ? FINISH_CONTENT_FILTER : finishReason(rawFinishReason));
        }
        ai:ChatAssistantMessage? output = self.outputMessage();
        if output is ai:ChatAssistantMessage {
            span.addOutputType(observe:TEXT);
            span.addOutputMessages(output);
        }
        if err is ai:Error {
            closeStreamSpan(self.span, err);
            return;
        }
        if closeResult is () {
            closeStreamSpan(self.span);
            return;
        }
        ai:Error closeError = error ai:LlmConnectionError("Error while closing the Bedrock response stream",
                closeResult);
        if reportCloseError {
            closeStreamSpan(self.span, closeError);
            return closeError;
        }
        log:printWarn("Failed to close a completed Bedrock response stream", closeError);
        closeStreamSpan(self.span);
    }

    private isolated function collectOutput(ai:ChatMessageChunk chunk) {
        string? content = chunk?.content;
        if content is string {
            self.contentFragments.push(content);
        }
        foreach ai:ToolCallChunk toolCall in chunk?.toolCalls ?: [] {
            string key = toolCall.index.toString();
            StreamedToolCall accumulated = self.toolCalls[key] ?: {index: toolCall.index};
            string? id = toolCall?.id;
            if id is string {
                accumulated.id = id;
            }
            string? name = toolCall?.name;
            if name is string {
                accumulated.name = name;
            }
            string? arguments = toolCall?.arguments;
            if arguments is string {
                accumulated.argumentFragments.push(arguments);
            }
            self.toolCalls[key] = accumulated;
        }
    }

    // The span as its interface, for recording attributes.
    private isolated function llmSpan() returns observe:LlmSpan {
        return self.span;
    }
}

isolated function streamRoute(ApiFamily api, string wireModelId, readonly & ModelConverter converter,
        map<string> & readonly extraHeaders, readonly & InferenceParams params) returns readonly & StreamRoute
    => {api, wireModelId, converter, extraHeaders, params};
