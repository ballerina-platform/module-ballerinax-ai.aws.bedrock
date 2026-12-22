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
import ballerina/test;

// The decoders' finer points and `BedrockChunkIterator`, over a scripted event source.

@test:Config {}
function testStopReasonsMapToFinishReasons() {
    map<ai:FinishReason> expected = {
        "end_turn": ai:STOP, "stop_sequence": ai:STOP, "stop": ai:STOP, "completed": ai:STOP,
        "max_tokens": ai:LENGTH, "length": ai:LENGTH, "max_output_tokens": ai:LENGTH,
        "model_context_window_exceeded": ai:LENGTH,
        "tool_use": ai:TOOL_CALLS, "tool_calls": ai:TOOL_CALLS,
        "guardrail_intervened": ai:CONTENT_FILTER, "content_filtered": ai:CONTENT_FILTER,
        "content_filter": ai:CONTENT_FILTER, "refusal": ai:CONTENT_FILTER,
        "malformed_model_output": ai:OTHER, "malformed_tool_use": ai:OTHER, "pause_turn": ai:OTHER,
        "": ai:OTHER
    };
    foreach [string, ai:FinishReason] [raw, reason] in expected.entries() {
        test:assertEquals(toFinishReason(raw), reason, raw);
    }
    test:assertEquals(toFinishReason(()), ai:OTHER);
}

@test:Config {}
function testConverseDecoderSkipsWhatItDoesNotSurface() returns error? {
    ConverseStreamDecoder decoder = new;
    test:assertEquals(check decoder.decode("messageStart", {role: "assistant"}), ());
    test:assertEquals(check decoder.decode("contentBlockStop", {contentBlockIndex: 0}), ());
    test:assertEquals(check decoder.decode("someFutureEvent", {}), ());
    test:assertEquals(check decoder.decode("contentBlockDelta",
            {contentBlockIndex: 0, delta: {citation: {title: "x"}}}), ());
    test:assertEquals(check decoder.decode("contentBlockDelta",
            {contentBlockIndex: 0, delta: {reasoningContent: {redactedContent: "AAAA"}}}), ());
    test:assertEquals(check decoder.decode("contentBlockDelta", {contentBlockIndex: 0, delta: {text: ""}}), ());
}

@test:Config {}
function testAnthropicDecoderSendsOneFinishReason() returns error? {
    AnthropicStreamDecoder decoder = new;
    StreamUpdate? delta = check decoder.decode("chunk", {'type: "message_delta", delta: {stop_reason: "end_turn"},
        usage: {output_tokens: 3}});
    test:assertEquals(delta?.chunk, {role: ai:ASSISTANT, finishReason: ai:STOP});
    test:assertEquals(delta?.usage, {outputTokens: 3});
    test:assertEquals(delta?.rawFinishReason, "end_turn");
    // `message_stop` only completes the answer.
    test:assertEquals(check decoder.decode("chunk", {'type: "message_stop"}), {completed: true});
}

@test:Config {}
function testOpenAIChatDecoderSkipsARoleOnlyChunk() returns error? {
    OpenAIChatStreamDecoder decoder = new;
    StreamUpdate? update = check decoder.decode("", {id: "c1", choices: [{index: 0, delta: {role: "assistant"},
        finish_reason: ()}]});
    test:assertEquals(update, {responseId: "c1", completed: false});
    // Some InvokeModel models send their buffered `message` shape.
    update = check decoder.decode("chunk", {choices: [{index: 0, message: {content: "Hi"}}]});
    test:assertEquals(update?.chunk, {role: ai:ASSISTANT, content: "Hi"});
}

@test:Config {}
function testOpenAIChatDecoderNumbersCallsWithoutAnIndex() returns error? {
    OpenAIChatStreamDecoder decoder = new;
    StreamUpdate? update = check decoder.decode("", {choices: [{index: 0, delta: {tool_calls: [
        {id: "a", 'function: {name: "f", arguments: "{}"}},
        {id: "b", 'function: {name: "g", arguments: "{}"}}
    ]}}]});
    test:assertEquals(update?.chunk?.toolCalls, [
        {index: 0, id: "a", name: "f", arguments: "{}"},
        {index: 1, id: "b", name: "g", arguments: "{}"}
    ]);
}

@test:Config {}
function testResponsesDecoderMapsAnIncompleteResponse() returns error? {
    ResponsesStreamDecoder decoder = new;
    StreamUpdate? update = check decoder.decode("response.incomplete", {'type: "response.incomplete",
        response: {status: "incomplete"}});
    test:assertEquals(update?.chunk?.finishReason, ai:OTHER);
    test:assertEquals(update?.completed, true);
    // `response.failed` carries the model's message.
    StreamUpdate|ai:Error? failed = decoder.decode("response.failed", {'type: "response.failed",
        response: {status: "failed", 'error: {code: "server_error", message: "It broke"}}});
    if failed !is ai:LlmInvalidResponseError {
        test:assertFail("expected an error");
    }
    test:assertTrue(failed.message().includes("It broke"), failed.message());
}

// An event source over a script of events and errors.
class ScriptedEventSource {
    *StreamEventSource;

    private final (StreamEvent|ai:Error)[] script;
    private int position = 0;
    int closeCount = 0;
    private final error? closeError;

    isolated function init((StreamEvent|ai:Error)[] script, error? closeError = ()) {
        self.script = script;
        self.closeError = closeError;
    }

    isolated function next() returns StreamEvent|ai:Error? {
        if self.position >= self.script.length() {
            return ();
        }
        self.position += 1;
        return self.script[self.position - 1];
    }

    isolated function close() returns error? {
        self.closeCount += 1;
        return self.closeError;
    }
}

function converseEvent(string name, json payload) returns StreamEvent => {eventType: name, payload};

function newIterator(ScriptedEventSource events, string? requestId = "req-1", boolean recordOutput = true)
        returns BedrockChunkIterator
    => new (events, new ConverseStreamDecoder(), observe:createChatSpan("test-model"), requestId, recordOutput);

function drain(BedrockChunkIterator iterator) returns ReadStream {
    ReadStream result = {};
    while true {
        record {|ai:ChatMessageChunk value;|}|ai:Error? next = iterator.next();
        if next is ai:Error {
            result.err = next;
            return result;
        }
        if next is () {
            return result;
        }
        result.chunks.push(next.value);
    }
}

final readonly & StreamEvent[] COMPLETE_TOOL_ANSWER = [
    {eventType: "contentBlockDelta", payload: {contentBlockIndex: 0, delta: {text: "Let me check."}}},
    {eventType: "contentBlockStart", payload: {contentBlockIndex: 1,
        'start: {toolUse: {toolUseId: "t1", name: "getWeather"}}}},
    {eventType: "contentBlockDelta", payload: {contentBlockIndex: 1, delta: {toolUse: {input: "{\"city\":"}}}},
    {eventType: "contentBlockDelta", payload: {contentBlockIndex: 1, delta: {toolUse: {input: "\"Paris\"}"}}}},
    {eventType: "messageStop", payload: {stopReason: "tool_use"}},
    {eventType: "metadata", payload: {usage: {inputTokens: 5, outputTokens: 9}}}
];

@test:Config {}
function testTheIteratorAssemblesTheOutputMessage() {
    BedrockChunkIterator iterator = newIterator(new ScriptedEventSource(COMPLETE_TOOL_ANSWER));
    ReadStream read = drain(iterator);
    test:assertEquals(read.err, ());
    assertOneResponseId(read.chunks, "req-1");
    test:assertEquals(iterator.outputMessage(), {
        role: ai:ASSISTANT,
        content: "Let me check.",
        toolCalls: [{name: "getWeather", arguments: {city: "Paris"}, id: "t1"}]
    });
}

@test:Config {}
function testTheOutputIsNotKeptWhenTracingIsOff() {
    BedrockChunkIterator iterator = newIterator(new ScriptedEventSource(COMPLETE_TOOL_ANSWER),
            recordOutput = false);
    _ = drain(iterator);
    test:assertEquals(iterator.outputMessage(), ());
}

@test:Config {}
function testTheProvidersResponseIdWinsOverTheRequestId() {
    ScriptedEventSource events = new ([
        {eventType: "", payload: {'type: "message_start", message: {id: "msg_9"}}},
        {eventType: "", payload: {'type: "content_block_delta", index: 0, delta: {'type: "text_delta", text: "Hi"}}},
        {eventType: "", payload: {'type: "message_delta", delta: {stop_reason: "end_turn"}}},
        {eventType: "", payload: {'type: "message_stop"}}
    ]);
    BedrockChunkIterator iterator = new (events, new AnthropicStreamDecoder(), observe:createChatSpan("m"), "req-1");
    assertOneResponseId(drain(iterator).chunks, "msg_9");
}

@test:Config {}
function testAReadFailureAfterTheAnswerEndsTheStreamNormally() {
    ScriptedEventSource events = new ([
        converseEvent("contentBlockDelta", {contentBlockIndex: 0, delta: {text: "Hi"}}),
        converseEvent("messageStop", {stopReason: "end_turn"}),
        error ai:LlmConnectionError("connection reset")
    ]);
    ReadStream read = drain(newIterator(events));
    test:assertEquals(read.err, ());
    test:assertEquals(finishReasons(read.chunks), [ai:STOP]);
    test:assertEquals(events.closeCount, 1);
}

@test:Config {}
function testAReadFailureBeforeTheAnswerEndsIsReturned() {
    ScriptedEventSource events = new ([
        converseEvent("contentBlockDelta", {contentBlockIndex: 0, delta: {text: "Hi"}}),
        error ai:LlmConnectionError("connection reset")
    ]);
    ReadStream read = drain(newIterator(events));
    test:assertTrue(read.err is ai:LlmConnectionError);
    test:assertEquals(events.closeCount, 1);
}

@test:Config {}
function testTheStreamEndsOnce() {
    ScriptedEventSource events = new (COMPLETE_TOOL_ANSWER);
    BedrockChunkIterator iterator = newIterator(events);
    _ = drain(iterator);
    test:assertEquals(iterator.next(), ());
    test:assertEquals(iterator.close(), ());
    test:assertEquals(iterator.close(), ());
    test:assertEquals(events.closeCount, 1);
}

@test:Config {}
function testClosingEarlyClosesTheResponse() {
    ScriptedEventSource events = new (COMPLETE_TOOL_ANSWER);
    BedrockChunkIterator iterator = newIterator(events);
    test:assertTrue(iterator.next() is record {|ai:ChatMessageChunk value;|});
    test:assertEquals(iterator.close(), ());
    test:assertEquals(events.closeCount, 1);
    test:assertEquals(iterator.next(), ());
    test:assertEquals(iterator.close(), ());
    test:assertEquals(events.closeCount, 1);
}

@test:Config {}
function testACloseFailureIsReportedOnlyWhenTheCallerCloses() {
    // The caller closes early: the failure is returned.
    BedrockChunkIterator early = newIterator(new ScriptedEventSource(COMPLETE_TOOL_ANSWER, error("close failed")));
    record {|ai:ChatMessageChunk value;|}|ai:Error? first = early.next();
    test:assertTrue(first is record {|ai:ChatMessageChunk value;|});
    test:assertTrue(early.close() is ai:LlmConnectionError);
    // The response completed: every chunk was delivered, so it is only logged.
    ReadStream read = drain(newIterator(new ScriptedEventSource(COMPLETE_TOOL_ANSWER, error("close failed"))));
    test:assertEquals(read.err, ());
}

@test:Config {}
function testOpenAIChatDecoderSeparatesCallsWithoutAnIndexAcrossChunks() returns error? {
    OpenAIChatStreamDecoder decoder = new;
    json[] events = [
        // Each call in its own chunk, the first split across two.
        {choices: [{index: 0, delta: {tool_calls: [{id: "a", 'function: {name: "getWeather", arguments: "{\"ci"}}]}}]},
        {choices: [{index: 0, delta: {tool_calls: [{'function: {arguments: "ty\":\"Paris\"}"}}]}}]},
        {choices: [{index: 0, delta: {tool_calls: [{id: "b", 'function: {name: "getTime", arguments: "{}"}}]}}]},
        // A model that repeats the id on a later fragment.
        {choices: [{index: 0, delta: {tool_calls: [{id: "b", 'function: {arguments: ""}}]}}]}
    ];
    ai:ChatMessageChunk[] chunks = [];
    foreach json event in events {
        StreamUpdate? update = check decoder.decode("", event);
        ai:ChatMessageChunk? chunk = update?.chunk;
        if chunk is ai:ChatMessageChunk {
            chunks.push(chunk);
        }
    }
    test:assertEquals(toFunctionCalls(assembledToolCalls(chunks)), [
        {name: "getWeather", arguments: {city: "Paris"}, id: "a"},
        {name: "getTime", arguments: {}, id: "b"}
    ]);
}

@test:Config {}
function testResponsesDecoderSendsTheReasoningOnce() returns error? {
    // A model that sends its full reasoning and a summary: only the full text goes out.
    ResponsesStreamDecoder both = new;
    string reasoning = "";
    foreach [string, string] [event, delta] in [
        ["response.reasoning_text.delta", "Think "], ["response.reasoning_summary_text.delta", "Summary "],
        ["response.reasoning_text.delta", "harder"], ["response.reasoning_summary_text.delta", "again"]
    ] {
        StreamUpdate? update = check both.decode(event, {'type: event, delta});
        reasoning += update?.chunk?.reasoning ?: "";
    }
    test:assertEquals(reasoning, "Think harder");
    // A model that sends only a summary still shows it.
    ResponsesStreamDecoder summaryOnly = new;
    StreamUpdate? update = check summaryOnly.decode("response.reasoning_summary_text.delta",
        {'type: "response.reasoning_summary_text.delta", delta: "Summary"});
    test:assertEquals(update?.chunk?.reasoning, "Summary");
}

@test:Config {}
function testReasoningThatNeverClosesStaysReasoning() returns error? {
    TextCompletionStreamDecoder decoder = new (opensWithReasoning = true);
    StreamUpdate? first = check decoder.decode("chunk", {choices: [{text: "Still thinking </th", stop_reason: ()}]});
    // `</th` could start the closing tag, so it is held back.
    test:assertEquals(first?.chunk?.reasoning, "Still thinking ");
    StreamUpdate? last = check decoder.decode("chunk", {choices: [{text: "", stop_reason: "length"}]});
    test:assertEquals(last?.chunk?.reasoning, "</th");
    test:assertEquals(last?.chunk?.content, ());
    test:assertEquals(last?.chunk?.finishReason, ai:LENGTH);
}

@test:Config {}
function testMistralTextKeepsItsLeadingSpace() returns error? {
    TextCompletionStreamDecoder decoder = new;
    StreamUpdate? update = check decoder.decode("chunk", {outputs: [{text: " Hello", stop_reason: ()}]});
    test:assertEquals(update?.chunk, {role: ai:ASSISTANT, content: " Hello"});
}
