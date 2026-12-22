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
import ballerina/io;
import ballerina/lang.array;
import ballerina/test;

// The event-stream framing, against frames built by the independent encoder in
// `stream_test_utils.bal`.

@test:Config {}
function testFramerDecodesOneFrame() returns error? {
    EventStreamFramer framer = new;
    framer.feed(check converseFrame("contentBlockDelta", "{\"a\":1}"));
    EventStreamFrame? frame = check framer.nextFrame();
    if frame is () {
        test:assertFail("no frame");
    }
    test:assertEquals(frame.headers[HDR_EVENT_TYPE], "contentBlockDelta");
    test:assertEquals(frame.headers[HDR_MESSAGE_TYPE], "event");
    test:assertEquals(check string:fromBytes(frame.payload), "{\"a\":1}");
    test:assertFalse(framer.hasPartialFrame());
    test:assertEquals(framer.nextFrame(), ());
}

@test:Config {}
function testFramerWaitsForTheWholeFrame() returns error? {
    byte[] bytes = check converseFrame("messageStop", "{\"stopReason\":\"end_turn\"}");
    EventStreamFramer framer = new;
    framer.feed(bytes.slice(0, 5));
    test:assertEquals(framer.nextFrame(), ());
    framer.feed(bytes.slice(5, bytes.length() - 1));
    test:assertEquals(framer.nextFrame(), ());
    test:assertTrue(framer.hasPartialFrame());
    framer.feed(bytes.slice(bytes.length() - 1));
    test:assertTrue(check framer.nextFrame() is EventStreamFrame);
    test:assertFalse(framer.hasPartialFrame());
}

@test:Config {}
function testFramerDecodesByteAtATime() returns error? {
    byte[] bytes = check converseFrame("contentBlockDelta", "{\"x\":\"y\"}");
    bytes.push(...check converseFrame("messageStop", "{}"));
    EventStreamFramer framer = new;
    string[] events = [];
    foreach byte b in bytes {
        framer.feed([b]);
        EventStreamFrame? frame = check framer.nextFrame();
        if frame is EventStreamFrame {
            events.push(frame.headers[HDR_EVENT_TYPE] ?: "");
        }
    }
    test:assertEquals(events, ["contentBlockDelta", "messageStop"]);
}

@test:Config {}
function testFramerDecodesFramesReadTogether() returns error? {
    byte[] bytes = check converseFrame("a", "{}");
    bytes.push(...check converseFrame("b", "{}"));
    bytes.push(...check converseFrame("c", "{}"));
    EventStreamFramer framer = new;
    framer.feed(bytes);
    string[] events = [];
    while true {
        EventStreamFrame? frame = check framer.nextFrame();
        if frame is () {
            break;
        }
        events.push(frame.headers[HDR_EVENT_TYPE] ?: "");
    }
    test:assertEquals(events, ["a", "b", "c"]);
}

@test:Config {}
function testFramerRejectsAnImpossibleLength() {
    EventStreamFramer framer = new;
    // A total length of 4 GiB less one byte.
    framer.feed([0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0]);
    test:assertTrue(framer.nextFrame() is ai:LlmInvalidResponseError);
}

@test:Config {}
function testFramerStepsOverHeadersThatAreNotStrings() returns error? {
    byte[] headers = encodeStringHeader(HDR_EVENT_TYPE, "metadata");
    // `:flag` true, a byte, a short, an int, a long, a byte array, a timestamp and a UUID.
    [string, byte, byte[]][] nonStringHeaders = [
        ["flag", <byte>HDR_BOOL_TRUE, []],
        ["b", <byte>HDR_BYTE, [7]],
        ["s", <byte>HDR_SHORT, [0, 7]],
        ["i", <byte>HDR_INT, [0, 0, 0, 7]],
        ["l", <byte>HDR_LONG, [0, 0, 0, 0, 0, 0, 0, 7]],
        ["ba", <byte>HDR_BYTE_ARRAY, [0, 3, 1, 2, 3]],
        ["t", <byte>HDR_TIMESTAMP, [0, 0, 0, 0, 0, 0, 0, 7]],
        ["u", <byte>HDR_UUID, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
    ];
    foreach [string, byte, byte[]] [name, valueType, value] in nonStringHeaders {
        headers.push(<byte>name.length(), ...name.toBytes());
        headers.push(valueType, ...value);
    }
    headers.push(...encodeStringHeader(HDR_MESSAGE_TYPE, "event"));
    EventStreamFramer framer = new;
    framer.feed(check frameWithHeaderBlock(headers, "{}".toBytes()));
    EventStreamFrame? frame = check framer.nextFrame();
    if frame is () {
        test:assertFail("no frame");
    }
    test:assertEquals(frame.headers, {[HDR_EVENT_TYPE]: "metadata", [HDR_MESSAGE_TYPE]: "event"});
}

@test:Config {}
function testFramerRejectsAnUnknownHeaderType() returns error? {
    byte[] headers = [1, 120, 42];
    EventStreamFramer framer = new;
    framer.feed(check frameWithHeaderBlock(headers, "{}".toBytes()));
    test:assertTrue(framer.nextFrame() is ai:LlmInvalidResponseError);
}

@test:Config {}
function testUnwrapInvokeChunkDecodesTheBase64Event() returns error? {
    json event = check unwrapInvokeChunk({"bytes": array:toBase64("{\"type\":\"ping\"}".toBytes())});
    test:assertEquals(event, {"type": "ping"});
    test:assertTrue(unwrapInvokeChunk({"other": 1}) is ai:LlmInvalidResponseError);
    test:assertTrue(unwrapInvokeChunk({"bytes": "not base64!"}) is ai:LlmInvalidResponseError);
}

@test:Config {}
function testNovaEventNamesComeFromThePayload() {
    test:assertEquals(unwrapNamedEvent("chunk", {"contentBlockDelta": {"contentBlockIndex": 0}}),
        ["contentBlockDelta", {"contentBlockIndex": 0}]);
    // The last event also carries Bedrock's metrics.
    test:assertEquals(unwrapNamedEvent("chunk", {"amazon-bedrock-invocationMetrics": {}, "metadata": {"usage": {}}}),
        ["metadata", {"usage": {}}]);
    test:assertEquals(unwrapNamedEvent("chunk", {"type": "message_stop"}), ["chunk", {"type": "message_stop"}]);
}

// A byte stream over fixed reads, optionally failing after them.
class FixedByteStream {
    private final byte[][] reads;
    private final boolean failAtEnd;
    private int position = 0;

    isolated function init(byte[][] reads, boolean failAtEnd = false) {
        self.reads = reads;
        self.failAtEnd = failAtEnd;
    }

    public isolated function next() returns record {|byte[] value;|}|io:Error? {
        if self.position < self.reads.length() {
            self.position += 1;
            return {value: self.reads[self.position - 1]};
        }
        return self.failAtEnd ? error io:Error("connection reset") : ();
    }

    public isolated function close() returns io:Error? {
    }
}

function eventSource(byte[][] reads, boolean unwrapBytes = false, boolean failAtEnd = false)
        returns EventStreamEventSource {
    stream<byte[], io:Error?> bytes = new (new FixedByteStream(reads, failAtEnd));
    return new (bytes, unwrapBytes);
}

@test:Config {}
function testAnExceptionFrameIsAnErrorWithTheServicesMessage() returns error? {
    EventStreamEventSource events = eventSource([check exceptionFrame("throttlingException", "Too many tokens")]);
    StreamEvent|ai:Error? event = events.next();
    if event !is ai:LlmInvalidResponseError {
        test:assertFail("expected an error");
    }
    test:assertTrue(event.message().includes("throttlingException"), event.message());
    test:assertTrue(event.message().includes("Too many tokens"), event.message());
}

@test:Config {}
function testABodyEndingMidFrameIsAConnectionError() returns error? {
    byte[] frame = check converseFrame("contentBlockDelta", "{\"delta\":{\"text\":\"Hi\"}}");
    EventStreamEventSource events = eventSource([frame.slice(0, frame.length() - 3)]);
    test:assertTrue(events.next() is ai:LlmConnectionError);
}

@test:Config {}
function testAReadFailureIsAConnectionError() returns error? {
    EventStreamEventSource events = eventSource([check converseFrame("messageStart", "{}")], failAtEnd = true);
    test:assertTrue(events.next() is StreamEvent);
    test:assertTrue(events.next() is ai:LlmConnectionError);
}

@test:Config {}
function testABodyEndingBetweenFramesEndsTheEvents() returns error? {
    EventStreamEventSource events = eventSource([check converseFrame("messageStart", "{}")]);
    test:assertTrue(events.next() is StreamEvent);
    test:assertEquals(events.next(), ());
    test:assertEquals(events.close(), ());
    test:assertEquals(events.close(), ());
}

@test:Config {}
function testAnErrorFrameIsAnErrorWithItsHeaders() returns error? {
    byte[] frame = check buildFrame({[HDR_MESSAGE_TYPE]: "error", ":error-code": "InternalFailure",
        ":error-message": "The service failed"}, "");
    EventStreamEventSource events = eventSource([frame]);
    StreamEvent|ai:Error? event = events.next();
    if event !is ai:LlmInvalidResponseError {
        test:assertFail("expected an error");
    }
    test:assertEquals(event.message(), "The Bedrock stream returned an error (InternalFailure): The service failed");
}
