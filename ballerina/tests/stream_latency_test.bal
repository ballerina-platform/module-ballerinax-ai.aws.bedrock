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
import ballerina/lang.runtime;
import ballerina/tcp;
import ballerina/test;
import ballerina/time;

// An event is delivered as soon as its frame has arrived, not when the next one starts:
// a stand-in that pauses after the first event, as a model does before a tool call.
//
// The stand-in writes HTTP by hand over TCP: an `http` service buffers a streamed body, so
// it can't pause in the middle of one.

const int PACED_MOCK_PORT = 18751;
const decimal PACED_PAUSE_SECONDS = 3;

// One chunk of a chunked HTTP body.
isolated function httpChunk(byte[] data) returns byte[] {
    byte[] out = string `${data.length().toHexString()}${"\r\n"}`.toBytes();
    out.push(...data);
    out.push(...("\r\n".toBytes()));
    return out;
}

// Answers one request per connection, once its headers have arrived.
service class PacedConnection {
    *tcp:ConnectionService;
    private boolean answered = false;
    private string received = "";

    remote function onBytes(tcp:Caller caller, readonly & byte[] data) returns tcp:Error? {
        if self.answered {
            return;
        }
        string|error text = string:fromBytes(data);
        if text is error {
            return error tcp:Error("the request is not UTF-8");
        }
        self.received += text;
        if !self.received.includes("\r\n\r\n") {
            return;
        }
        self.answered = true;
        // Payload lengths chosen so the frames are not a multiple of a small read size.
        byte[]|error first = converseFrame("contentBlockDelta",
                "{\"contentBlockIndex\":0,\"delta\":{\"text\":\"Hello\"}}");
        byte[]|error rest = streamTail();
        if first is error || rest is error {
            return error tcp:Error("could not build the frames");
        }
        byte[] head = ("HTTP/1.1 200 OK\r\nContent-Type: application/vnd.amazon.eventstream\r\n" +
            "x-amzn-RequestId: req-paced\r\nTransfer-Encoding: chunked\r\n\r\n").toBytes();
        head.push(...httpChunk(first));
        check caller->writeBytes(head);
        runtime:sleep(PACED_PAUSE_SECONDS);
        byte[] tail = httpChunk(rest);
        tail.push(..."0\r\n\r\n".toBytes());
        check caller->writeBytes(tail);
    }

    remote function onError(tcp:Error err) {
    }
}

isolated function streamTail() returns byte[]|error {
    byte[] tail = check converseFrame("contentBlockDelta", "{\"contentBlockIndex\":0,\"delta\":{\"text\":\" world\"}}");
    tail.push(...check converseFrame("messageStop", "{\"stopReason\":\"end_turn\"}"));
    tail.push(...check converseFrame("metadata", "{\"usage\":{\"inputTokens\":3,\"outputTokens\":2}}"));
    return tail;
}

service on new tcp:Listener(PACED_MOCK_PORT) {
    remote function onConnect(tcp:Caller caller) returns tcp:ConnectionService {
        return new PacedConnection();
    }
}

@test:Config {}
function testAnEventArrivesBeforeTheNextOneStarts() returns error? {
    ai:ModelProvider provider = check new ConverseModelProvider("us.meta.llama3-3-70b-instruct-v1:0", TEST_CREDS,
        "us-east-1", {customEndpoint: string `http://localhost:${PACED_MOCK_PORT}`});
    decimal started = time:monotonicNow();
    stream<ai:ChatMessageChunk, ai:Error?> chunks = check provider->chatAsStream({role: ai:USER, content: "Hi"});
    record {|ai:ChatMessageChunk value;|}|ai:Error? first = chunks.next();
    decimal firstAfter = time:monotonicNow() - started;
    if first !is record {|ai:ChatMessageChunk value;|} {
        test:assertFail(string `no first chunk: ${first is ai:Error ? first.message() : "the stream ended"}`);
    }
    test:assertEquals(first.value?.content, "Hello");
    test:assertTrue(firstAfter < PACED_PAUSE_SECONDS - 1d,
        string `the first event took ${firstAfter}s: it waited for the next frame`);
    ReadStream rest = readChunks(chunks);
    test:assertEquals(rest.err, ());
    test:assertEquals(joinedContent(rest.chunks), " world");
}
