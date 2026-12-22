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
import ballerina/http;

// Server-sent events, the wire format of the Messages, Chat Completions and Responses
// APIs. Those APIs stream from the same path as their buffered calls when the body asks
// for `"stream": true`, so the standard SSE reader parses them.

// The name of the SSE event that carries a failure after the 200 status.
const SSE_EVT_ERROR = "error";

const TEXT_EVENT_STREAM = "text/event-stream";

# Reads one SSE response as `StreamEvent`s.
class SseEventSource {
    *StreamEventSource;

    private final stream<http:SseEvent, error?> events;
    private boolean closed = false;

    isolated function init(stream<http:SseEvent, error?> events) {
        self.events = events;
    }

    isolated function next() returns StreamEvent|ai:Error? {
        while true {
            record {|http:SseEvent value;|}|error? next = self.events.next();
            if next is error {
                return error ai:LlmConnectionError("Error while reading the Bedrock response stream", next);
            }
            if next is () {
                return ();
            }
            http:SseEvent event = next.value;
            string? data = event.data;
            if data is () || data.trim() == "" {
                // Keep-alive comments and bare `id:` or `retry:` lines.
                continue;
            }
            string body = data.trim();
            if body == STREAM_DONE_EVENT {
                // OpenAI's end-of-stream sentinel. Not JSON.
                return {eventType: STREAM_DONE_EVENT, payload: ()};
            }
            json|error payload = body.fromJsonString();
            if payload is error {
                return error ai:LlmInvalidResponseError("Invalid or malformed chunk received from the model",
                        payload);
            }
            string name = event.event ?: "";
            if name == SSE_EVT_ERROR {
                return modelStreamError(payload);
            }
            return {eventType: name, payload, guardrailIntervened: guardrailIntervened(payload)};
        }
    }

    isolated function close() returns error? {
        if self.closed {
            return;
        }
        self.closed = true;
        return self.events.close();
    }
}
