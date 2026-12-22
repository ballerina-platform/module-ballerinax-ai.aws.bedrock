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

// AWS event-stream (`application/vnd.amazon.eventstream`) framing.
//
// ConverseStream and InvokeModelWithResponseStream answer with this binary format, not
// SSE, so `http:Response.getSseEventStream()` cannot read them (it rejects any content
// type but `text/event-stream`). The body is read as bytes and framed here.
//
// One message is:
//
//   +--------------------+--------------------+--------------------+
//   | totalLen  (u32 BE) | headersLen (u32 BE)| preludeCrc (u32 BE)|   12-byte prelude
//   +--------------------+--------------------+--------------------+
//   | headers ... headersLen bytes ...                             |
//   +--------------------------------------------------------------+
//   | payload ... totalLen - headersLen - 16 bytes ...              |
//   +--------------------------------------------------------------+
//   | messageCrc (u32 BE)                                           |
//   +--------------------------------------------------------------+
//
// and one header is `nameLen:u8, name, valueType:u8, value`, where the width of the value
// depends on its type.
// https://docs.aws.amazon.com/AmazonS3/latest/API/RESTSelectObjectAppendix.html

// Bytes asked for per read of the response body. A read waits until it has this many or the
// body ends, so any size above 1 holds back the last bytes of a frame, and with them the
// whole event, until the next frame arrives: after a pause, such as before a tool call,
// the event is late by the length of the pause.
const int STREAM_READ_SIZE = 1;

// The prelude: `totalLen`, `headersLen`, `preludeCrc`.
const int EVENTSTREAM_PRELUDE_LEN = 12;
// The prelude plus the trailing message CRC.
const int EVENTSTREAM_OVERHEAD_LEN = 16;

// Bedrock frames are hundreds of bytes. A length near a megabyte means the framing has
// lost its place and is reading a length out of the middle of a payload.
const int EVENTSTREAM_MAX_FRAME_LEN = 1024 * 1024;

// Header value types. Only strings are read, but the width of every type must be known
// to step over it.
const int HDR_BOOL_TRUE = 0;
const int HDR_BOOL_FALSE = 1;
const int HDR_BYTE = 2;
const int HDR_SHORT = 3;
const int HDR_INT = 4;
const int HDR_LONG = 5;
const int HDR_BYTE_ARRAY = 6;
const int HDR_STRING = 7;
const int HDR_TIMESTAMP = 8;
const int HDR_UUID = 9;

const HDR_EVENT_TYPE = ":event-type";
const HDR_MESSAGE_TYPE = ":message-type";
const HDR_EXCEPTION_TYPE = ":exception-type";
const HDR_ERROR_CODE = ":error-code";
const HDR_ERROR_MESSAGE = ":error-message";

// The `:message-type` of a frame that carries a service exception instead of an event.
const EVENTSTREAM_MSG_TYPE_EXCEPTION = "exception";
// The `:message-type` of a frame that carries an error in its `:error-code` and
// `:error-message` headers, with no payload to read.
const EVENTSTREAM_MSG_TYPE_ERROR = "error";

# One event-stream message: its string headers and its raw payload.
type EventStreamFrame record {|
    # String-valued headers, by name
    map<string> headers;
    # The frame body: the event JSON on Converse, `{"bytes": "<base64>"}` on InvokeModel
    byte[] payload;
|};

# Turns bytes into whole frames. Holds the bytes of a frame still arriving.
class EventStreamFramer {
    private byte[] buf = [];

    # Appends bytes read from the response.
    #
    # + chunk - The bytes
    isolated function feed(byte[] chunk) {
        self.buf.push(...chunk);
    }

    # Takes the next complete frame off the buffer.
    #
    # + return - The frame, `()` when more bytes are needed, or an `ai:LlmInvalidResponseError`
    # if the framing is malformed
    isolated function nextFrame() returns EventStreamFrame|ai:Error? {
        byte[] b = self.buf;
        if b.length() < EVENTSTREAM_PRELUDE_LEN {
            return ();
        }
        int totalLen = readU32BE(b, 0);
        int headersLen = readU32BE(b, 4);
        if totalLen < EVENTSTREAM_OVERHEAD_LEN || totalLen > EVENTSTREAM_MAX_FRAME_LEN
                || headersLen > totalLen - EVENTSTREAM_OVERHEAD_LEN {
            return error ai:LlmInvalidResponseError(
                string `Malformed Bedrock event-stream frame: totalLength=${totalLen}, ` +
                string `headersLength=${headersLen}`);
        }
        if b.length() < totalLen {
            return ();
        }
        // The CRCs are not checked: TLS already rules out corruption, and the lengths are
        // what the framing needs.
        int headersEnd = EVENTSTREAM_PRELUDE_LEN + headersLen;
        map<string> headers = check parseHeaders(b, EVENTSTREAM_PRELUDE_LEN, headersEnd);
        byte[] payload = b.slice(headersEnd, totalLen - 4);
        self.buf = b.slice(totalLen);
        return {headers, payload};
    }

    # Returns whether bytes remain that never formed a complete frame.
    #
    # + return - `true` if a frame was cut off
    isolated function hasPartialFrame() returns boolean => self.buf.length() > 0;
}

// Parses the header block into its string-valued entries, stepping over the others.
isolated function parseHeaders(byte[] b, int begin, int end) returns map<string>|ai:Error {
    map<string> headers = {};
    int p = begin;
    while p < end {
        int nameLen = b[p];
        p += 1;
        if p + nameLen > end {
            return error ai:LlmInvalidResponseError("Malformed event-stream header: name overruns the block");
        }
        string name = check bytesToString(b.slice(p, p + nameLen));
        p += nameLen;
        if p >= end {
            return error ai:LlmInvalidResponseError("Malformed event-stream header: missing value type");
        }
        int valueType = b[p];
        p += 1;
        match valueType {
            HDR_BOOL_TRUE|HDR_BOOL_FALSE => {
                // The type carries the value; no bytes follow.
            }
            HDR_BYTE => {
                p += 1;
            }
            HDR_SHORT => {
                p += 2;
            }
            HDR_INT => {
                p += 4;
            }
            HDR_LONG|HDR_TIMESTAMP => {
                p += 8;
            }
            HDR_UUID => {
                p += 16;
            }
            HDR_BYTE_ARRAY => {
                if p + 2 > end {
                    return error ai:LlmInvalidResponseError(
                        "Malformed event-stream header: truncated byte-array length");
                }
                p += 2 + readU16BE(b, p);
            }
            HDR_STRING => {
                if p + 2 > end {
                    return error ai:LlmInvalidResponseError(
                        "Malformed event-stream header: truncated string length");
                }
                int valueLen = readU16BE(b, p);
                p += 2;
                if p + valueLen > end {
                    return error ai:LlmInvalidResponseError(
                        "Malformed event-stream header: value overruns the block");
                }
                headers[name] = check bytesToString(b.slice(p, p + valueLen));
                p += valueLen;
            }
            _ => {
                // The width of an unknown type is unknown, so the rest of the block can't
                // be found.
                return error ai:LlmInvalidResponseError(
                    string `Unknown event-stream header value type '${valueType}' for header '${name}'`);
            }
        }
    }
    if p > end {
        return error ai:LlmInvalidResponseError("Malformed event-stream header: value overruns the block");
    }
    return headers;
}

isolated function readU32BE(byte[] b, int off) returns int
    => (b[off] * 16777216) + (b[off + 1] * 65536) + (b[off + 2] * 256) + b[off + 3];

isolated function readU16BE(byte[] b, int off) returns int => (b[off] * 256) + b[off + 1];

isolated function bytesToString(byte[] b) returns string|ai:Error {
    string|error s = string:fromBytes(b);
    if s is error {
        return error ai:LlmInvalidResponseError("Bedrock event-stream frame contained invalid UTF-8", s);
    }
    return s;
}

isolated function framePayloadAsJson(EventStreamFrame frame) returns json|ai:Error {
    json|error parsed = (check bytesToString(frame.payload)).fromJsonString();
    if parsed is error {
        return error ai:LlmInvalidResponseError("Bedrock event-stream frame payload was not valid JSON", parsed);
    }
    return parsed;
}

# Reads one event-stream response: bytes in, `StreamEvent`s out. Handles the InvokeModel
# `{"bytes": ...}` envelope and the service exceptions sent as frames.
class EventStreamEventSource {
    *StreamEventSource;

    private final stream<byte[], io:Error?> bytes;
    private final EventStreamFramer framer = new;
    // InvokeModel wraps each model event as `{"bytes": "<base64>"}`; Converse sends the
    // event itself.
    private final boolean unwrapBytes;
    private boolean closed = false;

    isolated function init(stream<byte[], io:Error?> bytes, boolean unwrapBytes) {
        self.bytes = bytes;
        self.unwrapBytes = unwrapBytes;
    }

    isolated function next() returns StreamEvent|ai:Error? {
        while true {
            EventStreamFrame? frame = check self.framer.nextFrame();
            if frame is EventStreamFrame {
                return self.toEvent(frame);
            }
            record {|byte[] value;|}|io:Error? next = self.bytes.next();
            if next is io:Error {
                return error ai:LlmConnectionError("Error while reading the Bedrock response stream", next);
            }
            if next is () {
                if self.framer.hasPartialFrame() {
                    return error ai:LlmConnectionError(
                        "The Bedrock response stream ended in the middle of an event");
                }
                return ();
            }
            self.framer.feed(next.value);
        }
    }

    isolated function close() returns error? {
        if self.closed {
            return;
        }
        self.closed = true;
        return self.bytes.close();
    }

    private isolated function toEvent(EventStreamFrame frame) returns StreamEvent|ai:Error {
        // A failure after the 200 status, such as throttling or a model error, arrives as
        // an exception frame.
        if frame.headers[HDR_MESSAGE_TYPE] == EVENTSTREAM_MSG_TYPE_EXCEPTION {
            string kind = frame.headers[HDR_EXCEPTION_TYPE] ?: "unknownException";
            json|ai:Error body = framePayloadAsJson(frame);
            string? message = body is map<json> ? strField(body, "message") ?: strField(body, "Message") : ();
            return error ai:LlmInvalidResponseError(message is string
                ? string `The Bedrock stream returned an error (${kind}): ${message}`
                : string `The Bedrock stream returned an error (${kind})`);
        }
        if frame.headers[HDR_MESSAGE_TYPE] == EVENTSTREAM_MSG_TYPE_ERROR {
            string code = frame.headers[HDR_ERROR_CODE] ?: "unknownError";
            string? message = frame.headers[HDR_ERROR_MESSAGE];
            return error ai:LlmInvalidResponseError(message is string
                ? string `The Bedrock stream returned an error (${code}): ${message}`
                : string `The Bedrock stream returned an error (${code})`);
        }
        json payload = check framePayloadAsJson(frame);
        string eventType = frame.headers[HDR_EVENT_TYPE] ?: "";
        if self.unwrapBytes {
            payload = check unwrapInvokeChunk(payload);
            // Read before Nova's event is unwrapped: the field sits beside the event.
            boolean intervened = guardrailIntervened(payload);
            [eventType, payload] = unwrapNamedEvent(eventType, payload);
            return {eventType, payload, guardrailIntervened: intervened};
        }
        return {eventType, payload};
    }
}

// Unwraps an InvokeModelWithResponseStream frame body. Every frame there is a `chunk`
// event whose payload is `{"bytes": "<base64>"}`, the model's own event JSON.
isolated function unwrapInvokeChunk(json payload) returns json|ai:Error {
    if payload !is map<json> {
        return error ai:LlmInvalidResponseError("Bedrock InvokeModel stream frame was not a JSON object");
    }
    string? encoded = strField(payload, "bytes");
    if encoded is () {
        return error ai:LlmInvalidResponseError("Bedrock InvokeModel stream frame carried no 'bytes' member");
    }
    byte[]|error decoded = array:fromBase64(encoded);
    if decoded is error {
        return error ai:LlmInvalidResponseError("Bedrock InvokeModel stream frame 'bytes' was not valid base64",
                decoded);
    }
    json|error parsed = (check bytesToString(decoded)).fromJsonString();
    if parsed is error {
        return error ai:LlmInvalidResponseError("Bedrock InvokeModel stream frame payload was not valid JSON",
                parsed);
    }
    return parsed;
}

// On InvokeModel every frame's event type is `chunk`. Nova names its Converse-shaped event
// with the payload's key instead:
//
//     {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hi"}}}
//
// Its last frame also carries Bedrock's metrics, so the payload can have two keys:
//
//     {"metadata": {"usage": {...}}, "amazon-bedrock-invocationMetrics": {...}}
//
// The other InvokeModel formats use keys that are not Converse event names, so they keep
// the frame's event type and their decoders read the payload.
isolated function unwrapNamedEvent(string headerEventType, json payload) returns [string, json] {
    if payload is map<json> {
        foreach [string, json] [name, inner] in payload.entries() {
            if isConverseEventName(name) {
                return [name, inner];
            }
        }
    }
    return [headerEventType, payload];
}

isolated function isConverseEventName(string name) returns boolean =>
    name == CONVERSE_EVT_MESSAGE_START || name == CONVERSE_EVT_CONTENT_BLOCK_START ||
    name == CONVERSE_EVT_CONTENT_BLOCK_DELTA || name == CONVERSE_EVT_CONTENT_BLOCK_STOP ||
    name == CONVERSE_EVT_MESSAGE_STOP || name == CONVERSE_EVT_METADATA;
