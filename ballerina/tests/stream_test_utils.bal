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
import ballerina/crypto;
import ballerina/http;
import ballerina/lang.array;
import ballerina/test;

// Fixtures for the streaming tests: an event-stream encoder written from the format
// description rather than from the decoder, scripts of model events for each dialect, and a
// local stand-in for Bedrock that streams them in each API's wire format.

const int STREAM_MOCK_PORT = 18750;

// ---------------------------------------------------------------------------
// Event-stream encoder
// ---------------------------------------------------------------------------

// One string header: nameLen:u8, name, type:u8 (7), valueLen:u16, value.
isolated function encodeStringHeader(string name, string value) returns byte[] {
    byte[] nameBytes = name.toBytes();
    byte[] valueBytes = value.toBytes();
    byte[] out = [<byte>nameBytes.length()];
    out.push(...nameBytes);
    out.push(<byte>HDR_STRING);
    out.push(...u16BigEndian(valueBytes.length()));
    out.push(...valueBytes);
    return out;
}

isolated function u32BigEndian(int n) returns byte[] =>
    [<byte>(n / 16777216 % 256), <byte>(n / 65536 % 256), <byte>(n / 256 % 256), <byte>(n % 256)];

isolated function u16BigEndian(int n) returns byte[] => [<byte>(n / 256 % 256), <byte>(n % 256)];

// A real CRC32, though the framer doesn't check it.
isolated function crc32(byte[] data) returns byte[]|error {
    string hex = crypto:crc32b(data);
    while hex.length() < 8 {
        hex = "0" + hex;
    }
    return u32BigEndian(check int:fromHexString(hex));
}

// A complete event-stream message, with `headerBlock` already encoded.
isolated function frameWithHeaderBlock(byte[] headerBlock, byte[] payload) returns byte[]|error {
    int totalLen = EVENTSTREAM_OVERHEAD_LEN + headerBlock.length() + payload.length();
    byte[] frame = u32BigEndian(totalLen);
    frame.push(...u32BigEndian(headerBlock.length()));
    frame.push(...check crc32(frame));
    frame.push(...headerBlock);
    frame.push(...payload);
    frame.push(...check crc32(frame));
    return frame;
}

// A complete event-stream message with string headers.
isolated function buildFrame(map<string> headers, string payload) returns byte[]|error {
    byte[] headerBlock = [];
    foreach [string, string] [name, value] in headers.entries() {
        headerBlock.push(...encodeStringHeader(name, value));
    }
    return frameWithHeaderBlock(headerBlock, payload.toBytes());
}

// A ConverseStream event frame.
isolated function converseFrame(string eventType, string payload) returns byte[]|error =>
    buildFrame({[HDR_MESSAGE_TYPE]: "event", [HDR_EVENT_TYPE]: eventType, ":content-type": "application/json"},
        payload);

// An InvokeModelWithResponseStream frame: a `chunk` event with the model event in `bytes`.
isolated function invokeFrame(string modelEvent) returns byte[]|error =>
    buildFrame({[HDR_MESSAGE_TYPE]: "event", [HDR_EVENT_TYPE]: "chunk", ":content-type": "application/json"},
        {"bytes": array:toBase64(modelEvent.toBytes())}.toJsonString());

// A service exception sent as a frame.
isolated function exceptionFrame(string exceptionType, string message) returns byte[]|error =>
    buildFrame({[HDR_MESSAGE_TYPE]: "exception", [HDR_EXCEPTION_TYPE]: exceptionType,
        ":content-type": "application/json"}, {message}.toJsonString());

// ---------------------------------------------------------------------------
// Model event scripts
// ---------------------------------------------------------------------------

// What the mock streams, selected by a `scenario:<name>` marker in the request.
const SCENARIO_TEXT = "text";
const SCENARIO_TOOLS = "tools";
const SCENARIO_REASONING = "reasoning";
const SCENARIO_LENGTH = "length";
const SCENARIO_FILTER = "filter";
const SCENARIO_CUTOFF = "cutoff";
const SCENARIO_ERROR = "error";
const SCENARIO_LENGTH_THEN_ERROR = "lengthThenError";
const SCENARIO_MALFORMED = "malformed";
const SCENARIO_UNKNOWN_REASON = "unknownReason";
const SCENARIO_NO_REASON = "noReason";
const SCENARIO_HTTP_ERROR = "httpError";
const SCENARIO_FORBIDDEN = "forbidden";
// The first request of the scenario fails with the status; the next one streams text.
const SCENARIO_THROTTLED_ONCE = "throttledOnce";
const SCENARIO_UNAVAILABLE_ONCE = "unavailableOnce";
// Text, with the last event saying a guardrail intervened.
const SCENARIO_GUARDRAIL = "guardrail";
const GUARDRAIL_FIELD = "amazon-bedrock-guardrailAction";

const MOCK_ERROR_MESSAGE = "The model is overloaded";

# One step of a scripted response: a model event, an error event, or a malformed event.
type MockEvent record {|
    # The event name, where the wire carries one
    string name = "";
    # The model event
    json payload = ();
    # Set for an error event, with its message
    string? errorMessage = ();
    # Set for a payload that is not JSON
    boolean malformed = false;
    # Set to add Bedrock's `amazon-bedrock-guardrailAction: INTERVENED` beside the event
    boolean guardrail = false;
|};

final readonly & MockEvent MOCK_ERROR = {errorMessage: MOCK_ERROR_MESSAGE};
final readonly & MockEvent MOCK_MALFORMED = {malformed: true};

// The events, with the last one marked as a guardrail intervention when `marked` is set.
isolated function withGuardrail(MockEvent[] events, boolean marked) returns MockEvent[] {
    if marked && events.length() > 0 {
        events[events.length() - 1].guardrail = true;
    }
    return events;
}

// The events of a ConverseStream response.
isolated function converseScript(string scenario) returns MockEvent[] {
    MockEvent[] events = [{name: "messageStart", payload: {role: "assistant"}}];
    MockEvent usage = {name: "metadata", payload: {usage: {inputTokens: 11, outputTokens: 7, totalTokens: 18}}};
    final isolated function (string) returns MockEvent text = t =>
        {name: "contentBlockDelta", payload: {contentBlockIndex: 0, delta: {text: t}}};
    final isolated function (string?) returns MockEvent stop = r =>
        {name: "messageStop", payload: r is string ? {stopReason: r} : {}};
    match scenario {
        SCENARIO_TOOLS => {
            events.push(text("Checking."),
                {name: "contentBlockStart", payload: {contentBlockIndex: 1,
                    'start: {toolUse: {toolUseId: "tooluse_1", name: "getWeather"}}}},
                {name: "contentBlockDelta", payload: {contentBlockIndex: 1, delta: {toolUse: {input: "{\"city\":"}}}},
                {name: "contentBlockStart", payload: {contentBlockIndex: 2,
                    'start: {toolUse: {toolUseId: "tooluse_2", name: "getTime"}}}},
                {name: "contentBlockDelta", payload: {contentBlockIndex: 1, delta: {toolUse: {input: "\"Paris\"}"}}}},
                {name: "contentBlockDelta", payload: {contentBlockIndex: 2, delta: {toolUse: {input: "{\"zone\":\"CET\"}"}}}},
                stop("tool_use"), usage);
        }
        SCENARIO_REASONING => {
            events.push({name: "contentBlockDelta", payload: {contentBlockIndex: 0,
                    delta: {reasoningContent: {text: "Thinking"}}}},
                {name: "contentBlockDelta", payload: {contentBlockIndex: 0,
                    delta: {reasoningContent: {signature: "c2ln"}}}},
                {name: "contentBlockDelta", payload: {contentBlockIndex: 1, delta: {text: "Answer"}}},
                stop("end_turn"), usage);
        }
        SCENARIO_LENGTH => {
            events.push(text("Hello"), stop("max_tokens"), usage);
        }
        SCENARIO_FILTER => {
            events.push(text("Hello"), stop("guardrail_intervened"), usage);
        }
        SCENARIO_CUTOFF => {
            events.push(text("Hello"));
        }
        SCENARIO_ERROR => {
            events.push(text("Hello"), MOCK_ERROR);
        }
        SCENARIO_LENGTH_THEN_ERROR => {
            events.push(text("Hello"), stop("max_tokens"), MOCK_ERROR);
        }
        SCENARIO_MALFORMED => {
            events.push(text("Hello"), MOCK_MALFORMED);
        }
        SCENARIO_UNKNOWN_REASON => {
            events.push(text("Hello"), stop("something_new"), usage);
        }
        SCENARIO_NO_REASON => {
            events.push(text("Hello"), stop(()), usage);
        }
        _ => {
            events.push(text("Hello"), text(" world"), {name: "contentBlockStop", payload: {contentBlockIndex: 0}},
                stop("end_turn"), usage);
        }
    }
    return events;
}

// The events of an Anthropic stream.
isolated function anthropicScript(string scenario) returns MockEvent[] {
    MockEvent[] events = [{name: "message_start", payload: {'type: "message_start",
            message: {id: "msg_mock_1", 'type: "message", role: "assistant", usage: {input_tokens: 11}}}}];
    final isolated function (int, string) returns MockEvent text = (i, t) =>
        {name: "content_block_delta", payload: {'type: "content_block_delta", index: i,
            delta: {'type: "text_delta", text: t}}};
    final isolated function (string?) returns MockEvent delta = r =>
        {name: "message_delta", payload: {'type: "message_delta", delta: {stop_reason: r},
            usage: {output_tokens: 7}}};
    MockEvent messageStop = {name: "message_stop", payload: {'type: "message_stop"}};
    match scenario {
        SCENARIO_TOOLS => {
            events.push(text(0, "Checking."),
                {name: "content_block_start", payload: {'type: "content_block_start", index: 1,
                    content_block: {'type: "tool_use", id: "toolu_1", name: "getWeather", input: {}}}},
                {name: "content_block_delta", payload: {'type: "content_block_delta", index: 1,
                    delta: {'type: "input_json_delta", partial_json: ""}}},
                {name: "content_block_delta", payload: {'type: "content_block_delta", index: 1,
                    delta: {'type: "input_json_delta", partial_json: "{\"city\":"}}},
                {name: "content_block_delta", payload: {'type: "content_block_delta", index: 1,
                    delta: {'type: "input_json_delta", partial_json: "\"Paris\"}"}}},
                {name: "content_block_start", payload: {'type: "content_block_start", index: 2,
                    content_block: {'type: "tool_use", id: "toolu_2", name: "getTime", input: {}}}},
                {name: "content_block_delta", payload: {'type: "content_block_delta", index: 2,
                    delta: {'type: "input_json_delta", partial_json: "{\"zone\":\"CET\"}"}}},
                delta("tool_use"), messageStop);
        }
        SCENARIO_REASONING => {
            events.push({name: "content_block_delta", payload: {'type: "content_block_delta", index: 0,
                    delta: {'type: "thinking_delta", thinking: "Thinking"}}},
                {name: "content_block_delta", payload: {'type: "content_block_delta", index: 0,
                    delta: {'type: "signature_delta", signature: "c2ln"}}},
                text(1, "Answer"), delta("end_turn"), messageStop);
        }
        SCENARIO_LENGTH => {
            events.push(text(0, "Hello"), delta("max_tokens"), messageStop);
        }
        SCENARIO_FILTER => {
            events.push(text(0, "Hello"), delta("refusal"), messageStop);
        }
        SCENARIO_CUTOFF => {
            events.push(text(0, "Hello"));
        }
        SCENARIO_ERROR => {
            events.push(text(0, "Hello"), MOCK_ERROR);
        }
        SCENARIO_LENGTH_THEN_ERROR => {
            events.push(text(0, "Hello"), delta("max_tokens"), MOCK_ERROR);
        }
        SCENARIO_MALFORMED => {
            events.push(text(0, "Hello"), MOCK_MALFORMED);
        }
        SCENARIO_UNKNOWN_REASON => {
            events.push(text(0, "Hello"), delta("something_new"), messageStop);
        }
        SCENARIO_NO_REASON => {
            events.push(text(0, "Hello"), messageStop);
        }
        _ => {
            events.push({name: "content_block_start", payload: {'type: "content_block_start", index: 0,
                    content_block: {'type: "text", text: ""}}},
                text(0, "Hello"), {name: "ping", payload: {'type: "ping"}}, text(0, " world"),
                {name: "content_block_stop", payload: {'type: "content_block_stop", index: 0}},
                delta("end_turn"), messageStop);
        }
    }
    return events;
}

// The chunks of an OpenAI chat-completion stream. `stopKey` is `finish_reason`, or Mistral's
// `stop_reason`. `invoke` puts the usage in Bedrock's invocation metrics, as InvokeModel does.
isolated function openAIChatScript(string scenario, string stopKey = "finish_reason", boolean invoke = false)
        returns MockEvent[] {
    final isolated function (map<json>, string?) returns MockEvent chunk = (delta, reason) =>
        {payload: {id: "chatcmpl-mock-1", 'object: "chat.completion.chunk",
            choices: [{index: 0, delta, [stopKey]: reason}]}};
    MockEvent[] events = [chunk({role: "assistant", content: ""}, ())];
    // The usage: a chunk of its own on the Chat Completions API, Bedrock's metrics on the last
    // chunk on InvokeModel.
    final isolated function (MockEvent) returns MockEvent[] last = finalChunk => invoke
        ? [{payload: merged(<map<json>>finalChunk.payload,
            {"amazon-bedrock-invocationMetrics": {inputTokenCount: 11, outputTokenCount: 7}})}]
        : [finalChunk, {payload: {id: "chatcmpl-mock-1", 'object: "chat.completion.chunk", choices: [],
            usage: {prompt_tokens: 11, completion_tokens: 7, total_tokens: 18}}}];
    match scenario {
        SCENARIO_TOOLS => {
            events.push(chunk({tool_calls: [{index: 0, id: "call_1", 'type: "function",
                        'function: {name: "getWeather", arguments: ""}}]}, ()),
                chunk({tool_calls: [{index: 0, 'function: {arguments: "{\"city\":"}}]}, ()),
                chunk({tool_calls: [{index: 1, id: "call_2", 'type: "function",
                        'function: {name: "getTime", arguments: "{\"zone\":\"CET\"}"}}]}, ()),
                // A repeated id and name are sent once.
                chunk({tool_calls: [{index: 0, id: "call_1", 'function: {name: "getWeather",
                        arguments: "\"Paris\"}"}}]}, ()),
                ...last(chunk({}, "tool_calls")));
        }
        SCENARIO_REASONING => {
            events.push(chunk({reasoning_content: "Thinking"}, ()), chunk({content: "Answer"}, ()),
                ...last(chunk({}, "stop")));
        }
        SCENARIO_LENGTH => {
            events.push(chunk({content: "Hello"}, ()), ...last(chunk({}, "length")));
        }
        SCENARIO_FILTER => {
            events.push(chunk({content: "Hello"}, ()), ...last(chunk({}, "content_filter")));
        }
        SCENARIO_CUTOFF => {
            events.push(chunk({content: "Hello"}, ()));
        }
        SCENARIO_ERROR => {
            events.push(chunk({content: "Hello"}, ()), MOCK_ERROR);
        }
        SCENARIO_LENGTH_THEN_ERROR => {
            events.push(chunk({content: "Hello"}, ()), chunk({}, "length"), MOCK_ERROR);
        }
        SCENARIO_MALFORMED => {
            events.push(chunk({content: "Hello"}, ()), MOCK_MALFORMED);
        }
        SCENARIO_UNKNOWN_REASON => {
            events.push(chunk({content: "Hello"}, ()), ...last(chunk({}, "something_new")));
        }
        SCENARIO_NO_REASON => {
            // Ended by `[DONE]` alone.
            events.push(chunk({content: "Hello"}, ()));
        }
        _ => {
            // The last fragment comes with the finish reason.
            events.push(chunk({content: "Hello"}, ()), ...last(chunk({content: " world"}, "stop")));
        }
    }
    return events;
}

// The events of a Responses stream.
isolated function responsesScript(string scenario) returns MockEvent[] {
    final isolated function (string, map<json>) returns MockEvent event = (name, fields) =>
        {name, payload: merged({'type: name}, fields)};
    MockEvent[] events = [event("response.created", {response: {id: "resp_mock_1", status: "in_progress"}}),
        event("response.output_item.added", {output_index: 0, item: {'type: "message", id: "msg_1"}})];
    final isolated function (string) returns MockEvent text = t => event("response.output_text.delta", {output_index: 0, delta: t});
    final readonly & map<json> usage = {input_tokens: 11, output_tokens: 7};
    final isolated function (map<json>) returns MockEvent completed = response => event(
        response["status"] == "completed" ? "response.completed" : "response.incomplete",
        {response: merged({id: "resp_mock_1", usage}, response)});
    match scenario {
        SCENARIO_TOOLS => {
            events.push(text("Checking."),
                event("response.output_item.added", {output_index: 1,
                    item: {'type: "function_call", id: "fc_1", call_id: "call_1", name: "getWeather"}}),
                event("response.function_call_arguments.delta", {output_index: 1, delta: "{\"city\":"}),
                event("response.output_item.added", {output_index: 2,
                    item: {'type: "function_call", id: "fc_2", call_id: "call_2", name: "getTime"}}),
                event("response.function_call_arguments.delta", {output_index: 1, delta: "\"Paris\"}"}),
                event("response.function_call_arguments.delta", {output_index: 2, delta: "{\"zone\":\"CET\"}"}),
                completed({status: "completed"}));
        }
        SCENARIO_REASONING => {
            events.push(event("response.reasoning_summary_text.delta", {output_index: 0, delta: "Thinking"}),
                text("Answer"), completed({status: "completed"}));
        }
        SCENARIO_LENGTH => {
            events.push(text("Hello"), completed({status: "incomplete",
                incomplete_details: {reason: "max_output_tokens"}}));
        }
        SCENARIO_FILTER => {
            events.push(text("Hello"), completed({status: "incomplete",
                incomplete_details: {reason: "content_filter"}}));
        }
        SCENARIO_CUTOFF => {
            events.push(text("Hello"));
        }
        SCENARIO_ERROR => {
            events.push(text("Hello"), MOCK_ERROR);
        }
        SCENARIO_LENGTH_THEN_ERROR => {
            events.push(text("Hello"), completed({status: "incomplete",
                incomplete_details: {reason: "max_output_tokens"}}), MOCK_ERROR);
        }
        SCENARIO_MALFORMED => {
            events.push(text("Hello"), MOCK_MALFORMED);
        }
        SCENARIO_UNKNOWN_REASON => {
            events.push(text("Hello"), completed({status: "incomplete",
                incomplete_details: {reason: "something_new"}}));
        }
        _ => {
            events.push(text("Hello"), text(" world"),
                event("response.output_text.done", {output_index: 0, text: "Hello world"}),
                completed({status: "completed"}));
        }
    }
    return events;
}

// The events of an InvokeModel text-completion stream: Mistral text (`outputs`) or DeepSeek R1
// (`choices`).
isolated function textCompletionScript(string scenario, string arrayKey) returns MockEvent[] {
    // DeepSeek R1 reasons first: its prompt opens `<think>`. The closing tag is split across
    // two events.
    MockEvent[] events = arrayKey == "choices"
        ? [{payload: {choices: [{text: "Let me think.</th", stop_reason: ()}]}},
            {payload: {choices: [{text: "ink>\n\n", stop_reason: ()}]}}]
        : [];
    events.push(...textCompletionAnswer(scenario, arrayKey));
    return events;
}

// The answer events of a text-completion stream.
isolated function textCompletionAnswer(string scenario, string arrayKey) returns MockEvent[] {
    final isolated function (string, string?) returns MockEvent out = (t, r) =>
        {payload: {[arrayKey]: [{text: t, stop_reason: r}]}};
    final isolated function (string, string) returns MockEvent last = (t, r) =>
        {payload: {[arrayKey]: [{text: t, stop_reason: r}],
            "amazon-bedrock-invocationMetrics": {inputTokenCount: 11, outputTokenCount: 7}}};
    match scenario {
        SCENARIO_LENGTH => {
            return [out("Hello", ()), last("", "length")];
        }
        SCENARIO_CUTOFF => {
            return [out("Hello", ())];
        }
        SCENARIO_ERROR => {
            return [out("Hello", ()), MOCK_ERROR];
        }
        SCENARIO_MALFORMED => {
            return [out("Hello", ()), MOCK_MALFORMED];
        }
        SCENARIO_UNKNOWN_REASON => {
            return [out("Hello", ()), last("", "something_new")];
        }
    }
    return [out("Hello", ()), last(" world", "stop")];
}

// ---------------------------------------------------------------------------
// Wire formats
// ---------------------------------------------------------------------------

// A ConverseStream body.
isolated function converseStreamBody(MockEvent[] events) returns byte[]|error {
    byte[] body = [];
    foreach MockEvent e in events {
        string? errorMessage = e.errorMessage;
        if errorMessage is string {
            body.push(...check exceptionFrame("modelStreamErrorException", errorMessage));
        } else if e.malformed {
            body.push(...check converseFrame("contentBlockDelta", "{not json"));
        } else {
            body.push(...check converseFrame(e.name, e.payload.toJsonString()));
        }
    }
    return body;
}

// An InvokeModelWithResponseStream body. `namedEvents` wraps each event as
// `{"<name>": payload}`, as Nova does.
isolated function invokeStreamBody(MockEvent[] events, boolean namedEvents = false) returns byte[]|error {
    byte[] body = [];
    foreach MockEvent e in events {
        string? errorMessage = e.errorMessage;
        if errorMessage is string {
            body.push(...check exceptionFrame("modelStreamErrorException", errorMessage));
        } else if e.malformed {
            body.push(...check invokeFrame("{not json"));
        } else {
            json modelEvent = namedEvents ? {[e.name]: e.payload} : e.payload;
            if e.guardrail && modelEvent is map<json> {
                modelEvent[GUARDRAIL_FIELD] = "INTERVENED";
            }
            body.push(...check invokeFrame(modelEvent.toJsonString()));
        }
    }
    return body;
}

// An SSE body. `named` adds an `event:` line; `errorEvent` is the payload of an error event;
// `done` ends the body with `[DONE]` unless it was cut short.
isolated function sseBody(MockEvent[] events, boolean named, json errorEvent, boolean done) returns string {
    string body = "";
    boolean ended = false;
    foreach MockEvent e in events {
        if e.errorMessage is string {
            body += named ? "event: error\n" : "";
            body += string `data: ${errorEvent.toJsonString()}` + "\n\n";
            ended = true;
        } else if e.malformed {
            body += "data: {not json\n\n";
            ended = true;
        } else {
            body += named ? string `event: ${e.name}` + "\n" : "";
            json payload = e.payload;
            if e.guardrail && payload is map<json> {
                payload = merged(payload, {[GUARDRAIL_FIELD]: "INTERVENED"});
            }
            body += string `data: ${payload.toJsonString()}` + "\n\n";
        }
    }
    return done && !ended ? body + "data: [DONE]\n\n" : body;
}

// ---------------------------------------------------------------------------
// The stand-in for Bedrock
// ---------------------------------------------------------------------------

# The last request the stand-in received.
type RecordedStreamRequest record {|
    # The request path, as sent
    string path;
    # The request body
    json body;
    # The `Accept` header, if any
    string? accept;
|};

isolated RecordedStreamRequest? lastStreamRequest = ();

// The paths and scenarios that have already failed once.
isolated map<boolean> failedOnce = {};

isolated function recordedStreamRequest() returns RecordedStreamRequest|error {
    lock {
        RecordedStreamRequest? recorded = lastStreamRequest;
        if recorded is () {
            return error("the stand-in received no request");
        }
        return recorded.clone();
    }
}

// The scenario named by a `scenario:<name>` marker in the request body.
isolated function scenarioOf(string body) returns string {
    int? at = body.indexOf("scenario:");
    if at is () {
        return SCENARIO_TEXT;
    }
    string rest = body.substring(at + "scenario:".length());
    string name = "";
    foreach string:Char c in rest {
        if !((c >= "a" && c <= "z") || (c >= "A" && c <= "Z")) {
            break;
        }
        name += c;
    }
    return name;
}

isolated function streamMockResponse(http:Request req) returns http:Response|error {
    json body = check req.getJsonPayload();
    string path = req.rawPath;
    string|http:HeaderNotFoundError accept = req.getHeader("Accept");
    lock {
        lastStreamRequest = {path, body: body.cloneReadOnly(), accept: accept is string ? accept : ()};
    }
    string scenario = scenarioOf(body.toJsonString());
    boolean guardrail = scenario == SCENARIO_GUARDRAIL;
    if guardrail {
        scenario = SCENARIO_TEXT;
    }
    http:Response res = new;
    res.setHeader("x-amzn-RequestId", MOCK_REQUEST_ID);
    if scenario == SCENARIO_THROTTLED_ONCE || scenario == SCENARIO_UNAVAILABLE_ONCE {
        boolean firstAttempt;
        lock {
            firstAttempt = !failedOnce.hasKey(path + scenario);
            failedOnce[path + scenario] = true;
        }
        if firstAttempt {
            res.statusCode = scenario == SCENARIO_THROTTLED_ONCE ? 429 : 503;
            res.setJsonPayload({message: "Try again"});
            return res;
        }
        scenario = SCENARIO_TEXT;
    }
    if scenario == SCENARIO_HTTP_ERROR || scenario == SCENARIO_FORBIDDEN {
        res.statusCode = scenario == SCENARIO_HTTP_ERROR ? 400 : 403;
        res.setJsonPayload({message: scenario == SCENARIO_HTTP_ERROR ? "The request is invalid" : "Not allowed"});
        return res;
    }
    if path.endsWith("/converse-stream") {
        res.setBinaryPayload(check converseStreamBody(withGuardrail(converseScript(scenario), guardrail)), "application/vnd.amazon.eventstream");
        return res;
    }
    if path.endsWith("/invoke-with-response-stream") {
        byte[] streamBody;
        if path.includes("anthropic.") {
            streamBody = check invokeStreamBody(withGuardrail(anthropicScript(scenario), guardrail));
        } else if path.includes("amazon.nova") {
            streamBody = check invokeStreamBody(withGuardrail(converseScript(scenario), guardrail), true);
        } else if path.includes("mistral.mistral-7b") {
            streamBody = check invokeStreamBody(withGuardrail(textCompletionScript(scenario, "outputs"), guardrail));
        } else if path.includes("deepseek.r1") {
            streamBody = check invokeStreamBody(withGuardrail(textCompletionScript(scenario, "choices"), guardrail));
        } else if path.includes("mistral.") {
            streamBody = check invokeStreamBody(withGuardrail(openAIChatScript(scenario, "stop_reason", true), guardrail));
        } else {
            streamBody = check invokeStreamBody(withGuardrail(openAIChatScript(scenario, invoke = true), guardrail));
        }
        res.setBinaryPayload(streamBody, "application/vnd.amazon.eventstream");
        return res;
    }
    string sse;
    if path.endsWith("/anthropic/v1/messages") {
        sse = sseBody(withGuardrail(anthropicScript(scenario), guardrail), true,
                {'type: "error", 'error: {'type: "overloaded_error", message: MOCK_ERROR_MESSAGE}}, false);
    } else if path.endsWith("/chat/completions") {
        sse = sseBody(withGuardrail(openAIChatScript(scenario), guardrail), false,
                {'error: {message: MOCK_ERROR_MESSAGE, 'type: "server_error"}}, scenario != SCENARIO_CUTOFF);
    } else if path.endsWith("/responses") {
        sse = sseBody(withGuardrail(responsesScript(scenario), guardrail), true,
                {'type: "error", code: "server_error", message: MOCK_ERROR_MESSAGE}, false);
    } else {
        res.statusCode = 404;
        res.setJsonPayload({message: string `no streaming path ${path}`});
        return res;
    }
    res.setTextPayload(sse, "text/event-stream");
    return res;
}

listener http:Listener streamMockListener = new (STREAM_MOCK_PORT);

service / on streamMockListener {
    isolated resource function post [string... segments](http:Request req) returns http:Response|error
        => streamMockResponse(req);
}

// ---------------------------------------------------------------------------
// Reading streams
// ---------------------------------------------------------------------------

# What a test reads off a chunk stream.
type ReadStream record {|
    # Every chunk, in order
    ai:ChatMessageChunk[] chunks = [];
    # The error the stream ended with, if any
    ai:Error? err = ();
|};

// Reads a chunk stream to its end.
isolated function readChunks(stream<ai:ChatMessageChunk, ai:Error?> chunks) returns ReadStream {
    ReadStream result = {};
    while true {
        record {|ai:ChatMessageChunk value;|}|ai:Error? next = chunks.next();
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

// Reads a text stream to its end: the fragments and the error it ended with.
isolated function readText(stream<string, ai:Error?> text) returns [string[], ai:Error?] {
    string[] fragments = [];
    while true {
        record {|string value;|}|ai:Error? next = text.next();
        if next is ai:Error {
            return [fragments, next];
        }
        if next is () {
            return [fragments, ()];
        }
        fragments.push(next.value);
    }
}

// The answer text of a chunk stream.
isolated function joinedContent(ai:ChatMessageChunk[] chunks) returns string =>
    string:'join("", ...from ai:ChatMessageChunk c in chunks
        let string? content = c?.content
        where content is string
        select content);

// The reasoning text of a chunk stream.
isolated function joinedReasoning(ai:ChatMessageChunk[] chunks) returns string =>
    string:'join("", ...from ai:ChatMessageChunk c in chunks
        let string? reasoning = c?.reasoning
        where reasoning is string
        select reasoning);

// The finish reasons in a chunk stream.
isolated function finishReasons(ai:ChatMessageChunk[] chunks) returns ai:FinishReason[] =>
    from ai:ChatMessageChunk c in chunks
    let ai:FinishReason? reason = c?.finishReason
    where reason is ai:FinishReason
    select reason;

// The tool calls of a chunk stream, assembled by index.
isolated function assembledToolCalls(ai:ChatMessageChunk[] chunks) returns StreamedToolCall[] {
    map<StreamedToolCall> calls = {};
    foreach ai:ChatMessageChunk c in chunks {
        foreach ai:ToolCallChunk call in c?.toolCalls ?: [] {
            string key = call.index.toString();
            StreamedToolCall accumulated = calls[key] ?: {index: call.index};
            string? id = call?.id;
            if id is string {
                test:assertTrue(accumulated?.id is (), string `tool call ${key} got a second id`);
                accumulated.id = id;
            }
            string? name = call?.name;
            if name is string {
                test:assertTrue(accumulated?.name is (), string `tool call ${key} got a second name`);
                accumulated.name = name;
            }
            string? arguments = call?.arguments;
            if arguments is string {
                accumulated.argumentFragments.push(arguments);
            }
            calls[key] = accumulated;
        }
    }
    return from StreamedToolCall call in calls.toArray() order by call.index select call;
}

// Asserts that every chunk has the assistant role and the same id.
isolated function assertOneResponseId(ai:ChatMessageChunk[] chunks, string? expected = ()) {
    test:assertTrue(chunks.length() > 0, "no chunks");
    string? first = chunks[0]?.id;
    test:assertTrue(first is string, "the first chunk has no id");
    if expected is string {
        test:assertEquals(first, expected);
    }
    foreach ai:ChatMessageChunk c in chunks {
        test:assertEquals(c.role, ai:ASSISTANT);
        test:assertEquals(c?.id, first, "chunks of one response carry different ids");
    }
}

// `base` with the entries of `extra` added.
isolated function merged(map<json> base, map<json> extra) returns map<json> {
    map<json> result = {};
    foreach [string, json] [k, v] in base.entries() {
        result[k] = v;
    }
    foreach [string, json] [k, v] in extra.entries() {
        result[k] = v;
    }
    return result;
}

// Sends a streaming chat request and reads the stream to its end.
function chatChunks(ai:ModelProvider provider, ai:ChatMessage[]|ai:ChatUserMessage messages,
        ai:ChatCompletionFunctions[] tools = [], string? stop = ()) returns ReadStream|error {
    stream<ai:ChatMessageChunk, ai:Error?> chunks = check provider->chatAsStream(messages, tools, stop);
    return readChunks(chunks);
}

// Sends a streaming generate request and reads the text stream to its end.
function generateText(ai:ModelProvider provider, ai:Prompt prompt) returns [string[], ai:Error?]|error {
    stream<string, ai:Error?> text = check provider->generateAsStream(prompt);
    return readText(text);
}

// An optional error, for a failure message.
isolated function describe(ai:Error? err) returns string => err is ai:Error ? err.message() : "no error";
