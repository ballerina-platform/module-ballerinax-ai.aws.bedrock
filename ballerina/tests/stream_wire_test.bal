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
import ballerina/lang.array;
import ballerina/test;
import ballerinax/aws;

// `chatAsStream()` and `generateAsStream()` on every provider class and every API it
// offers, end to end: a signed request to a local stand-in for Bedrock, which streams back
// in the wire format of the path called (see `stream_test_utils.bal`).

final aws:EndpointConfig STREAM_ENDPOINT = {customEndpoint: string `http://localhost:${STREAM_MOCK_PORT}`};

const STREAM_CASE_MISTRAL_TEXT = "RuntimeMistral INVOKE text completion";
const STREAM_CASE_DEEPSEEK_R1 = "RuntimeDeepSeek INVOKE text completion";

// The request id the stand-in sends; chunks carry it when the model's events have no id.
const MOCK_REQUEST_ID = "req-mock-1";

// Every case of the provider matrix, plus the two InvokeModel text-completion formats.
function streamCases() returns string[] {
    string[] cases = from ProviderCase c in providerCases() select c[0];
    cases.push(STREAM_CASE_MISTRAL_TEXT, STREAM_CASE_DEEPSEEK_R1);
    return cases;
}

function isTextCompletionCase(string name) returns boolean
    => name == STREAM_CASE_MISTRAL_TEXT || name == STREAM_CASE_DEEPSEEK_R1;

// Cases whose format has tools, reasoning and a content-filter stop reason.
function richStreamCases() returns string[]
    => from string name in streamCases() where !isTextCompletionCase(name) select name;

function streamProvider(string name, aws:EndpointConfig ep = STREAM_ENDPOINT) returns ai:ModelProvider|error {
    if name == STREAM_CASE_MISTRAL_TEXT {
        return new RuntimeMistralModelProvider(MISTRAL_7B_INSTRUCT, TEST_CREDS, "us-east-1", INVOKE, ep);
    }
    if name == STREAM_CASE_DEEPSEEK_R1 {
        return new RuntimeDeepSeekModelProvider(DEEPSEEK_R1, TEST_CREDS, "us-east-1", INVOKE, ep);
    }
    return matrixProvider(name, ep);
}

// The API a case calls, from its name.
function streamCaseApi(string name) returns ApiFamily {
    ApiFamily[] apis = [INVOKE, CHAT_COMPLETIONS, RESPONSES, MESSAGES];
    foreach ApiFamily api in apis {
        if name.includes(api) {
            return api;
        }
    }
    return CONVERSE;
}

// The id every chunk of a case's response carries.
function expectedResponseId(string name) returns string {
    match streamCaseApi(name) {
        MESSAGES => {
            return "msg_mock_1";
        }
        CHAT_COMPLETIONS => {
            return "chatcmpl-mock-1";
        }
        RESPONSES => {
            return "resp_mock_1";
        }
        INVOKE => {
            if name.startsWith("RuntimeAnthropic") {
                return "msg_mock_1";
            }
            if name.startsWith("RuntimeAmazon") || isTextCompletionCase(name) {
                return MOCK_REQUEST_ID;
            }
            return "chatcmpl-mock-1";
        }
    }
    return MOCK_REQUEST_ID;
}

function chatStream(string name, string scenario, ai:ChatCompletionFunctions[] tools = [], string? stop = ())
        returns ReadStream|error {
    ai:ModelProvider provider = check streamProvider(name);
    stream<ai:ChatMessageChunk, ai:Error?> chunks = check provider->chatAsStream(
        [{role: ai:USER, content: string `scenario:${scenario} What is the weather?`}], tools, stop);
    return readChunks(chunks);
}

final ai:ChatCompletionFunctions[] & readonly STREAM_TOOLS = [
    {name: "getWeather", description: "Returns the weather", parameters: {"type": "object",
        "properties": {"city": {"type": "string"}}}},
    {name: "getTime", description: "Returns the time", parameters: {"type": "object",
        "properties": {"zone": {"type": "string"}}}}
];

@test:Config {}
function testEveryRouteStreamsText() returns error? {
    foreach string name in streamCases() {
        ReadStream read = check chatStream(name, SCENARIO_TEXT);
        test:assertEquals(read.err, (), name);
        test:assertEquals(joinedContent(read.chunks), "Hello world", name);
        test:assertEquals(finishReasons(read.chunks), [ai:STOP], name);
        test:assertEquals(read.chunks[read.chunks.length() - 1]?.finishReason, ai:STOP,
                string `${name}: the finish reason is not on the last chunk`);
        assertOneResponseId(read.chunks, expectedResponseId(name));
        foreach ai:ChatMessageChunk c in read.chunks {
            // Absent fields are left out, never sent empty.
            test:assertTrue(c?.content is string || c?.reasoning is string || c?.toolCalls is ai:ToolCallChunk[]
                    || c?.finishReason is ai:FinishReason, string `${name}: a chunk carries nothing`);
            test:assertNotEquals(c?.content, "", name);
        }
    }
}

@test:Config {}
function testEveryRouteAsksForAStream() returns error? {
    foreach string name in streamCases() {
        _ = check chatStream(name, SCENARIO_TEXT);
        RecordedStreamRequest request = check recordedStreamRequest();
        ApiFamily api = streamCaseApi(name);
        if api == CONVERSE {
            test:assertTrue(request.path.endsWith("/converse-stream"), string `${name}: ${request.path}`);
        } else if api == INVOKE {
            test:assertTrue(request.path.endsWith("/invoke-with-response-stream"), string `${name}: ${request.path}`);
        }
        map<json> body = check request.body.ensureType();
        if api == CONVERSE || api == INVOKE {
            // A separate operation; the body is the buffered call's.
            test:assertFalse(body.hasKey("stream"), name);
            continue;
        }
        test:assertEquals(body["stream"], true, name);
        test:assertEquals(request.accept, "text/event-stream", name);
        test:assertEquals(body["stream_options"], api == CHAT_COMPLETIONS ? {"include_usage": true} : (), name);
        test:assertTrue(body["model"] is string, string `${name}: no model in the body`);
    }
}

@test:Config {}
function testEveryRouteStreamsGenerate() returns error? {
    foreach string name in streamCases() {
        ai:ModelProvider provider = check streamProvider(name);
        string scenario = SCENARIO_TEXT;
        stream<string, ai:Error?> text = check provider->generateAsStream(`scenario:${scenario} Say hello.`);
        [string[], ai:Error?] [fragments, err] = readText(text);
        test:assertEquals(err, (), name);
        test:assertEquals(string:'join("", ...fragments), "Hello world", name);
        foreach string fragment in fragments {
            test:assertNotEquals(fragment, "", name);
        }
    }
}

@test:Config {}
function testParallelToolCallsStream() returns error? {
    foreach string name in richStreamCases() {
        ReadStream read = check chatStream(name, SCENARIO_TOOLS, STREAM_TOOLS);
        test:assertEquals(read.err, (), name);
        test:assertEquals(finishReasons(read.chunks), [ai:TOOL_CALLS], name);
        StreamedToolCall[] calls = assembledToolCalls(read.chunks);
        test:assertEquals(calls.length(), 2, name);
        test:assertEquals([calls[0].index, calls[1].index], [0, 1], name);
        test:assertEquals([calls[0]?.name, calls[1]?.name], ["getWeather", "getTime"], name);
        test:assertTrue(calls[0]?.id is string && calls[1]?.id is string, string `${name}: a call has no id`);
        test:assertNotEquals(calls[0]?.id, calls[1]?.id, name);
        test:assertEquals(check string:'join("", ...calls[0].argumentFragments).fromJsonString(), {"city": "Paris"},
                name);
        test:assertEquals(check string:'join("", ...calls[1].argumentFragments).fromJsonString(), {"zone": "CET"},
                name);
        // The tools reach the request.
        string body = (check recordedStreamRequest()).body.toJsonString();
        test:assertTrue(body.includes("getWeather") && body.includes("getTime"), name);
    }
}

@test:Config {}
function testReasoningStreamsApartFromTheAnswer() returns error? {
    foreach string name in richStreamCases() {
        ReadStream read = check chatStream(name, SCENARIO_REASONING);
        test:assertEquals(read.err, (), name);
        test:assertEquals(joinedReasoning(read.chunks), "Thinking", name);
        test:assertEquals(joinedContent(read.chunks), "Answer", name);
    }
}

@test:Config {}
function testReasoningIsNotPartOfGenerateAsStream() returns error? {
    foreach string name in richStreamCases() {
        ai:ModelProvider provider = check streamProvider(name);
        string scenario = SCENARIO_REASONING;
        [string[], ai:Error?] [fragments, err] = check generateText(provider, `scenario:${scenario}`);
        test:assertEquals(err, (), name);
        test:assertEquals(fragments, ["Answer"], name);
    }
}

@test:Config {}
function testCutOffStreamEndsWithAConnectionError() returns error? {
    foreach string name in streamCases() {
        ReadStream read = check chatStream(name, SCENARIO_CUTOFF);
        test:assertEquals(joinedContent(read.chunks), "Hello", name);
        test:assertEquals(finishReasons(read.chunks), [], name);
        test:assertTrue(read.err is ai:LlmConnectionError, string `${name}: ${describe(read.err)}`);
    }
}

@test:Config {}
function testCutOffGenerateAsStreamEndsWithAConnectionError() returns error? {
    foreach string name in streamCases() {
        ai:ModelProvider provider = check streamProvider(name);
        string scenario = SCENARIO_CUTOFF;
        [string[], ai:Error?] [fragments, err] = check generateText(provider, `scenario:${scenario}`);
        test:assertEquals(fragments, ["Hello"], name);
        test:assertTrue(err is ai:LlmConnectionError, string `${name}: ${describe(err)}`);
    }
}

@test:Config {}
function testErrorEventEndsTheStreamWithTheModelsMessage() returns error? {
    foreach string name in streamCases() {
        ReadStream read = check chatStream(name, SCENARIO_ERROR);
        test:assertEquals(joinedContent(read.chunks), "Hello", name);
        ai:Error? err = read.err;
        test:assertTrue(err is ai:LlmInvalidResponseError, string `${name}: ${describe(err)}`);
        if err is ai:Error {
            test:assertTrue(err.message().includes(MOCK_ERROR_MESSAGE), string `${name}: ${err.message()}`);
        }
    }
}

@test:Config {}
function testMalformedChunkEndsWithAnInvalidResponseError() returns error? {
    foreach string name in streamCases() {
        ReadStream read = check chatStream(name, SCENARIO_MALFORMED);
        test:assertEquals(joinedContent(read.chunks), "Hello", name);
        test:assertTrue(read.err is ai:LlmInvalidResponseError, string `${name}: ${describe(read.err)}`);
    }
}

@test:Config {}
function testFinishReasonsMap() returns error? {
    foreach string name in streamCases() {
        test:assertEquals(finishReasons((check chatStream(name, SCENARIO_LENGTH)).chunks), [ai:LENGTH], name);
        // An unknown reason still ends the answer, with `OTHER`.
        ReadStream unknown = check chatStream(name, SCENARIO_UNKNOWN_REASON);
        test:assertEquals(unknown.err, (), name);
        test:assertEquals(finishReasons(unknown.chunks), [ai:OTHER], name);
    }
    foreach string name in richStreamCases() {
        test:assertEquals(finishReasons((check chatStream(name, SCENARIO_FILTER)).chunks), [ai:CONTENT_FILTER],
                name);
    }
}

@test:Config {}
function testAnswerWithoutAStopReasonEndsWithOther() returns error? {
    // Formats that can end an answer without a stop reason: Converse's `messageStop`,
    // Anthropic's `message_stop`, and `[DONE]`.
    foreach string name in ["ConverseModelProvider", "RuntimeAmazon INVOKE", "RuntimeAnthropic INVOKE",
            "RuntimeAnthropic MESSAGES", "RuntimeOpenAI CHAT_COMPLETIONS"] {
        ReadStream read = check chatStream(name, SCENARIO_NO_REASON);
        test:assertEquals(read.err, (), name);
        test:assertEquals(joinedContent(read.chunks), "Hello", name);
        test:assertEquals(finishReasons(read.chunks), [ai:OTHER], name);
        test:assertEquals(read.chunks[read.chunks.length() - 1]?.finishReason, ai:OTHER, name);
        assertOneResponseId(read.chunks);
    }
}

@test:Config {}
function testGenerateAsStreamReportsATruncatedAnswer() returns error? {
    foreach string name in streamCases() {
        ai:ModelProvider provider = check streamProvider(name);
        string scenario = SCENARIO_LENGTH;
        [string[], ai:Error?] [fragments, err] = check generateText(provider, `scenario:${scenario}`);
        test:assertEquals(fragments, ["Hello"], name);
        test:assertTrue(err is ai:LlmInvalidGenerationError, string `${name}: ${describe(err)}`);
    }
}

@test:Config {}
function testGenerateAsStreamReportsAFilteredAnswer() returns error? {
    foreach string name in richStreamCases() {
        ai:ModelProvider provider = check streamProvider(name);
        string scenario = SCENARIO_FILTER;
        [string[], ai:Error?] [fragments, err] = check generateText(provider, `scenario:${scenario}`);
        test:assertEquals(fragments, ["Hello"], name);
        test:assertTrue(err is ai:LlmInvalidGenerationError, string `${name}: ${describe(err)}`);
    }
}

@test:Config {}
function testGenerateAsStreamKeepsTheModelsErrorAfterTheTokenLimit() returns error? {
    foreach string name in richStreamCases() {
        ai:ModelProvider provider = check streamProvider(name);
        string scenario = SCENARIO_LENGTH_THEN_ERROR;
        [string[], ai:Error?] [fragments, err] = check generateText(provider, `scenario:${scenario}`);
        test:assertEquals(fragments, ["Hello"], name);
        if err !is ai:LlmInvalidGenerationError {
            test:assertFail(string `${name}: ${describe(err)}`);
        }
        test:assertTrue(err.message().includes(MOCK_ERROR_MESSAGE), string `${name}: ${err.message()}`);
        test:assertTrue(err.cause() is ai:Error, name);
    }
}

@test:Config {}
function testAnHttpErrorIsReturnedBeforeAnyStream() returns error? {
    foreach string name in ["ConverseModelProvider", "RuntimeAnthropic INVOKE", "RuntimeAnthropic MESSAGES"] {
        ai:ModelProvider provider = check streamProvider(name);
        stream<ai:ChatMessageChunk, ai:Error?>|ai:Error chunks = provider->chatAsStream(
            {role: ai:USER, content: "scenario:httpError"});
        if chunks !is ai:Error {
            test:assertFail(string `${name}: expected an error, got a stream`);
        }
        test:assertTrue(chunks.message().includes("The request is invalid"), chunks.message());
        test:assertTrue(chunks.message().includes(MOCK_REQUEST_ID), string `${name}: no request id`);

        string scenario = SCENARIO_FORBIDDEN;
        stream<string, ai:Error?>|ai:Error text = provider->generateAsStream(`scenario:${scenario}`);
        if text !is ai:Error {
            test:assertFail(string `${name}: expected an error, got a stream`);
        }
        // Streaming has its own IAM action.
        test:assertTrue(text.message().includes("bedrock:InvokeModelWithResponseStream"), text.message());
    }
}

@test:Config {}
function testAConnectionFailureIsReturnedBeforeAnyStream() returns error? {
    ConverseModelProvider provider = check new ("us.anthropic.claude-sonnet-4-6", TEST_CREDS, "us-east-1",
        {customEndpoint: "http://localhost:1"}, retryConfig = {maxRetries: 0});
    stream<ai:ChatMessageChunk, ai:Error?>|ai:Error chunks = provider->chatAsStream({role: ai:USER, content: "Hi"});
    test:assertTrue(chunks is ai:LlmConnectionError, (typeof chunks).toString());
    stream<string, ai:Error?>|ai:Error text = provider->generateAsStream(`Hi`);
    test:assertTrue(text is ai:LlmConnectionError, (typeof text).toString());
}

@test:Config {}
function testStreamRequestCarriesTheInferenceParameters() returns error? {
    ConverseModelProvider converse = check new ("us.anthropic.claude-sonnet-4-6", TEST_CREDS, "us-east-1",
        STREAM_ENDPOINT, maxTokens = 321, temperature = 0.25);
    _ = check chatChunks(converse, [
        {role: ai:SYSTEM, content: "Be brief."},
        {role: ai:USER, content: "Hi"}
    ], STREAM_TOOLS, "STOP");
    map<json> body = check (check recordedStreamRequest()).body.ensureType();
    test:assertEquals(body["inferenceConfig"], {"maxTokens": 321, "temperature": 0.25d, "stopSequences": ["STOP"]});
    test:assertEquals(body["system"], [{"text": "Be brief."}]);
    test:assertTrue(body["toolConfig"] is map<json>);

    RuntimeAnthropicModelProvider messages = check new (CLAUDE_SONNET_4_6, TEST_CREDS, "us-east-1", MESSAGES,
        STREAM_ENDPOINT, 222, 0.5);
    _ = check chatChunks(messages, {role: ai:USER, content: "Hi"}, STREAM_TOOLS, "STOP");
    body = check (check recordedStreamRequest()).body.ensureType();
    test:assertEquals(body["max_tokens"], 222);
    test:assertEquals(body["temperature"], 0.5d);
    test:assertEquals(body["stop_sequences"], ["STOP"]);
    test:assertEquals(body["stream"], true);
    test:assertTrue(body["tools"] is json[]);
}

@test:Config {}
function testGenerateAsStreamSendsImages() returns error? {
    foreach string name in ["ConverseModelProvider", "RuntimeAnthropic INVOKE", "RuntimeAnthropic MESSAGES",
            "RuntimeAmazon CONVERSE"] {
        ai:ModelProvider provider = check streamProvider(name);
        ai:ImageDocument image = {content: PNG_BYTES, metadata: {mimeType: "image/png"}};
        [string[], ai:Error?] [fragments, err] = check generateText(provider, `Describe ${image}`);
        test:assertEquals(err, (), name);
        test:assertEquals(string:'join("", ...fragments), "Hello world", name);
        string body = (check recordedStreamRequest()).body.toJsonString();
        test:assertTrue(body.includes(array:toBase64(PNG_BYTES)), string `${name}: the image is not in the request`);
    }
}

@test:Config {}
function testClosingEarlyEndsTheStream() returns error? {
    foreach string name in ["ConverseModelProvider", "RuntimeAnthropic MESSAGES", "RuntimeOpenAI INVOKE"] {
        ai:ModelProvider provider = check streamProvider(name);
        stream<ai:ChatMessageChunk, ai:Error?> chunks = check provider->chatAsStream({role: ai:USER, content: "Hi"});
        record {|ai:ChatMessageChunk value;|}|ai:Error? first = chunks.next();
        test:assertTrue(first is record {|ai:ChatMessageChunk value;|}, name);
        test:assertEquals(chunks.close(), (), name);
        test:assertEquals(chunks.close(), (), string `${name}: a second close failed`);
        test:assertEquals(chunks.next(), (), string `${name}: a closed stream yielded more`);

        stream<string, ai:Error?> text = check provider->generateAsStream(`Hi`);
        test:assertTrue(text.next() is record {|string value;|}, name);
        test:assertEquals(text.close(), (), name);
        test:assertEquals(text.close(), (), name);
    }
}

@test:Config {}
function testClosingAfterTheEndIsANoOp() returns error? {
    ai:ModelProvider provider = check streamProvider("ConverseModelProvider");
    stream<ai:ChatMessageChunk, ai:Error?> chunks = check provider->chatAsStream({role: ai:USER, content: "Hi"});
    ReadStream read = readChunks(chunks);
    test:assertEquals(read.err, ());
    test:assertEquals(chunks.close(), ());
    test:assertEquals(chunks.close(), ());
    test:assertEquals(chunks.next(), ());
}

@test:Config {}
function testAStreamedToolCallRoundTrips() returns error? {
    // The streamed calls, assembled, go back as the assistant turn with the tool results.
    foreach string name in richStreamCases() {
        ai:ModelProvider provider = check streamProvider(name);
        ReadStream read = check chatStream(name, SCENARIO_TOOLS, STREAM_TOOLS);
        ai:FunctionCall[] calls = toFunctionCalls(assembledToolCalls(read.chunks));
        ai:ChatMessage[] history = [
            {role: ai:USER, content: "What is the weather?"},
            {role: ai:ASSISTANT, toolCalls: calls}
        ];
        foreach ai:FunctionCall call in calls {
            history.push({role: "function", name: call.name, id: call.id, content: "sunny"});
        }
        ReadStream answer = check chatChunks(provider, history, STREAM_TOOLS);
        test:assertEquals(answer.err, (), name);
        string body = (check recordedStreamRequest()).body.toJsonString();
        foreach ai:FunctionCall call in calls {
            test:assertTrue(body.includes(<string>call.id), string `${name}: the call id ${call.id.toString()} is not sent back`);
        }
    }
}

@test:Config {}
function testARefusedImageIsAnErrorBeforeAnyStream() returns error? {
    // Chat Completions takes no images here, as in `generate()`.
    ai:ModelProvider provider = check streamProvider("RuntimeOpenAI CHAT_COMPLETIONS");
    ai:ImageDocument image = {content: PNG_BYTES, metadata: {mimeType: "image/png"}};
    stream<string, ai:Error?>|ai:Error text = provider->generateAsStream(`Describe ${image}`);
    if text !is ai:Error {
        test:assertFail("expected an error, got a stream");
    }
    test:assertTrue(text.message().includes("Image input is not supported"), text.message());
    stream<ai:ChatMessageChunk, ai:Error?>|ai:Error chunks =
        provider->chatAsStream({role: ai:USER, content: `Describe ${image}`});
    test:assertTrue(chunks is ai:Error, "expected an error, got a stream");
}

@test:Config {}
function testAThrottledOrUnavailableStreamIsRetried() returns error? {
    RetryConfig quickRetry = {initialDelay: 0.01, maxRetries: 2};
    ApiFamily[] apis = [CONVERSE, INVOKE, MESSAGES];
    foreach ApiFamily api in apis {
        foreach string scenario in [SCENARIO_THROTTLED_ONCE, SCENARIO_UNAVAILABLE_ONCE] {
            string label = string `${api} ${scenario}`;
            RuntimeAnthropicModelProvider provider = check new (CLAUDE_SONNET_4_6, TEST_CREDS, "us-east-1",
                <AnthropicRuntimeApi>api, STREAM_ENDPOINT, retryConfig = quickRetry);
            ReadStream read = check chatChunks(provider,
                [{role: ai:USER, content: string `scenario:${scenario} What is the weather?`}]);
            test:assertEquals(read.err, (), label);
            test:assertEquals(joinedContent(read.chunks), "Hello world", label);
            test:assertEquals(finishReasons(read.chunks), [ai:STOP], label);
        }
    }
}

@test:Config {}
function testAStreamThatStaysThrottledEndsWithAConnectionError() returns error? {
    // A model no other test sends this scenario to, so this is its first, failing, attempt.
    ConverseModelProvider provider = check new ("us.meta.llama3-3-70b-instruct-v1:0", TEST_CREDS, "us-east-1",
        STREAM_ENDPOINT, retryConfig = {maxRetries: 0});
    stream<ai:ChatMessageChunk, ai:Error?>|ai:Error chunks = provider->chatAsStream(
        {role: ai:USER, content: "scenario:throttledOnce Hi"});
    if chunks !is ai:LlmConnectionError {
        test:assertFail(string `expected a connection error, got ${(typeof chunks).toString()}`);
    }
    test:assertTrue(chunks.message().includes("HTTP 429"), chunks.message());
}

@test:Config {}
function testDeepSeekR1ReasoningIsNotPartOfTheAnswer() returns error? {
    // The stand-in splits `</think>` across two events.
    ReadStream read = check chatStream(STREAM_CASE_DEEPSEEK_R1, SCENARIO_TEXT);
    test:assertEquals(read.err, ());
    test:assertEquals(joinedReasoning(read.chunks), "Let me think.");
    test:assertEquals(joinedContent(read.chunks), "Hello world");
    test:assertEquals(finishReasons(read.chunks), [ai:STOP]);
    ai:ModelProvider provider = check streamProvider(STREAM_CASE_DEEPSEEK_R1);
    [string[], ai:Error?] [fragments, err] = check generateText(provider, `scenario:text Hi`);
    test:assertEquals(err, ());
    test:assertEquals(string:'join("", ...fragments), "Hello world");
}

@test:Config {}
function testAGuardrailBlockIsAContentFilter() returns error? {
    // InvokeModel and Chat Completions report a guardrail in a body field, on the last event
    // the stand-in sends, which for some formats comes after the stop reason.
    foreach string name in streamCases() {
        ApiFamily api = streamCaseApi(name);
        if api != INVOKE && api != CHAT_COMPLETIONS {
            continue;
        }
        ReadStream read = check chatStream(name, SCENARIO_GUARDRAIL);
        test:assertEquals(read.err, (), name);
        test:assertEquals(finishReasons(read.chunks), [ai:CONTENT_FILTER], name);
        ai:ModelProvider provider = check streamProvider(name);
        [string[], ai:Error?] [_, err] = check generateText(provider, `scenario:${SCENARIO_GUARDRAIL}`);
        test:assertTrue(err is ai:LlmInvalidGenerationError, string `${name}: ${describe(err)}`);
    }
}
