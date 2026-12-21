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
import ballerina/jballerina.java;

import ballerinax/aws;

// AWS's recommended endpoint for new applications. Signs as `bedrock`.
// https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html

# Qwen models on the Bedrock Runtime endpoint.
# Needs the `bedrock:InvokeModel` IAM permission.
@display {label: "Bedrock Runtime Qwen Model Provider"}
public isolated distinct client class RuntimeQwenModelProvider {
    *ai:ModelProvider;

    private final ApiFamily api;
    private final string wireModelId;
    private final readonly & ModelConverter converter;
    private final BedrockTransport transport;
    private final readonly & InferenceParams params;
    private final map<string> & readonly extraHeaders;
    private final StructuredOutputStyle structuredOutput;

    # + model - A Qwen model id, or any id string the endpoint serves
    # + auth - AWS credentials or a Bedrock API key; `auth:DEFAULT_CREDENTIALS` uses the default chain
    # + region - AWS region, e.g. `aws:US_EAST_1`
    # + apiType - The Bedrock API to call. Defaults to `CONVERSE`
    # + endpoint - FIPS, dual-stack or custom-endpoint options. Derived from the region when unset
    # + maxTokens - Maximum tokens to generate. Pass `()` to omit the field entirely
    # + temperature - Sampling temperature. Unset uses the model's own default
    # + config - Inference, passthrough and transport options
    # + return - `nil` on success; otherwise an `ai:Error`
    public isolated function init(
            @display {label: "Model"} QwenRuntimeModelNames|string model,
            @display {label: "Authentication"} BedrockAuthConfig auth,
            @display {label: "Region"} aws:Region|string region,
            @display {label: "API Type"} QwenRuntimeApi apiType = CONVERSE,
            @display {label: "Endpoint Configuration"} aws:EndpointConfig? endpoint = (),
            @display {label: "Maximum Tokens"} int? maxTokens = DEFAULT_MAX_TOKEN_COUNT,
            @display {label: "Temperature"} decimal? temperature = (),
            @display {label: "Configuration"} *QwenRuntimeConfig config)
            returns ai:Error? {
        Route|error resolved = resolveRuntimeRoute(model, region, apiType);
        [Route, readonly & ModelConverter, BedrockTransport] [route, converter, transport] =
            check resolveSpine("RuntimeQwenModelProvider", auth, resolved, endpoint,
                config?.httpConfig, config?.retryConfig, config?.guardrail);

        self.api = route.api;
        self.wireModelId = route.effectiveModelId;
        self.converter = converter;
        self.transport = transport;
        // Parameters first: on InvokeModel some of them are sent as headers.
        // Qwen3 thinking has no field of its own, so it goes in the passthrough.
        // https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-qwen-qwen3-32b.html
        AdditionalRequestFields? extra = config?.additionalModelRequestFields;
        boolean? enableThinking = config?.enableThinking;
        if enableThinking is boolean {
            extra = foldRequestFields(extra, {"enable_thinking": enableThinking});
        }
        readonly & InferenceParams resolvedParams = buildInferenceParams(maxTokens, temperature,
                config?.stopSequences, extra, config?.serviceTier, config?.latencyOptimized, config?.guardrail);
        check validateParamsForRoute("RuntimeQwenModelProvider", route.api, converter, resolvedParams);
        self.params = resolvedParams;
        self.extraHeaders = buildRouteHeaders(route, config?.guardrail,
                auth, resolvedParams).cloneReadOnly();
        self.structuredOutput =
            structuredOutputStyleFor(converter.toolChoice);
    }

    # Sends a chat request to the model.
    #
    # + messages - Chat messages or a single user message
    # + tools - Tool definitions for function calling
    # + stop - Stop sequence; overrides configured `stopSequences`
    # + return - The assistant message, or an `ai:Error`
    isolated remote function chat(ai:ChatMessage[]|ai:ChatUserMessage messages,
            ai:ChatCompletionFunctions[] tools = [], string? stop = ())
            returns ai:ChatAssistantMessage|ai:Error
        => runChat(self.api, self.wireModelId, self.converter, self.transport,
            self.extraHeaders, self.params, messages, tools, stop);

    # Sends a chat request to the model and streams back the answer as it is generated.
    #
    # The returned stream holds the HTTP connection to the model and the observability span open
    # until it is read to the end or closed. Call `close()` on the stream when you stop reading it
    # early, or the connection and the span stay open.
    #
    # + messages - Chat messages or a single user message
    # + tools - Tool definitions for function calling
    # + stop - Stop sequence; overrides configured `stopSequences`
    # + return - A stream of assistant message chunks, or an `ai:Error`
    isolated remote function chatAsStream(ai:ChatMessage[]|ai:ChatUserMessage messages,
            ai:ChatCompletionFunctions[] tools = [], string? stop = ())
            returns stream<ai:ChatMessageChunk, ai:Error?>|ai:Error
        => runChatAsStream(streamRoute(self.api, self.wireModelId, self.converter, self.extraHeaders,
            self.params), self.transport, messages, tools, stop);

    # Sends the prompt to the model and streams back the answer as text fragments.
    #
    # Streaming produces text only; use `generate` for structured output. When the model stops at
    # its token limit or its content filter, the stream ends with an `ai:LlmInvalidGenerationError`
    # after the text received so far.
    #
    # The returned stream holds the HTTP connection to the model and the observability span open
    # until it is read to the end or closed. Call `close()` on the stream when you stop reading it
    # early, or the connection and the span stay open.
    #
    # + prompt - The prompt to send
    # + return - A stream of text fragments, or an `ai:Error`
    isolated remote function generateAsStream(ai:Prompt prompt) returns stream<string, ai:Error?>|ai:Error
        => runGenerateAsStream(streamRoute(self.api, self.wireModelId, self.converter, self.extraHeaders,
            self.params), self.transport, prompt);

    # Generates a value of the expected type.
    #
    # + prompt - The prompt to use in the chat request
    # + td - Type descriptor of the expected return type
    # + return - A value of the expected type, or an `ai:Error`
    isolated remote function generate(ai:Prompt prompt,
            @display {label: "Expected type"} typedesc<anydata> td = <>)
            returns td|ai:Error = @java:Method {
        'class: "io.ballerina.lib.ai.aws.bedrock.Generator"
    } external;
}
