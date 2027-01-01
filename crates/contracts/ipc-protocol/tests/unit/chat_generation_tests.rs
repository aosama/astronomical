use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationCommand,
    ChatGenerationFailureReason, ChatGenerationSettings, ChatMessage, ChatModelCapabilities,
    ChatToolChoice, ChatToolDefinition, RequestId,
};

#[test]
fn should_serialize_one_structured_chat_generation_command_without_rest_types() {
    let chat_generation_command = ChatGenerationCommand {
        request_id: RequestId::new(44),
        model: "astronomical/fake-mixture-of-experts".to_owned(),
        messages: vec![
            ChatMessage::System {
                content: "You are a coding assistant.".to_owned(),
            },
            ChatMessage::Assistant {
                content: None,
                reasoning_content: Some("I should inspect the repository.".to_owned()),
                tool_calls: vec![ChatAssistantToolCall {
                    id: "call_1".to_owned(),
                    function: ChatAssistantToolFunction {
                        name: "glob".to_owned(),
                        arguments_json: r#"{"pattern":"src/**/*.rs"}"#.to_owned(),
                    },
                }],
            },
            ChatMessage::tool_result("call_1", "src/lib.rs", Vec::new()),
            ChatMessage::User {
                content: "Summarize the source files.".to_owned(),
                images: Vec::new(),
            },
        ],
        tools: vec![ChatToolDefinition {
            name: "glob".to_owned(),
            description: Some("List matching files.".to_owned()),
            parameters_json: r#"{"type":"object","properties":{"pattern":{"type":"string"}}}"#
                .to_owned(),
        }],
        tool_choice: ChatToolChoice::Auto,
        settings: ChatGenerationSettings {
            temperature_thousandths: Some(600),
            top_p_thousandths: Some(950),
            repetition_penalty_thousandths: Some(1_100),
            seed: Some(7),
            ..ChatGenerationSettings::with_max_output_tokens(512)
        },
        structured_generation: None,
    };

    assert_eq!(
        serde_json::to_string(&chat_generation_command)
            .expect("the structured chat payload should serialize"),
        r#"{"request_id":44,"model":"astronomical/fake-mixture-of-experts","messages":[{"role":"system","content":"You are a coding assistant."},{"role":"assistant","content":null,"reasoning_content":"I should inspect the repository.","tool_calls":[{"id":"call_1","function":{"name":"glob","arguments_json":"{\"pattern\":\"src/**/*.rs\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"src/lib.rs","images":[]},{"role":"user","content":"Summarize the source files.","images":[]}],"tools":[{"name":"glob","description":"List matching files.","parameters_json":"{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\"}}}"}],"tool_choice":{"kind":"auto"},"settings":{"max_output_tokens":512,"temperature_thousandths":600,"top_p_thousandths":950,"repetition_penalty_thousandths":1100,"seed":7,"thinking_budget":null}}"#
    );
}

#[test]
fn should_round_trip_a_typed_context_length_exceeded_failure() {
    let failure_reason = ChatGenerationFailureReason::ContextLengthExceeded {
        actual_total_context_tokens: 262_145,
        maximum_context_tokens: 262_144,
    };

    let serialized_failure =
        serde_json::to_string(&failure_reason).expect("the context failure should serialize");
    let deserialized_failure =
        serde_json::from_str::<ChatGenerationFailureReason>(&serialized_failure)
            .expect("the context failure should deserialize");

    assert_eq!(deserialized_failure, failure_reason);
    assert!(serialized_failure.contains("context_length_exceeded"));
    assert!(serialized_failure.contains("262145"));
}

#[test]
fn should_round_trip_ready_model_capabilities_with_vision_support() {
    let model_capabilities = ChatModelCapabilities {
        supports_reasoning: true,
        supports_tool_calls: true,
        has_vision: true,
        max_input_tokens: 241_664,
        max_output_tokens: 20_480,
        context_window: 262_144,
        reasoning_efforts: Vec::new(),
        default_reasoning_effort: None,
    };

    let serialized_model_capabilities = serde_json::to_string(&model_capabilities)
        .expect("ready model capabilities should serialize");
    let deserialized_model_capabilities =
        serde_json::from_str::<ChatModelCapabilities>(&serialized_model_capabilities)
            .expect("ready model capabilities should deserialize");

    assert_eq!(deserialized_model_capabilities, model_capabilities);
    assert!(serialized_model_capabilities.contains(r#""has_vision":true"#));
    assert!(!serialized_model_capabilities.contains("reasoning_efforts"));
    assert!(!serialized_model_capabilities.contains("default_reasoning_effort"));
}

#[test]
fn should_round_trip_non_default_thinking_settings_and_default_legacy_settings_json() {
    use ipc_protocol::ReasoningEffort;

    let non_default_settings = ChatGenerationSettings {
        max_output_tokens: Some(4_096),
        temperature_thousandths: Some(700),
        top_p_thousandths: Some(950),
        repetition_penalty_thousandths: None,
        seed: None,
        thinking_budget: Some(16_384),
        is_thinking_budget_effort_fallback: true,
        reasoning_effort: Some(ReasoningEffort::Xhigh),
        preserve_thinking: false,
        pinned_prefix_breakpoints: Vec::new(),
    };
    let serialized_settings = serde_json::to_string(&non_default_settings)
        .expect("non-default settings should serialize");
    assert!(serialized_settings.contains(r#""is_thinking_budget_effort_fallback":true"#));
    assert!(serialized_settings.contains(r#""reasoning_effort":"xhigh""#));
    assert!(serialized_settings.contains(r#""preserve_thinking":false"#));
    let deserialized_settings: ChatGenerationSettings = serde_json::from_str(&serialized_settings)
        .expect("non-default settings should deserialize");
    assert_eq!(deserialized_settings, non_default_settings);

    let legacy_json = r#"{"max_output_tokens":512,"temperature_thousandths":null,"top_p_thousandths":null,"seed":null}"#;
    let decoded_legacy_settings: ChatGenerationSettings = serde_json::from_str(legacy_json)
        .expect("legacy settings JSON should decode with defaults");
    assert_eq!(decoded_legacy_settings.max_output_tokens, Some(512));
    assert!(!decoded_legacy_settings.is_thinking_budget_effort_fallback);
    assert_eq!(decoded_legacy_settings.reasoning_effort, None);
    assert!(decoded_legacy_settings.preserve_thinking);

    let unbounded_settings = ChatGenerationSettings::unbounded();
    let unbounded_json =
        serde_json::to_string(&unbounded_settings).expect("unbounded settings should serialize");
    let decoded_unbounded: ChatGenerationSettings =
        serde_json::from_str(&unbounded_json).expect("unbounded settings should deserialize");
    assert_eq!(decoded_unbounded, unbounded_settings);
    assert_eq!(decoded_unbounded.max_output_tokens, None);

    let unknown_effort_json = r#"{"max_output_tokens":512,"temperature_thousandths":null,"top_p_thousandths":null,"seed":null,"reasoning_effort":"medium"}"#;
    assert!(serde_json::from_str::<ChatGenerationSettings>(unknown_effort_json).is_err());
}

#[test]
fn should_round_trip_one_chat_command_with_a_user_message_image() {
    let chat_generation_command = ChatGenerationCommand {
        request_id: RequestId::new(99),
        model: "astronomical/fake-mixture-of-experts".to_owned(),
        messages: vec![ChatMessage::User {
            content: "What is in this picture?".to_owned(),
            images: vec![ipc_protocol::ChatImageInput {
                mime_type: "image/png".to_owned(),
                decoded_bytes: vec![0x89, 0x50, 0x4E, 0x47],
            }],
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings::with_max_output_tokens(16),
        structured_generation: None,
    };

    let serialized_json = serde_json::to_string(&chat_generation_command)
        .expect("the chat command with one image should serialize");
    assert!(serialized_json.contains(r#""decoded_bytes":"iVBORw==""#));
    assert!(!serialized_json.contains(r#""decoded_bytes":["#));
    let deserialized_command: ChatGenerationCommand = serde_json::from_str(&serialized_json)
        .expect("the chat command with one image should round-trip");
    assert_eq!(deserialized_command, chat_generation_command);
    let user_message = match deserialized_command.messages.as_slice() {
        [ChatMessage::User { content, images }] => {
            assert_eq!(content, "What is in this picture?");
            images
        }
        other => panic!("expected one user message with images, got {other:?}"),
    };
    assert_eq!(user_message.len(), 1);
    assert_eq!(user_message[0].mime_type, "image/png");
    assert_eq!(user_message[0].decoded_bytes, vec![0x89, 0x50, 0x4E, 0x47]);
}

#[test]
fn should_default_an_omitted_repetition_penalty_to_neutral() {
    let serialized_chat_generation_command = r#"{"request_id":9,"model":"astronomical/fake-mixture-of-experts","messages":[{"role":"user","content":"Summarize the source files."}],"tools":[],"tool_choice":{"kind":"auto"},"settings":{"max_output_tokens":64,"temperature_thousandths":600,"top_p_thousandths":950,"seed":null,"thinking_budget":null}}"#;

    let deserialized_command: ChatGenerationCommand =
        serde_json::from_str(serialized_chat_generation_command)
            .expect("a settings payload without a repetition penalty should deserialize");

    assert_eq!(
        deserialized_command.settings.repetition_penalty_thousandths, None,
        "an omitted penalty must resolve through the ladder, never invent a non-neutral one"
    );
}

#[test]
fn should_round_trip_tool_message_images_and_default_omitted_images_to_empty() {
    let png_header = vec![0x89, 0x50, 0x4E, 0x47];
    let tool_with_image = ChatMessage::tool_result(
        "call_shot",
        "captured",
        vec![ipc_protocol::ChatImageInput {
            mime_type: "image/png".to_owned(),
            decoded_bytes: png_header,
        }],
    );
    let serialized = serde_json::to_string(&tool_with_image).expect("tool message serializes");
    let round_tripped: ChatMessage =
        serde_json::from_str(&serialized).expect("tool message round-trips");
    assert_eq!(round_tripped, tool_with_image);
    assert_eq!(round_tripped.images().len(), 1);

    let legacy_tool_json = r#"{"role":"tool","tool_call_id":"call_old","content":"text only"}"#;
    let legacy_tool: ChatMessage = serde_json::from_str(legacy_tool_json)
        .expect("legacy tool message without images field deserializes");
    assert!(legacy_tool.images().is_empty());
}
