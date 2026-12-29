use serde_json::json;

use crate::{
    AnthropicMessageParts, AnthropicMessagesRequest, AnthropicMessagesRequestParts,
    AnthropicMessagesValidationError, AnthropicToolChoiceParts, AnthropicUserSegmentParts,
    MAX_IMAGE_PARTS_PER_REQUEST, ThinkingControlsError, ThinkingEffort,
};

// A one-pixel PNG, small enough to inline and real enough to decode.
const ONE_PIXEL_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn parts_of(request_document: serde_json::Value) -> AnthropicMessagesRequestParts {
    serde_json::from_value::<AnthropicMessagesRequest>(request_document)
        .expect("the request should deserialize")
        .into_parts()
        .expect("the request should validate")
}

fn rejection_of(request_document: serde_json::Value) -> AnthropicMessagesValidationError {
    serde_json::from_value::<AnthropicMessagesRequest>(request_document)
        .expect("the request should deserialize")
        .into_parts()
        .expect_err("the request should be rejected")
}

fn minimal_request() -> serde_json::Value {
    json!({
        "model": "local-model",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Shall I compare thee to a summer's day?"}]
    })
}

fn tool_conversation_request() -> serde_json::Value {
    let mut request_document = minimal_request();
    request_document["tools"] = json!([{
        "name": "read_sonnet",
        "description": "Reads one sonnet",
        "input_schema": {"type": "object", "properties": {"number": {"type": "integer"}}}
    }]);
    request_document["messages"] = json!([
        {"role": "user", "content": "Read sonnet 18."},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "I should read it.", "signature": ""},
            {"type": "tool_use", "id": "toolu_1", "name": "read_sonnet", "input": {"number": 18}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1",
             "content": [{"type": "text", "text": "Shall I compare thee"}]},
            {"type": "text", "text": "Now summarize it."}
        ]}
    ]);
    request_document
}

/// The top-level shape Claude Code sends on every request: adaptive thinking
/// with a display preference, an effort level, and context-management edits.
fn claude_code_shaped_request() -> serde_json::Value {
    let mut request_document = minimal_request();
    request_document["thinking"] = json!({"type": "adaptive", "display": "omitted"});
    request_document["output_config"] = json!({"effort": "high"});
    request_document["context_management"] =
        json!({"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]});
    request_document
}

fn system_turn_request(referenced_tool_name: &str) -> serde_json::Value {
    let mut request_document = minimal_request();
    request_document["tools"] = json!([{"name": "read_play"}]);
    request_document["messages"] = json!([
        {"role": "user", "content": "Read the play."},
        {"role": "system", "content": [
            {"type": "text", "text": "The working directory changed."},
            {"type": "tool_addition", "tool": {"type": "tool_reference", "name": referenced_tool_name},
             "cache_control": {"type": "ephemeral"}}
        ]}
    ]);
    request_document
}

/// The second-turn shape Claude Code sends once it loads a deferred tool:
/// a `tool_definition` addition carrying the whole tool.
fn tool_definition_addition_request(added_tool_name: &str) -> serde_json::Value {
    let mut request_document = minimal_request();
    request_document["tools"] = json!([{"name": "read_play"}]);
    request_document["messages"] = json!([
        {"role": "user", "content": "Read the play."},
        {"role": "system", "content": [
            {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {
                "name": added_tool_name,
                "description": "Searches the folio",
                "input_schema": {"type": "object", "properties": {"line": {"type": "string"}}}
            }}},
            {"type": "tool_addition", "tool": {"type": "tool_reference", "name": added_tool_name}}
        ]}
    ]);
    request_document
}

#[test]
fn should_accept_minimal_system_tool_and_base64_image_turns() {
    let mut minimal_with_system = minimal_request();
    minimal_with_system["system"] = json!([
        {"type": "text", "text": "You are a sonneteer.", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Answer in iambic pentameter."}
    ]);
    minimal_with_system["metadata"] = json!({"user_id": "local"});
    minimal_with_system["stop_sequences"] = json!([]);
    minimal_with_system["tool_choice"] = json!({"type": "none"});
    let minimal_parts = parts_of(minimal_with_system);
    assert_eq!(minimal_parts.model, "local-model");
    assert_eq!(minimal_parts.maximum_output_tokens, 64);
    assert_eq!(minimal_parts.tool_choice, AnthropicToolChoiceParts::None);
    assert_eq!(
        minimal_parts.system.as_deref(),
        Some("You are a sonneteer.\n\nAnswer in iambic pentameter.")
    );

    let tool_parts = parts_of(tool_conversation_request());
    assert_eq!(tool_parts.tools[0].name, "read_sonnet");
    assert!(matches!(
        &tool_parts.messages[1],
        AnthropicMessageParts::Assistant { thinking, tool_uses, .. }
            if thinking == "I should read it." && tool_uses[0].input_json == r#"{"number":18}"#
    ));
    assert!(matches!(
        &tool_parts.messages[2],
        AnthropicMessageParts::User { segments }
            if matches!(&segments[0], AnthropicUserSegmentParts::ToolResult { tool_use_id, text, is_error: false, .. }
                if tool_use_id == "toolu_1" && text == "Shall I compare thee")
            && segments[1] == AnthropicUserSegmentParts::Text("Now summarize it.".to_owned())
    ));

    let mut image_request = minimal_request();
    image_request["messages"] = json!([{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ONE_PIXEL_PNG_BASE64}},
        {"type": "text", "text": "Describe this."}
    ]}]);
    let AnthropicMessageParts::User { segments } = &parts_of(image_request).messages[0] else {
        panic!("the turn should be a user turn");
    };
    assert!(
        matches!(&segments[0], AnthropicUserSegmentParts::Image(image) if image.mime_type() == "image/png")
    );
}

#[test]
fn should_map_thinking_modes_display_preferences_and_effort_controls() {
    for (thinking_object, expected_budget, expected_omitted) in [
        (
            json!({"type": "enabled", "budget_tokens": 2048}),
            Some(2048),
            false,
        ),
        (json!({"type": "disabled"}), Some(0), false),
        (
            json!({"type": "adaptive", "display": "summarized"}),
            None,
            false,
        ),
        (
            json!({"type": "adaptive", "display": "omitted"}),
            None,
            true,
        ),
    ] {
        let mut request_document = minimal_request();
        request_document["thinking"] = thinking_object;
        let request_parts = parts_of(request_document);
        assert_eq!(request_parts.thinking_budget, expected_budget);
        assert_eq!(request_parts.is_thinking_display_omitted, expected_omitted);
    }

    let claude_code_parts = parts_of(claude_code_shaped_request());
    assert_eq!(claude_code_parts.thinking_budget, Some(16_384));
    assert!(claude_code_parts.is_thinking_budget_effort_fallback);
    assert_eq!(
        claude_code_parts.reasoning_effort,
        Some(ThinkingEffort::High)
    );

    let mut disabled_override_request = claude_code_shaped_request();
    disabled_override_request["thinking"] = json!({"type": "disabled"});
    let disabled_parts = parts_of(disabled_override_request);
    assert_eq!(disabled_parts.thinking_budget, Some(0));
    assert!(!disabled_parts.is_thinking_budget_effort_fallback);
    assert_eq!(disabled_parts.reasoning_effort, Some(ThinkingEffort::Off));

    let mut explicit_budget_request = minimal_request();
    explicit_budget_request["thinking"] = json!({"type": "enabled", "budget_tokens": 2048});
    explicit_budget_request["output_config"] = json!({"effort": "xhigh"});
    let explicit_parts = parts_of(explicit_budget_request);
    assert_eq!(explicit_parts.thinking_budget, Some(2048));
    assert!(!explicit_parts.is_thinking_budget_effort_fallback);
    assert_eq!(explicit_parts.reasoning_effort, Some(ThinkingEffort::Xhigh));
}

#[test]
fn should_track_mid_conversation_system_turns_and_deferred_tool_additions() {
    let system_turn_parts = parts_of(system_turn_request("read_play"));
    assert_eq!(
        system_turn_parts.messages[1],
        AnthropicMessageParts::System {
            text: "The working directory changed.".to_owned(),
            referenced_tool_names: vec!["read_play".to_owned()],
            added_tools: Vec::new(),
        }
    );

    let added_tool_parts = parts_of(tool_definition_addition_request("search_folio"));
    let declared_names: Vec<&str> = added_tool_parts
        .tools
        .iter()
        .map(|tool_definition| tool_definition.name.as_str())
        .collect();
    assert_eq!(declared_names, ["read_play", "search_folio"]);
    assert_eq!(
        parts_of(tool_definition_addition_request("read_play"))
            .tools
            .len(),
        1
    );
}

#[test]
fn should_enforce_token_model_and_sampling_parameter_boundaries() {
    for (max_tokens, temperature) in [(1_u32, 0.0), (65_535, 1.0)] {
        let mut valid_boundary_request = minimal_request();
        valid_boundary_request["max_tokens"] = json!(max_tokens);
        valid_boundary_request["temperature"] = json!(temperature);
        let boundary_parts = parts_of(valid_boundary_request);
        assert_eq!(boundary_parts.maximum_output_tokens, max_tokens);
        assert_eq!(boundary_parts.temperature, Some(temperature));
    }

    for invalid_max_tokens in [0_u64, 65_536] {
        let mut request_document = minimal_request();
        request_document["max_tokens"] = json!(invalid_max_tokens);
        assert!(matches!(
            rejection_of(request_document),
            AnthropicMessagesValidationError::OutputTokenCountOutOfRange { .. }
        ));
    }

    let mut empty_model_request = minimal_request();
    empty_model_request["model"] = json!("");
    assert_eq!(
        rejection_of(empty_model_request),
        AnthropicMessagesValidationError::EmptyModel
    );

    for (parameter_name, out_of_range_number) in [("temperature", 1.5), ("top_p", 1.01)] {
        let mut request_document = minimal_request();
        request_document[parameter_name] = json!(out_of_range_number);
        assert_eq!(
            rejection_of(request_document),
            AnthropicMessagesValidationError::SamplingParameterOutOfRange { parameter_name }
        );
    }
}

#[test]
fn should_reject_unsupported_top_level_options_and_unknown_fields() {
    for (field_name, field_payload, expected_option_name) in [
        ("stop_sequences", json!(["\n\nHuman:"]), "stop_sequences"),
        ("top_k", json!(40), "top_k"),
        ("tool_choice", json!({"type": "any"}), "tool_choice.type"),
        (
            "tool_choice",
            json!({"type": "auto", "disable_parallel_tool_use": true}),
            "tool_choice.disable_parallel_tool_use",
        ),
        ("thinking", json!({"type": "sometimes"}), "thinking.type"),
        (
            "thinking",
            json!({"type": "adaptive", "display": "interpretive_dance"}),
            "thinking.display",
        ),
        (
            "output_config",
            json!({"format": {"type": "json_schema"}}),
            "output_config",
        ),
    ] {
        let mut request_document = minimal_request();
        request_document[field_name] = field_payload;
        assert_eq!(
            rejection_of(request_document),
            AnthropicMessagesValidationError::UnsupportedOption {
                option_name: expected_option_name
            }
        );
    }

    let mut unknown_field_request = minimal_request();
    unknown_field_request["mcp_servers"] = json!([]);
    assert_eq!(
        rejection_of(unknown_field_request),
        AnthropicMessagesValidationError::UnknownField {
            field_name: "mcp_servers".to_owned()
        }
    );
}

#[test]
fn should_reject_missing_thinking_budgets_and_conflicting_or_unknown_effort_controls() {
    for missing_budget_thinking in [
        json!({"type": "enabled"}),
        json!({"type": "enabled", "budget_tokens": 0}),
    ] {
        let mut request_document = minimal_request();
        request_document["thinking"] = missing_budget_thinking;
        assert_eq!(
            rejection_of(request_document),
            AnthropicMessagesValidationError::ThinkingBudgetRequired
        );
    }

    for disabling_effort in ["off", "none"] {
        let mut request_document = minimal_request();
        request_document["thinking"] = json!({"type": "enabled", "budget_tokens": 2048});
        request_document["output_config"] = json!({"effort": disabling_effort});
        assert_eq!(
            rejection_of(request_document),
            AnthropicMessagesValidationError::ThinkingControls(
                ThinkingControlsError::ThinkingDisabledWhileBudgetRequested {
                    thinking_budget: 2048,
                }
            )
        );
    }

    let mut unknown_effort_request = claude_code_shaped_request();
    unknown_effort_request["output_config"] = json!({"effort": "ludicrous"});
    assert!(matches!(
        rejection_of(unknown_effort_request),
        AnthropicMessagesValidationError::ThinkingControls(_)
    ));
}

#[test]
fn should_reject_invalid_messages_roles_and_misplaced_content_blocks() {
    let mut request_document = minimal_request();
    request_document["messages"] = json!([]);
    assert_eq!(
        rejection_of(request_document.clone()),
        AnthropicMessagesValidationError::EmptyMessages
    );
    request_document["messages"] = json!([{"role": "user", "content": []}]);
    assert_eq!(
        rejection_of(request_document.clone()),
        AnthropicMessagesValidationError::EmptyMessageContent
    );
    request_document["messages"] = json!([{"role": "tool", "content": "hello"}]);
    assert!(matches!(
        rejection_of(request_document.clone()),
        AnthropicMessagesValidationError::UnsupportedRole { .. }
    ));
    request_document["messages"] = json!([{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}]}]);
    assert!(matches!(
        rejection_of(request_document.clone()),
        AnthropicMessagesValidationError::UnsupportedImageSource { .. }
    ));
    request_document["messages"] = json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": [{"type": "redacted_thinking", "data": "opaque"}]}]);
    assert_eq!(
        rejection_of(request_document),
        AnthropicMessagesValidationError::UnsupportedReasoningReplay
    );

    let image_block = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ONE_PIXEL_PNG_BASE64}});
    for (messages_payload, system_payload, expected_location) in [
        (
            json!([{"role": "user", "content": "hi"}, {"role": "assistant", "content": [image_block]}]),
            serde_json::Value::Null,
            "assistant message",
        ),
        (
            json!([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "tool_use", "id": "t2", "name": "read", "input": {}}]}]}]),
            serde_json::Value::Null,
            "tool_result content",
        ),
        (
            json!([{"role": "user", "content": "hi"}]),
            json!([{"type": "image", "text": ""}]),
            "system",
        ),
    ] {
        let mut role_block_request = minimal_request();
        role_block_request["messages"] = messages_payload;
        if !system_payload.is_null() {
            role_block_request["system"] = system_payload;
        }
        assert_eq!(
            rejection_of(role_block_request),
            AnthropicMessagesValidationError::UnsupportedContentBlock {
                location: expected_location
            }
        );
    }
}

#[test]
fn should_reject_invalid_tool_declarations_and_malformed_system_tool_additions() {
    let mut server_tool_request = minimal_request();
    server_tool_request["tools"] = json!([{"type": "web_search_20250305", "name": "web_search"}]);
    assert!(matches!(
        rejection_of(server_tool_request),
        AnthropicMessagesValidationError::UnsupportedToolType { .. }
    ));

    let mut invalid_name_request = minimal_request();
    invalid_name_request["tools"] = json!([{"name": "read play"}]);
    assert!(matches!(
        rejection_of(invalid_name_request),
        AnthropicMessagesValidationError::InvalidToolName { .. }
    ));

    let deep_schema = (0..crate::MAX_TOOL_SCHEMA_NESTING_DEPTH).fold(
        json!({"type": "object"}),
        |inner_schema, _| json!({"properties": inner_schema}),
    );
    let mut deep_schema_request = minimal_request();
    deep_schema_request["tools"] = json!([{"name": "read_play", "input_schema": deep_schema}]);
    assert!(matches!(
        rejection_of(deep_schema_request),
        AnthropicMessagesValidationError::ToolSchemaNestingTooDeep { .. }
    ));

    assert_eq!(
        rejection_of(tool_definition_addition_request("search folio")),
        AnthropicMessagesValidationError::InvalidToolName {
            tool_name: "search folio".to_owned()
        }
    );
    assert_eq!(
        rejection_of(system_turn_request("burn_the_globe")),
        AnthropicMessagesValidationError::UndeclaredToolReference {
            tool_name: "burn_the_globe".to_owned()
        }
    );

    for malformed_addition in [
        json!({"type": "tool_addition", "tool": {"type": "tool_definition"}}),
        json!({"type": "tool_addition", "tool": {"type": "custom", "name": "new_tool"}}),
    ] {
        let mut request_document = minimal_request();
        request_document["messages"] = json!([{"role": "user", "content": "hi"}, {"role": "system", "content": [malformed_addition]}]);
        assert_eq!(
            rejection_of(request_document),
            AnthropicMessagesValidationError::UnsupportedContentBlock {
                location: "system message"
            }
        );
    }
}

#[test]
fn should_reject_inline_images_exceeding_count_or_decoded_byte_budgets() {
    let single_pixel_block = json!({"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": ONE_PIXEL_PNG_BASE64
    }});
    let mut too_many_images_request = minimal_request();
    too_many_images_request["messages"] = json!([{
        "role": "user",
        "content": vec![single_pixel_block; MAX_IMAGE_PARTS_PER_REQUEST + 1]
    }]);
    assert!(rejection_of(too_many_images_request).is_request_too_large());

    // Four images just under the per-image cap together exceed the
    // request-wide inline-media budget.
    let near_cap_image_bytes = vec![0_u8; crate::MAX_IMAGE_DECODED_BYTES - 1];
    let near_cap_image_base64 = base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        &near_cap_image_bytes,
    );
    let near_cap_block = json!({"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": near_cap_image_base64
    }});
    let mut byte_budget_request = minimal_request();
    byte_budget_request["messages"] = json!([{"role": "user", "content": vec![near_cap_block; 4]}]);

    let validation_error = rejection_of(byte_budget_request);
    assert!(matches!(
        validation_error,
        AnthropicMessagesValidationError::InlineMediaExceedsBudget { .. }
    ));
    assert!(validation_error.is_request_too_large());
}
