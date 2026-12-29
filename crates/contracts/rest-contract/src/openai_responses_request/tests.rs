use crate::{
    OpenAiResponseInputItemParts, OpenAiResponseInputParts, OpenAiResponsesRequest,
    OpenAiResponsesRequestParts,
};

fn validated_parts(request_json: &str) -> OpenAiResponsesRequestParts {
    serde_json::from_str::<OpenAiResponsesRequest>(request_json)
        .expect("the Responses request should deserialize")
        .into_parts()
        .expect("the Responses request should validate")
}

#[test]
fn should_parse_string_and_omitted_settings_requests_and_reasoning_effort() {
    let explicit_parts = validated_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "Explain the repository.",
            "max_output_tokens": 512,
            "temperature": 0.6,
            "top_p": 0.95
        }"#,
    );
    assert_eq!(explicit_parts.model, "astronomical/fake-mixture-of-experts");
    assert_eq!(
        explicit_parts.input,
        OpenAiResponseInputParts::Text("Explain the repository.".to_owned())
    );
    assert_eq!(explicit_parts.maximum_output_tokens, 512);
    assert_eq!(explicit_parts.requested_maximum_output_tokens, Some(512));
    assert_eq!(explicit_parts.temperature, Some(0.6));
    assert_eq!(explicit_parts.top_p, Some(0.95));
    assert!(!explicit_parts.stream);

    let omitted_parts = validated_parts(
        r#"{"model":"ornith","input":"hello","include":["reasoning.encrypted_content"]}"#,
    );
    let response_configuration = omitted_parts.response_configuration();
    assert_eq!(omitted_parts.requested_maximum_output_tokens, None);
    assert_eq!(omitted_parts.temperature, None);
    assert_eq!(omitted_parts.top_p, None);
    assert_eq!(response_configuration.max_output_tokens, None);
    assert_eq!(response_configuration.temperature, None);
    assert_eq!(response_configuration.top_p, None);

    let effort_parts =
        validated_parts(r#"{"model":"ornith","input":"hello","reasoning":{"effort":"medium"}}"#);
    assert_eq!(effort_parts.thinking_budget, Some(8192));
}

#[test]
fn should_preserve_ordered_replay_items_and_decode_data_uri_images() {
    let replay_parts = validated_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "instructions": "Be precise.",
            "input": [
                {"role":"user","content":[{"type":"input_text","text":"Inspect the repository."}]},
                {"type":"reasoning","id":"rs_prior","summary":[],"content":[{"type":"reasoning_text","text":"I should inspect files."}]},
                {"type":"message","id":"msg_prior","role":"assistant","status":"completed","content":[{"type":"output_text","text":"I will inspect it.","annotations":[],"logprobs":[]}]},
                {"type":"function_call","id":"fc_prior","call_id":"call_prior","name":"glob","arguments":"{\"pattern\":\"**/*.rs\"}","status":"completed"},
                {"type":"function_call_output","call_id":"call_prior","output":"src/lib.rs"}
            ]
        }"#,
    );
    assert_eq!(replay_parts.instructions.as_deref(), Some("Be precise."));
    let OpenAiResponseInputParts::Items(replay_items) = replay_parts.input else {
        panic!("expected ordered response input items");
    };
    let item_kinds: Vec<&str> = replay_items
        .iter()
        .map(OpenAiResponseInputItemParts::kind_name)
        .collect();
    assert_eq!(
        item_kinds,
        [
            "user_message",
            "reasoning",
            "assistant_message",
            "function_call",
            "function_call_output",
        ]
    );

    let red_pixel_png_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    let image_parts = validated_parts(&format!(
        r#"{{
            "model":"astronomical/fake-mixture-of-experts",
            "input":[{{
                "role":"user",
                "content":[
                    {{"type":"input_text","text":"Describe this image."}},
                    {{"type":"input_image","image_url":"data:image/png;base64,{red_pixel_png_base64}","detail":"auto"}}
                ]
            }}]
        }}"#
    ));
    let OpenAiResponseInputParts::Items(image_items) = image_parts.input else {
        panic!("expected response input items");
    };
    let OpenAiResponseInputItemParts::UserMessage { content, images } = &image_items[0] else {
        panic!("expected a user message");
    };
    assert_eq!(content, "Describe this image.");
    assert_eq!(images.len(), 1);
    assert_eq!(images[0].mime_type(), "image/png");
}

#[test]
fn should_accept_function_tools_strict_variants_and_compatibility_fields() {
    let broad_parts = validated_parts(
        r#"{
            "model":"astronomical/fake-mixture-of-experts",
            "input":"List Rust files.",
            "tools":[{
                "type":"function",
                "name":"glob",
                "description":"List matching files.",
                "parameters":{"type":"object","properties":{"pattern":{"type":"string"}}},
                "strict":false
            }],
            "tool_choice":"none",
            "metadata":{"session":"local"},
            "store":false,
            "background":false,
            "truncation":"disabled",
            "service_tier":"auto",
            "user":"single-user",
            "safety_identifier":"local-user",
            "prompt_cache_key":"session-prefix"
        }"#,
    );
    assert_eq!(broad_parts.tools.len(), 1);
    assert_eq!(broad_parts.tools[0].name, "glob");
    assert!(!broad_parts.tools[0].strict);
    assert_eq!(broad_parts.tool_choice.kind_name(), "none");
    assert_eq!(
        broad_parts.metadata.get("session").map(String::as_str),
        Some("local")
    );

    // Issue #1323: Responses echoes `strict: true` and treats `strict: null` like omission.
    for (strict_json, expected_strict) in [("true", true), ("null", false)] {
        let tool_parts = validated_parts(&format!(
            r#"{{
                "model":"astronomical/fake-mixture-of-experts",
                "input":"List Rust files.",
                "tools":[{{"type":"function","name":"glob","parameters":{{"type":"object"}},"strict":{strict_json}}}]
            }}"#
        ));
        assert_eq!(tool_parts.tools[0].strict, expected_strict);
    }
}

#[test]
fn should_reject_unsupported_options_foreign_items_and_unenforced_guided_grammar() {
    for (request_json, expected_error_fragment) in [
        (
            r#"{"model":"ornith","input":"hello","previous_response_id":"resp_prior"}"#,
            "previous_response_id",
        ),
        (
            r#"{"model":"ornith","input":"hello","text":{"verbosity":"high"}}"#,
            "text.verbosity",
        ),
        (
            r#"{"model":"ornith","input":"hello","tools":[{"type":"web_search"}]}"#,
            "tools[].type",
        ),
        (
            r#"{"model":"ornith","input":[{"type":"file_search_call","id":"fs_1","queries":["docs"]}]}"#,
            "file_search_call",
        ),
        (
            r#"{"model":"ornith","input":"hello","guided_grammar":"root ::= \"Juliet\""}"#,
            "guided_grammar",
        ),
    ] {
        let validation_error = serde_json::from_str::<OpenAiResponsesRequest>(request_json)
            .expect("recognized Responses shapes should deserialize before semantic validation")
            .into_parts()
            .expect_err("unsupported or unenforced Responses options must fail closed");
        assert!(
            validation_error
                .to_string()
                .contains(expected_error_fragment),
            "expected {expected_error_fragment} in {validation_error}"
        );
    }
}
