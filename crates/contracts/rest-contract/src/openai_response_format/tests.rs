use crate::{
    EnforcedStructuredGeneration, OpenAiChatCompletionRequest, OpenAiResponsesRequest,
    OpenAiStructuredOutput, OpenAiStructuredOutputValidationError,
    UNENFORCED_RESPONSE_FORMAT_WARNING, compact_extracted_json_text, extract_json_value_from_text,
};
use serde_json::json;

fn chat_request_with(extra_fields: serde_json::Value) -> OpenAiChatCompletionRequest {
    let mut request_document = json!({
        "model": "mlx-community/Qwen3.5-2B-4bit",
        "messages": [{"role": "user", "content": "O Romeo, Romeo, wherefore art thou Romeo?"}]
    });
    if let serde_json::Value::Object(extra_map) = extra_fields {
        request_document
            .as_object_mut()
            .expect("request document is an object")
            .extend(extra_map);
    }
    serde_json::from_value(request_document).expect("chat request should deserialize")
}

#[test]
fn should_accept_chat_and_responses_structured_output_formats_and_extract_fenced_json() {
    let json_object_parts = chat_request_with(json!({
        "response_format": {"type": "json_object"}
    }))
    .into_parts()
    .expect("json_object response_format should validate");
    assert_eq!(
        json_object_parts.structured_output,
        Some(OpenAiStructuredOutput::JsonObject)
    );

    let json_schema_parts = chat_request_with(json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "romeo_line",
                "schema": {
                    "type": "object",
                    "properties": {"speaker": {"type": "string"}, "play": {"type": "string"}},
                    "required": ["speaker", "play"]
                },
                "strict": true
            }
        }
    }))
    .into_parts()
    .expect("json_schema response_format should validate");
    assert!(matches!(
        json_schema_parts.structured_output,
        Some(OpenAiStructuredOutput::JsonSchema { ref name, strict: true, .. })
            if name == "romeo_line"
    ));

    let responses_request: OpenAiResponsesRequest = serde_json::from_value(json!({
        "model": "mlx-community/Qwen3.5-2B-4bit",
        "input": "O Romeo, Romeo, wherefore art thou Romeo?",
        "text": {"format": {"type": "json_schema", "name": "romeo_line", "schema": {"type": "object"}}}
    }))
    .expect("Responses text.format json_schema should deserialize");
    assert!(matches!(
        responses_request
            .into_parts()
            .expect("valid")
            .structured_output,
        Some(OpenAiStructuredOutput::JsonSchema { .. })
    ));

    let extracted_json = extract_json_value_from_text(
        "Juliet says:\n```json\n{\"speaker\":\"Juliet\",\"play\":\"Romeo and Juliet\"}\n```\n",
    )
    .expect("fenced JSON should extract");
    assert_eq!(
        extracted_json,
        json!({"speaker": "Juliet", "play": "Romeo and Juliet"})
    );
    assert_eq!(compact_extracted_json_text("not json at all"), None);
    assert!(
        UNENFORCED_RESPONSE_FORMAT_WARNING.contains("grammar-constrained decoding unavailable")
    );
}

#[test]
fn should_compile_enforced_structured_outputs_choice_regex_and_json_object() {
    let choice_parts = chat_request_with(json!({
        "structured_outputs": {"choice": ["Juliet", "Romeo"]}
    }))
    .into_parts()
    .expect("choice extra body should validate");
    assert!(matches!(
        choice_parts.enforced_structured_generation,
        Some(EnforcedStructuredGeneration::Choice { .. })
    ));

    let regex_parts = chat_request_with(json!({
        "structured_outputs": {"regex": "[A-Z]+"}
    }))
    .into_parts()
    .expect("a compilable regex must be enforced");
    assert_eq!(
        regex_parts.enforced_structured_generation,
        Some(EnforcedStructuredGeneration::Regex {
            pattern: "[A-Z]+".to_owned(),
        })
    );

    let json_extra_parts = chat_request_with(json!({
        "structured_outputs": {"json": {}}
    }))
    .into_parts()
    .expect("empty json extra body should compile to json_object");
    assert_eq!(
        json_extra_parts.enforced_structured_generation,
        Some(EnforcedStructuredGeneration::JsonObject)
    );
}

#[test]
fn should_reject_unsupported_formats_invalid_regexes_and_unenforced_or_conflicting_grammars() {
    let xml_error = chat_request_with(json!({"response_format": {"type": "xml"}}))
        .into_parts()
        .expect_err("unsupported response_format types must fail");
    assert_eq!(
        xml_error.to_string(),
        OpenAiStructuredOutputValidationError::UnsupportedType {
            format_type: "xml".to_owned(),
        }
        .to_string()
    );

    let broken_regex_error = chat_request_with(json!({"structured_outputs": {"regex": "(["}}))
        .into_parts()
        .expect_err("an uncompilable regex must fail closed");
    assert!(broken_regex_error.to_string().contains("regex"));

    let oversized_pattern = "a".repeat(crate::MAXIMUM_STRUCTURED_REGEX_PATTERN_BYTES + 1);
    let oversized_regex_error =
        chat_request_with(json!({"structured_outputs": {"regex": oversized_pattern}}))
            .into_parts()
            .expect_err("an oversized regex pattern must fail closed");
    assert!(oversized_regex_error.to_string().contains("bounded"));

    let guided_grammar_error =
        chat_request_with(json!({"guided_grammar": "root ::= \"Juliet\" | \"Romeo\""}))
            .validate()
            .expect_err("unenforced guided_grammar must fail closed");
    assert!(guided_grammar_error.to_string().contains("guided_grammar"));

    let conflicting_error = chat_request_with(json!({
        "structured_outputs": {"choice": ["Juliet"]},
        "guided_grammar": "root ::= \"Juliet\""
    }))
    .validate()
    .expect_err("both extra-body fields must fail closed");
    assert!(conflicting_error.to_string().contains("only one"));
}
