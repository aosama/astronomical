use ipc_protocol::{
    ChatAssistantToolCall, ChatAssistantToolFunction, ChatGenerationOutput, ChatToolChoice,
    ChatToolDefinition,
};
use serde_json::json;

use super::{
    DeclaredToolSchemas, build_template_assistant_tool_calls, build_template_tools,
    parse_tool_call_body,
};

fn image_tool_definition() -> ChatToolDefinition {
    ChatToolDefinition {
        name: "generate_image".to_owned(),
        description: Some("Generate an image from a text prompt.".to_owned()),
        parameters_json: json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "steps": {"type": "integer"},
                "hd": {"type": "boolean"},
                "tags": {"type": "array"}
            },
            "required": ["prompt"]
        })
        .to_string(),
    }
}

#[test]
fn should_parse_qwen35_xml_tool_call_with_typed_and_multiline_parameters() {
    let schemas = DeclaredToolSchemas::from_definitions(&[image_tool_definition()]).unwrap();
    let raw = "\n<function=generate_image>\n<parameter=prompt>\nLine 1\nLine 2\n</parameter>\n<parameter=steps>\n4\n</parameter>\n<parameter=hd>\ntrue\n</parameter>\n<parameter=tags>\n[\"sunset\", \"ocean\"]\n</parameter>\n</function>\n";
    let parsed = parse_tool_call_body(raw, 0, &schemas).expect("valid XML call should parse");
    assert_eq!(
        parsed,
        ChatGenerationOutput::ToolCall {
            tool_call_index: 0,
            function_name: "generate_image".to_owned(),
            arguments_json: json!({
                "hd": true,
                "prompt": "Line 1\nLine 2",
                "steps": 4,
                "tags": ["sunset", "ocean"]
            })
            .to_string(),
        }
    );
}

#[test]
fn should_parse_json_fallback_and_preserve_numeric_strings_when_schema_is_string() {
    let schemas = DeclaredToolSchemas::from_definitions(&[image_tool_definition()]).unwrap();
    let numeric_prompt =
        "<function=generate_image>\n<parameter=prompt>\n12345\n</parameter>\n</function>";
    let parsed_xml = parse_tool_call_body(numeric_prompt, 1, &schemas).unwrap();
    assert_eq!(
        parsed_xml,
        ChatGenerationOutput::ToolCall {
            tool_call_index: 1,
            function_name: "generate_image".to_owned(),
            arguments_json: r#"{"prompt":"12345"}"#.to_owned(),
        }
    );

    let json_body = r#"{"name": "generate_image", "arguments": {"prompt": "cat"}}"#;
    let parsed_json = parse_tool_call_body(json_body, 2, &schemas).unwrap();
    assert_eq!(
        parsed_json,
        ChatGenerationOutput::ToolCall {
            tool_call_index: 2,
            function_name: "generate_image".to_owned(),
            arguments_json: r#"{"prompt":"cat"}"#.to_owned(),
        }
    );
}

#[test]
fn should_reject_malformed_tool_calls_and_undeclared_tool_choice() {
    let schemas = DeclaredToolSchemas::default();
    assert!(parse_tool_call_body("", 0, &schemas).is_none());
    assert!(parse_tool_call_body("<function=>\n</function>", 0, &schemas).is_none());
    assert!(parse_tool_call_body("not a tool call", 0, &schemas).is_none());
    assert!(parse_tool_call_body(r#"{"name": "x", "arguments": [1,2]}"#, 0, &schemas).is_none());

    let tools = [image_tool_definition()];
    assert!(
        build_template_tools(&tools, &ChatToolChoice::None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        build_template_tools(
            &tools,
            &ChatToolChoice::Function {
                name: "generate_image".to_owned()
            }
        )
        .unwrap()
        .len(),
        1
    );
    assert!(
        build_template_tools(
            &tools,
            &ChatToolChoice::Function {
                name: "missing".to_owned()
            }
        )
        .is_err()
    );
}

#[test]
fn should_serialize_assistant_history_tool_calls_as_template_objects() {
    let rendered = build_template_assistant_tool_calls(&[ChatAssistantToolCall {
        id: "call_1".to_owned(),
        function: ChatAssistantToolFunction {
            name: "generate_image".to_owned(),
            arguments_json: r#"{"prompt":"alpine lake"}"#.to_owned(),
        },
    }])
    .unwrap();
    assert_eq!(rendered.len(), 1);
    assert_eq!(rendered[0]["function"]["name"], "generate_image");
    assert_eq!(
        rendered[0]["function"]["arguments"]["prompt"],
        "alpine lake"
    );
}
