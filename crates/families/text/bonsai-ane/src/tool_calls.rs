//! Qwen3.5-compatible tool-definition rendering and `<tool_call>` parsing for
//! pure-ANE Ternary-Bonsai-2-2B.

use std::collections::BTreeMap;

use ipc_protocol::{
    ChatAssistantToolCall, ChatGenerationFailureReason, ChatGenerationOutput, ChatToolChoice,
    ChatToolDefinition,
};
use serde_json::{Map, Value, json};

const FUNCTION_OPEN_PREFIX: &str = "<function=";
const FUNCTION_CLOSE_TAG: &str = "</function>";
const PARAMETER_OPEN_PREFIX: &str = "<parameter=";
const PARAMETER_CLOSE_TAG: &str = "</parameter>";

/// Parameter JSON Schema types declared for each tool in one chat request, used
/// to coerce Qwen3.5 XML parameter text back into typed JSON values.
#[derive(Clone, Debug, Default)]
pub(crate) struct DeclaredToolSchemas {
    parameter_types_by_tool: BTreeMap<String, BTreeMap<String, String>>,
}

impl DeclaredToolSchemas {
    pub(crate) fn from_definitions(
        tools: &[ChatToolDefinition],
    ) -> Result<Self, ChatGenerationFailureReason> {
        let mut parameter_types_by_tool = BTreeMap::new();
        for tool in tools {
            let schema_value = parse_json_object(&tool.parameters_json, "tool parameters")?;
            let param_types = extract_property_types(&schema_value);
            parameter_types_by_tool.insert(tool.name.clone(), param_types);
        }
        Ok(Self {
            parameter_types_by_tool,
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.parameter_types_by_tool.is_empty()
    }

    fn parameter_type(&self, function_name: &str, parameter_name: &str) -> Option<&str> {
        self.parameter_types_by_tool
            .get(function_name)
            .and_then(|params| params.get(parameter_name))
            .map(String::as_str)
    }
}

/// Converts declared IPC tools into the OpenAI-shaped JSON objects expected by
/// Ternary-Bonsai's upstream `chat_template.jinja`, honoring `tool_choice`.
pub(crate) fn build_template_tools(
    tools: &[ChatToolDefinition],
    tool_choice: &ChatToolChoice,
) -> Result<Vec<Value>, ChatGenerationFailureReason> {
    if tools.is_empty() || matches!(tool_choice, ChatToolChoice::None) {
        return Ok(Vec::new());
    }
    let selected_tools = select_tools_for_choice(tools, tool_choice)?;
    let mut rendered = Vec::with_capacity(selected_tools.len());
    for tool in selected_tools {
        let parameters = parse_json_object(&tool.parameters_json, "tool parameters")?;
        let mut function_body = Map::new();
        function_body.insert("name".to_owned(), Value::String(tool.name.clone()));
        if let Some(description) = &tool.description {
            function_body.insert("description".to_owned(), Value::String(description.clone()));
        }
        function_body.insert("parameters".to_owned(), parameters);
        rendered.push(json!({
            "type": "function",
            "function": Value::Object(function_body),
        }));
    }
    Ok(rendered)
}

/// Converts assistant history tool calls into the map structure iterated by
/// `chat_template.jinja` (`tool_call.function.name` / `tool_call.function.arguments`).
pub(crate) fn build_template_assistant_tool_calls(
    tool_calls: &[ChatAssistantToolCall],
) -> Result<Vec<Value>, ChatGenerationFailureReason> {
    let mut rendered = Vec::with_capacity(tool_calls.len());
    for call in tool_calls {
        let arguments = parse_json_object(&call.function.arguments_json, "tool call arguments")?;
        rendered.push(json!({
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.function.name,
                "arguments": arguments,
            }
        }));
    }
    Ok(rendered)
}

/// Parses the interior of one `<tool_call>...</tool_call>` or bare
/// `<function=...>...</function>` block into a [`ChatGenerationOutput::ToolCall`].
/// Returns `None` on malformed text so the caller can fail open as plain text.
pub(crate) fn parse_tool_call_body(
    raw_body: &str,
    tool_call_index: u16,
    schemas: &DeclaredToolSchemas,
) -> Option<ChatGenerationOutput> {
    let trimmed = raw_body.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('{') {
        return parse_json_tool_call(trimmed, tool_call_index);
    }
    parse_xml_function_call(trimmed, tool_call_index, schemas)
}

fn select_tools_for_choice<'a>(
    tools: &'a [ChatToolDefinition],
    tool_choice: &ChatToolChoice,
) -> Result<Vec<&'a ChatToolDefinition>, ChatGenerationFailureReason> {
    match tool_choice {
        ChatToolChoice::Auto | ChatToolChoice::Required => Ok(tools.iter().collect()),
        ChatToolChoice::None => Ok(Vec::new()),
        ChatToolChoice::Function { name } => {
            for tool in tools {
                if tool.name == *name {
                    return Ok(vec![tool]);
                }
            }
            Err(ChatGenerationFailureReason::invalid_request(format!(
                "tool_choice references undeclared tool `{name}`"
            )))
        }
    }
}

fn parse_json_object(raw: &str, label: &str) -> Result<Value, ChatGenerationFailureReason> {
    let parsed: Value = serde_json::from_str(raw).map_err(|failure| {
        ChatGenerationFailureReason::invalid_request(format!("invalid {label} JSON: {failure}"))
    })?;
    if !parsed.is_object() {
        return Err(ChatGenerationFailureReason::invalid_request(format!(
            "{label} must be a JSON object"
        )));
    }
    Ok(parsed)
}

fn extract_property_types(schema: &Value) -> BTreeMap<String, String> {
    let mut types = BTreeMap::new();
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return types;
    };
    for (param_name, param_schema) in properties {
        if let Some(type_name) = primary_schema_type(param_schema) {
            types.insert(param_name.clone(), type_name.to_owned());
        }
    }
    types
}

fn primary_schema_type(param_schema: &Value) -> Option<&str> {
    if let Some(type_str) = param_schema.get("type").and_then(Value::as_str) {
        return Some(type_str);
    }
    let type_array = param_schema.get("type").and_then(Value::as_array)?;
    for entry in type_array {
        if let Some(name) = entry.as_str()
            && name != "null"
        {
            return Some(name);
        }
    }
    None
}

fn parse_xml_function_call(
    trimmed: &str,
    tool_call_index: u16,
    schemas: &DeclaredToolSchemas,
) -> Option<ChatGenerationOutput> {
    let after_open = trimmed.strip_prefix(FUNCTION_OPEN_PREFIX)?;
    let name_end = after_open.find('>')?;
    let function_name = after_open[..name_end].trim();
    if function_name.is_empty() {
        return None;
    }
    let remainder = &after_open[name_end + 1..];
    let params_body = match remainder.rfind(FUNCTION_CLOSE_TAG) {
        Some(close_pos) => &remainder[..close_pos],
        None => remainder,
    };
    let arguments_map = parse_xml_parameters(params_body, function_name, schemas)?;
    let arguments_json = serde_json::to_string(&Value::Object(arguments_map)).ok()?;
    Some(ChatGenerationOutput::ToolCall {
        tool_call_index,
        function_name: function_name.to_owned(),
        arguments_json,
    })
}

fn parse_xml_parameters(
    mut cursor: &str,
    function_name: &str,
    schemas: &DeclaredToolSchemas,
) -> Option<Map<String, Value>> {
    let mut arguments = Map::new();
    while let Some(open_offset) = cursor.find(PARAMETER_OPEN_PREFIX) {
        let after_open = &cursor[open_offset + PARAMETER_OPEN_PREFIX.len()..];
        let name_end = after_open.find('>')?;
        let param_name = after_open[..name_end].trim();
        if param_name.is_empty() {
            return None;
        }
        let value_region = &after_open[name_end + 1..];
        let close_offset = value_region.find(PARAMETER_CLOSE_TAG)?;
        let raw_value = strip_template_boundary_newlines(&value_region[..close_offset]);
        let coerced =
            coerce_parameter_value(raw_value, schemas.parameter_type(function_name, param_name));
        arguments.insert(param_name.to_owned(), coerced);
        cursor = &value_region[close_offset + PARAMETER_CLOSE_TAG.len()..];
    }
    Some(arguments)
}

fn strip_template_boundary_newlines(raw: &str) -> &str {
    let without_leading = raw.strip_prefix('\n').unwrap_or(raw);
    without_leading
        .strip_suffix('\n')
        .unwrap_or(without_leading)
}

fn coerce_parameter_value(raw: &str, schema_type: Option<&str>) -> Value {
    match schema_type {
        Some("string") => Value::String(raw.to_owned()),
        Some("integer" | "number" | "boolean" | "array" | "object") => {
            serde_json::from_str::<Value>(raw.trim())
                .unwrap_or_else(|_| Value::String(raw.to_owned()))
        }
        _ => parse_untyped_parameter(raw),
    }
}

fn parse_untyped_parameter(raw: &str) -> Value {
    let trimmed = raw.trim();
    let looks_structured = matches!(trimmed, "true" | "false" | "null")
        || trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.parse::<i64>().is_ok()
        || trimmed.parse::<f64>().is_ok();
    if looks_structured && let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
        return parsed;
    }
    Value::String(raw.to_owned())
}

fn parse_json_tool_call(trimmed: &str, tool_call_index: u16) -> Option<ChatGenerationOutput> {
    let parsed: Value = serde_json::from_str(trimmed).ok()?;
    let function_name = parsed.get("name").and_then(Value::as_str)?.trim();
    if function_name.is_empty() {
        return None;
    }
    let arguments_value = match parsed.get("arguments") {
        Some(Value::Object(map)) => Value::Object(map.clone()),
        Some(Value::String(raw_json)) => {
            let inner: Value = serde_json::from_str(raw_json).ok()?;
            if inner.is_object() {
                inner
            } else {
                return None;
            }
        }
        None => Value::Object(Map::new()),
        Some(_) => return None,
    };
    let arguments_json = serde_json::to_string(&arguments_value).ok()?;
    Some(ChatGenerationOutput::ToolCall {
        tool_call_index,
        function_name: function_name.to_owned(),
        arguments_json,
    })
}

#[cfg(test)]
#[path = "tool_calls_tests.rs"]
mod tests;
