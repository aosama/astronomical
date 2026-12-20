//! Lenient parsing of client-supplied `cache_control` hints.
//!
//! Anthropic Messages and OpenAI-compatible agent harnesses attach
//! `cache_control` objects (typically `{"type": "ephemeral", ...}`) at the
//! request root, on system blocks, on tool definitions, on messages, or on
//! content parts. Accepting `Option<Value>` avoids rejecting valid or future
//! variants (such as `ttl`) with HTTP 400 (#3309), while recognizing
//! `"ephemeral"` hints as prefix-pinning breakpoints.

use serde_json::Value;

/// Returns `true` when `cache_control` is an object whose `"type"` field is
/// `"ephemeral"`. Unknown fields (such as `"ttl"`) are accepted and ignored;
/// `None`, `null`, and non-ephemeral objects return `false`.
#[must_use]
pub(crate) fn has_ephemeral_cache_control(cache_control: &Option<Value>) -> bool {
    cache_control
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|fields| fields.get("type"))
        .and_then(Value::as_str)
        == Some("ephemeral")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::has_ephemeral_cache_control;

    #[test]
    fn should_recognize_ephemeral_cache_control_with_optional_ttl() {
        assert!(has_ephemeral_cache_control(&Some(
            json!({ "type": "ephemeral" })
        )));
        assert!(has_ephemeral_cache_control(&Some(
            json!({ "type": "ephemeral", "ttl": "1h" })
        )));
    }

    #[test]
    fn should_ignore_absent_null_or_non_ephemeral_cache_control() {
        assert!(!has_ephemeral_cache_control(&None));
        assert!(!has_ephemeral_cache_control(&Some(json!(null))));
        assert!(!has_ephemeral_cache_control(&Some(json!({}))));
        assert!(!has_ephemeral_cache_control(&Some(
            json!({ "type": "persistent" })
        )));
        assert!(!has_ephemeral_cache_control(&Some(json!("ephemeral"))));
    }

    #[test]
    fn should_accept_cache_control_hints_on_root_system_tools_messages_and_nested_blocks() {
        let request_document = json!({
            "model": "qwen3.5",
            "max_tokens": 64,
            "cache_control": {"type": "ephemeral", "ttl": "5m"},
            "system": [
                {"type": "text", "text": "Shared system.", "cache_control": {"type": "ephemeral"}}
            ],
            "tools": [
                {"name": "read_play", "cache_control": {"type": "ephemeral", "ttl": "1h"}}
            ],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "First"}], "cache_control": {"type": "ephemeral"}},
                {"role": "assistant", "content": [{"type": "text", "text": "Ok"}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "text", "text": "result", "cache_control": {"type": "ephemeral"}}
                    ]}
                ]}
            ]
        });
        let request: crate::AnthropicMessagesRequest =
            serde_json::from_value(request_document).expect("request should deserialize");
        let request_parts = request.into_parts().expect("request should validate");

        assert!(request_parts.pin_system_prefix);
        assert!(request_parts.pin_tools_prefix);
        assert!(request_parts.pin_last_prefix);
        assert_eq!(request_parts.pinned_message_indices, vec![0, 2]);
    }

    #[test]
    fn should_ignore_non_ephemeral_cache_control_hints_without_rejecting() {
        let request_document = json!({
            "model": "qwen3.5",
            "max_tokens": 64,
            "cache_control": {"type": "unknown"},
            "system": [
                {"type": "text", "text": "System.", "cache_control": null}
            ],
            "messages": [{"role": "user", "content": "Hello"}]
        });
        let request: crate::AnthropicMessagesRequest =
            serde_json::from_value(request_document).expect("request should deserialize");
        let request_parts = request.into_parts().expect("request should validate");

        assert!(!request_parts.pin_system_prefix);
        assert!(!request_parts.pin_tools_prefix);
        assert!(!request_parts.pin_last_prefix);
        assert!(request_parts.pinned_message_indices.is_empty());
    }
}
