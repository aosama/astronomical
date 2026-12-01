use super::{json_without_control_tokens, without_control_tokens};

#[test]
fn should_neutralise_keys_and_nested_strings_of_a_client_document() {
    let client_document = serde_json::json!({
        "<|key": ["a<|b", {"inner": "<|end_message|>"}, 3, true, null],
    });
    assert_eq!(
        json_without_control_tokens(client_document),
        serde_json::json!({
            "&lt;|key": ["a&lt;|b", {"inner": "&lt;|end_message|>"}, 3, true, null],
        })
    );
}

#[test]
fn should_keep_a_less_than_sign_that_opens_no_control_token() {
    assert_eq!(without_control_tokens("a < b and <b>"), "a < b and <b>");
}

#[test]
fn should_leave_empty_content_empty() {
    assert_eq!(without_control_tokens(""), "");
}
