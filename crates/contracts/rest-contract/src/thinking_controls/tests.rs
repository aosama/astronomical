use crate::{
    OpenAiResponsesRequest, OpenAiResponsesRequestParts, OpenAiResponsesValidationError,
    ThinkingControlsError, ThinkingEffort,
};

#[test]
fn should_resolve_the_reasoning_object_max_tokens_into_the_thinking_budget() {
    let request_parts = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "Summarize this conversation.",
            "reasoning": {"max_tokens": 5000}
        }"#,
    );
    assert_eq!(request_parts.thinking_budget, Some(5000));
}

#[test]
fn should_resolve_the_reasoning_object_effort_levels() {
    for (effort_name, expected_budget) in [
        ("minimal", 1024),
        ("low", 2048),
        ("medium", 8192),
        ("high", 16384),
        ("xhigh", 16384),
        ("max", 16384),
    ] {
        let request_parts = parse_responses_request_parts(&format!(
            r#"{{
                "model": "astronomical/fake-mixture-of-experts",
                "input": "Summarize this conversation.",
                "reasoning": {{"effort": "{effort_name}"}}
            }}"#
        ));
        assert_eq!(
            request_parts.thinking_budget,
            Some(expected_budget),
            "reasoning.effort {effort_name} must enforce its token budget"
        );
    }
}

#[test]
fn should_disable_thinking_from_every_disable_spelling() {
    for disable_spelling in [
        r#""reasoning": {"effort": "none"}"#,
        r#""reasoning": {"effort": "off"}"#,
        r#""reasoning": {"enabled": false}"#,
        r#""enable_thinking": false"#,
        r#""chat_template_kwargs": {"enable_thinking": false}"#,
        r#""chat_template_kwargs": {"reasoning_effort": "off"}"#,
        r#""chat_template_kwargs": {"reasoning_effort": "none"}"#,
        r#""reasoning_effort": "off""#,
        r#""reasoning_effort": "none""#,
        r#""thinking_budget": 0"#,
        r#""reasoning": {"max_tokens": 0}"#,
    ] {
        let request_parts = parse_responses_request_parts(&format!(
            r#"{{
                "model": "astronomical/fake-mixture-of-experts",
                "input": "Summarize this conversation.",
                {disable_spelling}
            }}"#
        ));
        assert_eq!(
            request_parts.thinking_budget,
            Some(0),
            "disable spelling {disable_spelling} must close the thinking channel"
        );
        assert_eq!(
            request_parts.reasoning_effort,
            Some(ThinkingEffort::Off),
            "disable spelling {disable_spelling} must resolve reasoning_effort to Off"
        );
    }
}

#[test]
fn should_resolve_chat_template_kwargs_reasoning_effort_levels() {
    for (effort_name, expected_budget, expected_effort) in [
        ("minimal", 1024, ThinkingEffort::Low),
        ("low", 2048, ThinkingEffort::Low),
        ("medium", 8192, ThinkingEffort::High),
        ("high", 16384, ThinkingEffort::High),
        ("xhigh", 16384, ThinkingEffort::Xhigh),
        ("max", 16384, ThinkingEffort::Xhigh),
    ] {
        let request_parts = parse_responses_request_parts(&format!(
            r#"{{
                "model": "astronomical/fake-mixture-of-experts",
                "input": "Summarize this conversation.",
                "chat_template_kwargs": {{"reasoning_effort": "{effort_name}"}}
            }}"#
        ));
        assert_eq!(request_parts.thinking_budget, Some(expected_budget));
        assert_eq!(request_parts.reasoning_effort, Some(expected_effort));
    }
}

#[test]
fn should_accept_agreeing_and_explicitly_budgeted_chat_template_kwargs_efforts() {
    let agreed_request_parts = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "xhigh",
            "chat_template_kwargs": {"reasoning_effort": "max"}
        }"#,
    );
    assert_eq!(agreed_request_parts.thinking_budget, Some(16384));
    assert_eq!(
        agreed_request_parts.reasoning_effort,
        Some(ThinkingEffort::Xhigh)
    );

    let budgeted_request_parts = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "thinking_budget": 500,
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }"#,
    );
    assert_eq!(budgeted_request_parts.thinking_budget, Some(500));
    assert_eq!(
        budgeted_request_parts.reasoning_effort,
        Some(ThinkingEffort::High)
    );
}

#[test]
fn should_let_explicit_disables_beat_effort_level_names() {
    for disable_plus_level in [
        r#""reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "off"}"#,
        r#""reasoning_effort": "off", "chat_template_kwargs": {"reasoning_effort": "high"}"#,
        r#""enable_thinking": false, "reasoning_effort": "high""#,
        r#""reasoning": {"enabled": false, "effort": "high"}"#,
        r#""chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}"#,
        r#""thinking_budget": 0, "reasoning_effort": "high""#,
        r#""reasoning": {"max_tokens": 0}, "chat_template_kwargs": {"reasoning_effort": "low"}"#,
    ] {
        let request_parts = parse_responses_request_parts(&format!(
            r#"{{
                "model": "astronomical/fake-mixture-of-experts",
                "input": "hello",
                {disable_plus_level}
            }}"#
        ));
        assert_eq!(
            request_parts.thinking_budget,
            Some(0),
            "explicit disable must beat level name: {disable_plus_level}"
        );
        assert_eq!(
            request_parts.reasoning_effort,
            Some(ThinkingEffort::Off),
            "explicit disable must normalize effort to Off: {disable_plus_level}"
        );
    }
}

#[test]
fn should_reject_conflicting_effort_levels_across_all_spellings() {
    for conflicting_request in [
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }"#,
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "xhigh"}
        }"#,
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning": {"effort": "low"},
            "chat_template_kwargs": {"reasoning_effort": "xhigh"}
        }"#,
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "minimal",
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }"#,
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "medium",
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }"#,
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "high",
            "reasoning": {"effort": "low"},
            "chat_template_kwargs": {"reasoning_effort": "off"}
        }"#,
    ] {
        let validation_error = validate_responses_request(conflicting_request);
        assert!(
            matches!(
                validation_error,
                OpenAiResponsesValidationError::ThinkingControls(
                    ThinkingControlsError::ConflictingReasoningEfforts { .. }
                )
            ),
            "conflicting request must fail loudly: {conflicting_request}"
        );
    }
}

#[test]
fn should_reject_unknown_or_budget_conflicting_chat_template_kwargs_reasoning_effort() {
    let unknown_effort_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "chat_template_kwargs": {"reasoning_effort": "turbo"}
        }"#,
    );
    assert_eq!(
        unknown_effort_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::UnknownReasoningEffort {
                reasoning_effort: "turbo".to_owned(),
            }
        )
    );

    let budget_conflict_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "thinking_budget": 5000,
            "chat_template_kwargs": {"reasoning_effort": "off"}
        }"#,
    );
    assert_eq!(
        budget_conflict_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::ThinkingDisabledWhileBudgetRequested {
                thinking_budget: 5000,
            }
        )
    );
}

#[test]
fn should_mark_effort_only_budgets_as_fallback_and_explicit_budgets_or_disables_as_explicit() {
    let effort_only = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "xhigh"
        }"#,
    );
    assert_eq!(effort_only.thinking_budget, Some(16384));
    assert!(effort_only.is_thinking_budget_effort_fallback);

    let explicit_budget = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "thinking_budget": 4096,
            "reasoning_effort": "xhigh"
        }"#,
    );
    assert_eq!(explicit_budget.thinking_budget, Some(4096));
    assert!(!explicit_budget.is_thinking_budget_effort_fallback);

    let disabled = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "off"
        }"#,
    );
    assert_eq!(disabled.thinking_budget, Some(0));
    assert!(!disabled.is_thinking_budget_effort_fallback);
}

#[test]
fn should_resolve_and_validate_preserve_thinking_across_top_level_and_template_kwargs() {
    let default_parts = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello"
        }"#,
    );
    assert!(default_parts.preserve_thinking);

    let top_level_false = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "preserve_thinking": false
        }"#,
    );
    assert!(!top_level_false.preserve_thinking);

    let kwargs_false = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "chat_template_kwargs": {"preserve_thinking": false}
        }"#,
    );
    assert!(!kwargs_false.preserve_thinking);

    let agreed_false = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "preserve_thinking": false,
            "chat_template_kwargs": {"preserve_thinking": false}
        }"#,
    );
    assert!(!agreed_false.preserve_thinking);

    let conflict_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "preserve_thinking": true,
            "chat_template_kwargs": {"preserve_thinking": false}
        }"#,
    );
    assert_eq!(
        conflict_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::ConflictingPreserveThinkingFlags {
                preserve_thinking: Some(true),
                chat_template_preserve_thinking: Some(false),
            }
        )
    );
}

#[test]
fn should_flag_reasoning_exclusion_without_changing_the_budget() {
    let request_parts = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "Summarize this conversation.",
            "reasoning": {"max_tokens": 5000, "exclude": true}
        }"#,
    );
    assert_eq!(request_parts.thinking_budget, Some(5000));
    assert!(request_parts.reasoning_excluded);

    let request_parts = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "Summarize this conversation."
        }"#,
    );
    assert!(!request_parts.reasoning_excluded);
}

#[test]
fn should_prefer_the_top_level_numeric_budget_over_reasoning_max_tokens_conflict_free() {
    let request_parts = parse_responses_request_parts(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "Summarize this conversation.",
            "thinking_budget": 5000,
            "reasoning": {"max_tokens": 5000, "exclude": true}
        }"#,
    );
    assert_eq!(request_parts.thinking_budget, Some(5000));
    assert!(request_parts.reasoning_excluded);
}

#[test]
fn should_reject_disagreeing_numeric_and_level_spellings() {
    // numeric vs reasoning.max_tokens
    let validation_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "thinking_budget": 96,
            "reasoning": {"max_tokens": 5000}
        }"#,
    );
    assert!(matches!(
        validation_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::ConflictingNumericThinkingBudgets { .. }
        )
    ));

    // reasoning_effort vs reasoning.effort
    let validation_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "high",
            "reasoning": {"effort": "low"}
        }"#,
    );
    assert!(matches!(
        validation_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::ConflictingReasoningEfforts { .. }
        )
    ));

    // enable flags
    let validation_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "enable_thinking": true,
            "reasoning": {"enabled": false}
        }"#,
    );
    assert!(matches!(
        validation_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::ConflictingThinkingEnableFlags { .. }
        )
    ));

    // disable with positive budget
    let validation_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "enable_thinking": false,
            "thinking_budget": 5000
        }"#,
    );
    assert!(matches!(
        validation_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::ThinkingDisabledWhileBudgetRequested { .. }
        )
    ));
}

#[test]
fn should_absorb_unknown_subfields_of_the_reasoning_object() {
    for unknown_subfield in [
        "{\"effort\": \"low\", \"bogus\": 1}",
        "{\"bogus\": true}",
        // Copilot Desktop sends the OpenAI `summary` spelling; unknown fields
        // inside provider-shaped thinking objects must never reject the thread.
        "{\"effort\": \"medium\", \"summary\": \"auto\"}",
    ] {
        let decode_result = serde_json::from_str::<OpenAiResponsesRequest>(&format!(
            r#"{{
                "model": "astronomical/fake-mixture-of-experts",
                "input": "hello",
                "reasoning": {unknown_subfield}
            }}"#
        ));
        assert!(
            decode_result.is_ok(),
            "an unknown reasoning subfield must be absorbed: {unknown_subfield}"
        );
    }

    let decode_result = serde_json::from_str::<OpenAiResponsesRequest>(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "chat_template_kwargs": {"enable_thinking": true, "bogus": 1}
        }"#,
    );
    assert!(
        decode_result.is_ok(),
        "unknown chat_template_kwargs entries must be absorbed"
    );
}

#[test]
fn should_reject_an_unknown_reasoning_effort_label() {
    let validation_error = validate_responses_request(
        r#"{
            "model": "astronomical/fake-mixture-of-experts",
            "input": "hello",
            "reasoning_effort": "turbo"
        }"#,
    );
    assert_eq!(
        validation_error,
        OpenAiResponsesValidationError::ThinkingControls(
            ThinkingControlsError::UnknownReasoningEffort {
                reasoning_effort: "turbo".to_owned(),
            }
        )
    );
}

fn parse_responses_request_parts(request_json: &str) -> OpenAiResponsesRequestParts {
    let responses_request = serde_json::from_str::<OpenAiResponsesRequest>(request_json)
        .unwrap_or_else(|decode_error| panic!("request should decode: {decode_error}"));
    responses_request
        .into_parts()
        .unwrap_or_else(|validation_error| panic!("request should validate: {validation_error}"))
}

fn validate_responses_request(request_json: &str) -> OpenAiResponsesValidationError {
    let responses_request = serde_json::from_str::<OpenAiResponsesRequest>(request_json)
        .unwrap_or_else(|decode_error| panic!("request should decode: {decode_error}"));
    responses_request
        .into_parts()
        .expect_err("conflicting or invalid spellings must fail loudly")
}
