use ipc_protocol::{
    ChatModelCapabilities, ReasoningEffort, WorkerModelCapabilities,
    WorkerModelCapabilitiesValidationError,
};

fn qwen4_chat_capabilities() -> ChatModelCapabilities {
    ChatModelCapabilities {
        supports_reasoning: true,
        supports_tool_calls: true,
        has_vision: true,
        max_input_tokens: 1_048_575,
        max_output_tokens: 65_535,
        context_window: 1_048_576,
        reasoning_efforts: vec![
            ReasoningEffort::Off,
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Xhigh,
        ],
        default_reasoning_effort: Some(ReasoningEffort::High),
    }
}

#[test]
fn should_accept_qwen4_native_reasoning_efforts_with_a_matching_default() {
    let valid_capabilities = qwen4_chat_capabilities();
    let serialized_capabilities =
        serde_json::to_string(&valid_capabilities).expect("qwen4 capabilities should serialize");
    let deserialized_capabilities: ChatModelCapabilities =
        serde_json::from_str(&serialized_capabilities)
            .expect("qwen4 capabilities should deserialize");

    assert_eq!(deserialized_capabilities, valid_capabilities);
    assert!(
        WorkerModelCapabilities::from(valid_capabilities)
            .validate()
            .is_ok()
    );
}

#[test]
fn should_reject_duplicate_or_inconsistent_chat_reasoning_efforts() {
    let mut duplicate_effort_capabilities = qwen4_chat_capabilities();
    duplicate_effort_capabilities
        .reasoning_efforts
        .push(ReasoningEffort::High);
    assert_eq!(
        WorkerModelCapabilities::from(duplicate_effort_capabilities).validate(),
        Err(
            WorkerModelCapabilitiesValidationError::DuplicateChatReasoningEffort {
                effort: ReasoningEffort::High,
            }
        )
    );

    let mut disabled_reasoning_capabilities = qwen4_chat_capabilities();
    disabled_reasoning_capabilities.supports_reasoning = false;
    assert_eq!(
        WorkerModelCapabilities::from(disabled_reasoning_capabilities).validate(),
        Err(WorkerModelCapabilitiesValidationError::ChatReasoningEffortsRequireReasoningSupport)
    );

    let mut missing_default_capabilities = qwen4_chat_capabilities();
    missing_default_capabilities.default_reasoning_effort = None;
    assert_eq!(
        WorkerModelCapabilities::from(missing_default_capabilities).validate(),
        Err(WorkerModelCapabilitiesValidationError::InvalidChatReasoningEffortDefault)
    );

    let mut unlisted_default_capabilities = qwen4_chat_capabilities();
    unlisted_default_capabilities.reasoning_efforts =
        vec![ReasoningEffort::Low, ReasoningEffort::High];
    unlisted_default_capabilities.default_reasoning_effort = Some(ReasoningEffort::Xhigh);
    assert_eq!(
        WorkerModelCapabilities::from(unlisted_default_capabilities).validate(),
        Err(WorkerModelCapabilitiesValidationError::InvalidChatReasoningEffortDefault)
    );

    let mut orphan_default_capabilities = qwen4_chat_capabilities();
    orphan_default_capabilities.reasoning_efforts.clear();
    orphan_default_capabilities.default_reasoning_effort = Some(ReasoningEffort::High);
    assert_eq!(
        WorkerModelCapabilities::from(orphan_default_capabilities).validate(),
        Err(WorkerModelCapabilitiesValidationError::InvalidChatReasoningEffortDefault)
    );
}
