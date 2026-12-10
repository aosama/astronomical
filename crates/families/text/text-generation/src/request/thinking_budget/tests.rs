use super::{ThinkingBudgetError, ThinkingBudgetState};

const THINK_END_TOKEN_ID: u32 = 90;
const TOOL_CALL_START_TOKEN_ID: u32 = 91;

#[test]
fn should_commit_the_complete_forced_transition_after_preserving_the_reasoning_allowance() {
    let forced_transition_token_ids = vec![70, 71, THINK_END_TOKEN_ID];
    let mut thinking_budget_state = ThinkingBudgetState::new(
        true,
        Some(3),
        forced_transition_token_ids.clone(),
        vec![THINK_END_TOKEN_ID, TOOL_CALL_START_TOKEN_ID],
    )
    .expect("a bounded thinking transition should be valid");

    for reasoning_token_id in [10, 11, 12] {
        assert!(
            thinking_budget_state
                .observe_committed_token(reasoning_token_id)
                .expect("an ordinary reasoning token should commit")
        );
    }
    assert_eq!(thinking_budget_state.thinking_token_count(), 3);

    for forced_transition_token_id in forced_transition_token_ids {
        assert_eq!(
            thinking_budget_state
                .next_forced_transition_token_id()
                .expect("the next forced token should resolve"),
            Some(forced_transition_token_id)
        );
        let is_reasoning_token = thinking_budget_state
            .observe_committed_token(forced_transition_token_id)
            .expect("the forced token should commit");
        assert_eq!(
            is_reasoning_token,
            forced_transition_token_id != THINK_END_TOKEN_ID
        );
    }

    assert!(!thinking_budget_state.is_inside_thinking());
    assert_eq!(
        thinking_budget_state
            .next_forced_transition_token_id()
            .expect("the completed transition should remain inactive"),
        None
    );
    assert!(
        !thinking_budget_state
            .observe_committed_token(20)
            .expect("visible answer generation should continue")
    );
}

#[test]
fn should_preserve_natural_and_implicit_reasoning_exits_without_forcing() {
    for natural_reasoning_end_token_id in [THINK_END_TOKEN_ID, TOOL_CALL_START_TOKEN_ID] {
        let mut thinking_budget_state = ThinkingBudgetState::new(
            true,
            Some(8),
            vec![70, THINK_END_TOKEN_ID],
            vec![THINK_END_TOKEN_ID, TOOL_CALL_START_TOKEN_ID],
        )
        .expect("the reasoning boundary should be valid");

        assert!(
            thinking_budget_state
                .observe_committed_token(10)
                .expect("reasoning should begin normally")
        );
        assert!(
            !thinking_budget_state
                .observe_committed_token(natural_reasoning_end_token_id)
                .expect("the natural reasoning exit should commit")
        );
        assert!(!thinking_budget_state.is_inside_thinking());
        assert_eq!(
            thinking_budget_state
                .next_forced_transition_token_id()
                .expect("a natural exit should not force a transition"),
            None
        );
    }
}

#[test]
fn should_start_in_visible_answer_mode_for_a_zero_budget() {
    let mut thinking_budget_state =
        ThinkingBudgetState::new(true, Some(0), Vec::new(), vec![THINK_END_TOKEN_ID])
            .expect("a zero budget should not require a forced transition");

    assert!(!thinking_budget_state.is_inside_thinking());
    assert_eq!(thinking_budget_state.thinking_budget(), None);
    assert!(
        !thinking_budget_state
            .observe_committed_token(10)
            .expect("a visible token should remain visible")
    );
}

#[test]
fn should_reject_a_forced_transition_with_an_early_reasoning_boundary() {
    let configuration_error = ThinkingBudgetState::new(
        true,
        Some(3),
        vec![70, THINK_END_TOKEN_ID, 71, THINK_END_TOKEN_ID],
        vec![THINK_END_TOKEN_ID, TOOL_CALL_START_TOKEN_ID],
    )
    .expect_err("a forced transition must not end reasoning before its final token");

    assert_eq!(
        configuration_error,
        ThinkingBudgetError::TransitionEndsReasoningEarly
    );
}

#[test]
fn should_reject_a_positive_thinking_budget_without_any_forced_transition() {
    let configuration_error = ThinkingBudgetState::new(
        true,
        Some(3),
        Vec::new(),
        vec![THINK_END_TOKEN_ID, TOOL_CALL_START_TOKEN_ID],
    )
    .expect_err("a positive thinking budget requires a forced reasoning transition");

    assert_eq!(
        configuration_error,
        ThinkingBudgetError::MissingForcedTransition
    );
}

#[test]
fn should_report_remaining_thinking_tokens_after_next_across_phases() {
    let mut unbounded_state = ThinkingBudgetState::new(
        true,
        None,
        Vec::new(),
        vec![THINK_END_TOKEN_ID, TOOL_CALL_START_TOKEN_ID],
    )
    .expect("unbounded thinking should be valid");
    assert_eq!(unbounded_state.remaining_thinking_tokens_after_next(), None);
    assert!(
        unbounded_state
            .observe_committed_token(10)
            .expect("unbounded reasoning token should commit")
    );
    assert_eq!(unbounded_state.remaining_thinking_tokens_after_next(), None);

    let forced_transition_token_ids = vec![70, THINK_END_TOKEN_ID];
    let mut bounded_state = ThinkingBudgetState::new(
        true,
        Some(4),
        forced_transition_token_ids.clone(),
        vec![THINK_END_TOKEN_ID],
    )
    .expect("bounded thinking should be valid");

    // Budget 4, count 0: anchor consumes 1, so up to 3 drafts may follow.
    assert_eq!(
        bounded_state.remaining_thinking_tokens_after_next(),
        Some(3)
    );
    assert!(bounded_state.observe_committed_token(10).expect("token 1"));
    assert_eq!(
        bounded_state.remaining_thinking_tokens_after_next(),
        Some(2)
    );
    assert!(bounded_state.observe_committed_token(11).expect("token 2"));
    // Budget 4, count 2: anchor is token 3, so at most 1 draft (token 4) may follow.
    assert_eq!(
        bounded_state.remaining_thinking_tokens_after_next(),
        Some(1)
    );
    assert!(bounded_state.observe_committed_token(12).expect("token 3"));
    // Budget 4, count 3: anchor is token 4 (the final thinking token), so 0 drafts may follow.
    assert_eq!(
        bounded_state.remaining_thinking_tokens_after_next(),
        Some(0)
    );
    assert!(bounded_state.observe_committed_token(13).expect("token 4"));

    // Now in ForcingTransition: 0 drafts allowed until </think> completes.
    assert!(bounded_state.is_forcing_transition());
    assert_eq!(
        bounded_state.remaining_thinking_tokens_after_next(),
        Some(0)
    );
    for forced_token_id in forced_transition_token_ids {
        assert_eq!(
            bounded_state
                .next_forced_transition_token_id()
                .expect("forced token should resolve"),
            Some(forced_token_id)
        );
        bounded_state
            .observe_committed_token(forced_token_id)
            .expect("forced token should commit without mismatch");
    }

    // Now in VisibleAnswer: thinking-budget cap no longer applies.
    assert!(!bounded_state.is_inside_thinking());
    assert_eq!(bounded_state.remaining_thinking_tokens_after_next(), None);
}
