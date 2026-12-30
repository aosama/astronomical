//! Unit contracts for completion-event validation, the stable completion
//! reason labels, and the derived completion timings.

use std::collections::HashSet;
use std::time::Duration;

use ipc_protocol::{ChatGenerationCompletionReason, RequestId};
use tokio::sync::mpsc;

use crate::worker::generation::completion_event::{
    CompletionMeasurements, completion_reason_label, measure_completion_timings,
    should_record_completion_performance, validate_chat_completion_event,
};
use crate::worker::loop_types::{ActiveGeneration, ChatWork};

fn completion_measurements(
    request_number: u64,
    generated_token_count: u16,
    reason: ChatGenerationCompletionReason,
) -> CompletionMeasurements {
    CompletionMeasurements {
        request_id: RequestId::new(request_number),
        prompt_token_count: 100,
        generated_token_count,
        reasoning_token_count: 0,
        astro_ssd_prompt_cache_restored_token_count: 0,
        reason,
    }
}

fn active_chat_request(
    request_id: RequestId,
    generated_token_count: u16,
    latest_generation_progress_token_count: u16,
    max_output_tokens: u16,
    next_tool_call_index: u16,
) -> ActiveGeneration {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_generation = crate::worker::loop_types_tests::test_active_generation(
        request_id,
        stream_event_sender,
        max_output_tokens,
    );
    active_generation.generated_token_count = generated_token_count;
    active_generation.latest_generation_progress_token_count =
        latest_generation_progress_token_count;
    active_generation.next_tool_call_index = next_tool_call_index;
    active_generation
}

fn timed_out_chat_request(
    prompt_token_count: u32,
    astro_ssd_prompt_cache_restored_token_count: u32,
    generated_token_count: u16,
    prefill_elapsed_millis: u64,
    request_started_ago: Duration,
    generation_started_ago: Option<Duration>,
) -> (CompletionMeasurements, ActiveGeneration) {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let measurements = CompletionMeasurements {
        request_id: RequestId::new(1),
        prompt_token_count,
        generated_token_count,
        reasoning_token_count: 0,
        astro_ssd_prompt_cache_restored_token_count,
        reason: ChatGenerationCompletionReason::EndOfSequence,
    };
    let mut completed_request = crate::worker::loop_types_tests::test_active_generation(
        RequestId::new(1),
        stream_event_sender,
        200,
    );
    completed_request.generated_token_count = generated_token_count;
    completed_request.generation_started_at =
        generation_started_ago.map(|generation_ago| tokio::time::Instant::now() - generation_ago);
    completed_request.latest_generation_progress_token_count = generated_token_count;
    completed_request.request_started_at = tokio::time::Instant::now() - request_started_ago;
    completed_request.prefill_work = crate::worker::loop_types::RequestPrefillWork {
        elapsed_millis: prefill_elapsed_millis,
        computed_token_count: 0,
    };
    (measurements, completed_request)
}

#[test]
fn should_gate_performance_recording_and_assign_distinct_stable_completion_reason_labels() {
    assert!(should_record_completion_performance(ChatWork::Generate));
    assert!(!should_record_completion_performance(
        ChatWork::CountPromptTokens
    ));

    let reason_to_label = [
        (
            ChatGenerationCompletionReason::EndOfSequence,
            "end_of_sequence",
        ),
        (
            ChatGenerationCompletionReason::MaximumOutputTokens,
            "maximum_output_tokens",
        ),
        (ChatGenerationCompletionReason::ToolCalls, "tool_calls"),
        (ChatGenerationCompletionReason::Cancelled, "cancelled"),
    ];

    let mut distinct_labels = HashSet::new();
    for (reason, expected_label) in reason_to_label {
        let actual_label = completion_reason_label(reason);
        assert_eq!(actual_label, expected_label);
        assert!(!actual_label.is_empty());
        assert!(distinct_labels.insert(actual_label));
    }
}

#[test]
fn should_accept_valid_chat_completions_including_progress_and_budget_boundaries() {
    let valid_cases = [
        (
            completion_measurements(1, 5, ChatGenerationCompletionReason::EndOfSequence),
            active_chat_request(RequestId::new(1), 4, 5, 200, 0),
        ),
        (
            completion_measurements(1, 7, ChatGenerationCompletionReason::EndOfSequence),
            active_chat_request(RequestId::new(1), 7, 7, 200, 0),
        ),
        (
            completion_measurements(1, 200, ChatGenerationCompletionReason::EndOfSequence),
            active_chat_request(RequestId::new(1), 199, 200, 200, 0),
        ),
        (
            completion_measurements(1, 200, ChatGenerationCompletionReason::MaximumOutputTokens),
            active_chat_request(RequestId::new(1), 199, 200, 200, 0),
        ),
        (
            completion_measurements(1, 5, ChatGenerationCompletionReason::ToolCalls),
            active_chat_request(RequestId::new(1), 4, 5, 200, 1),
        ),
    ];

    for (completion, active_request) in valid_cases {
        validate_chat_completion_event(&completion, &active_request)
            .expect("valid completion event should pass validation");
    }
}

#[test]
fn should_reject_chat_completions_with_mismatched_correlation_counts_or_reasons() {
    let baseline_request = active_chat_request(RequestId::new(1), 4, 5, 200, 0);
    let tool_enabled_request = active_chat_request(RequestId::new(1), 4, 5, 200, 1);
    let invalid_cases = [
        (
            completion_measurements(2, 5, ChatGenerationCompletionReason::EndOfSequence),
            &baseline_request,
        ),
        (
            completion_measurements(1, 4, ChatGenerationCompletionReason::EndOfSequence),
            &baseline_request,
        ),
        (
            completion_measurements(1, 201, ChatGenerationCompletionReason::EndOfSequence),
            &baseline_request,
        ),
        (
            completion_measurements(1, 5, ChatGenerationCompletionReason::Cancelled),
            &tool_enabled_request,
        ),
        (
            completion_measurements(1, 5, ChatGenerationCompletionReason::ToolCalls),
            &baseline_request,
        ),
        (
            completion_measurements(1, 199, ChatGenerationCompletionReason::MaximumOutputTokens),
            &baseline_request,
        ),
    ];

    for (completion, active_request) in invalid_cases {
        let validation_error = validate_chat_completion_event(&completion, active_request)
            .expect_err("invalid completion event must be rejected");
        assert!(matches!(
            validation_error,
            crate::WorkerControlError::WorkerProtocolViolation {
                description: "completion correlation or count mismatch",
            }
        ));
    }
}

#[test]
fn should_validate_unbounded_chat_completions_for_eos_and_remaining_context_limit() {
    let mut unbounded_request = active_chat_request(RequestId::new(1), 4, 5, 200, 0);
    unbounded_request.max_output_tokens = None;

    validate_chat_completion_event(
        &completion_measurements(1, 500, ChatGenerationCompletionReason::EndOfSequence),
        &unbounded_request,
    )
    .expect("an unbounded generation may exceed any former default cap before EOS");

    validate_chat_completion_event(
        &completion_measurements(1, 500, ChatGenerationCompletionReason::MaximumOutputTokens),
        &unbounded_request,
    )
    .expect("an unbounded generation hitting remaining context or protocol max is valid");

    let mut zero_token_unbounded = active_chat_request(RequestId::new(1), 0, 0, 200, 0);
    zero_token_unbounded.max_output_tokens = None;
    assert!(
        validate_chat_completion_event(
            &completion_measurements(1, 0, ChatGenerationCompletionReason::MaximumOutputTokens),
            &zero_token_unbounded,
        )
        .is_err(),
        "reaching maximum output tokens with zero generated tokens must still be rejected"
    );
}

#[test]
fn should_measure_completion_timings_across_started_zero_token_and_unstarted_generations() {
    let (started_measurements, started_request) = timed_out_chat_request(
        100,
        0,
        50,
        250,
        Duration::from_secs(2),
        Some(Duration::from_secs(1)),
    );
    let started_timings = measure_completion_timings(&started_measurements, &started_request);
    assert!(started_timings.total_elapsed_millis >= 1_000);
    assert!(started_timings.generation_elapsed_millis >= 500);
    // Prefill elapsed pins throughput to the 100 tokens not restored from astro_ssd_prompt_cache over 250 ms.
    assert_eq!(started_timings.prefill_elapsed_millis, 250);
    assert_eq!(started_timings.prefill_tok_per_second, Some(400.0));
    assert!(started_timings.generation_tok_per_second.is_some());

    let (zero_token_measurements, zero_token_request) = timed_out_chat_request(
        100,
        0,
        0,
        250,
        Duration::from_secs(2),
        Some(Duration::from_secs(1)),
    );
    let zero_token_timings =
        measure_completion_timings(&zero_token_measurements, &zero_token_request);
    assert_eq!(zero_token_timings.generation_tok_per_second, None);

    // A prompt fully restored from astro_ssd_prompt_cache (100 == 100) exercises the zero-prefill boundary too.
    let (unstarted_measurements, unstarted_request) =
        timed_out_chat_request(100, 100, 50, 0, Duration::from_millis(5), None);
    let unstarted_timings = measure_completion_timings(&unstarted_measurements, &unstarted_request);
    assert_eq!(unstarted_timings.generation_elapsed_millis, 0);
    assert_eq!(unstarted_timings.generation_tok_per_second, None);
    assert_eq!(unstarted_timings.prefill_elapsed_millis, 0);
    assert_eq!(unstarted_timings.prefill_tok_per_second, None);
    assert!(unstarted_timings.total_elapsed_millis < 1_000);
}
