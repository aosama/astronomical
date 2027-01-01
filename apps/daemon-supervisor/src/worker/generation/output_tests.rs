//! Unit contracts for folding decode-phase MLX snapshot peaks into the
//! request's durable peak record.

use std::sync::{Arc, RwLock};

use ipc_protocol::{ChatGenerationOutput, RequestId, WorkerEvent, WorkerMlxMemorySnapshot};
use tokio::sync::mpsc;

use crate::WorkerHealthSnapshot;
use crate::worker::generation::output::{
    handle_worker_drafting_report, handle_worker_generation_progress, handle_worker_output,
};
use crate::worker::loop_types::ActiveGeneration;
use crate::worker::loop_types_tests::{test_active_generation, test_decode_memory_snapshot};

fn decode_snapshot(peak_memory_bytes: u64) -> WorkerMlxMemorySnapshot {
    test_decode_memory_snapshot(peak_memory_bytes)
}

fn active_generation_with_token_budget(
    stream_event_sender: mpsc::Sender<crate::ChatGenerationStreamEvent>,
    maximum_output_tokens: u16,
) -> ActiveGeneration {
    test_active_generation(
        RequestId::new(1),
        stream_event_sender,
        maximum_output_tokens,
    )
}

fn health_snapshot() -> Arc<RwLock<WorkerHealthSnapshot>> {
    Arc::new(RwLock::new(WorkerHealthSnapshot::unavailable(
        crate::WorkerHealthStatus::Loading,
    )))
}

#[test]
fn should_fold_the_decode_output_snapshot_peak_into_the_request_maximum() {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_generation = active_generation_with_token_budget(stream_event_sender, 200);
    let output_event = WorkerEvent::Output {
        request_id: RequestId::new(1),
        sequence_number: 0,
        generated_token_count: 1,
        outputs: vec![ChatGenerationOutput::Text {
            text: "hello".to_owned(),
        }],
        mlx_memory_snapshot: Some(decode_snapshot(37_398_417_028)),
        expert_residency: None,
    };

    handle_worker_output(output_event, &health_snapshot(), &mut active_generation)
        .expect("the correlated output event should be accepted");

    assert_eq!(
        active_generation.maximum_mlx_peak_memory_bytes,
        Some(37_398_417_028)
    );
    assert_eq!(
        active_generation.last_mlx_active_memory_bytes,
        Some(37_398_417_028 / 2)
    );
}

#[test]
fn should_retain_the_highest_decode_peak_across_lower_later_snapshots() {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_generation = active_generation_with_token_budget(stream_event_sender, 200);
    active_generation.maximum_mlx_peak_memory_bytes = Some(37_398_417_028);
    let output_event = WorkerEvent::Output {
        request_id: RequestId::new(1),
        sequence_number: 0,
        generated_token_count: 1,
        outputs: vec![ChatGenerationOutput::Text {
            text: "hello".to_owned(),
        }],
        // The MLX peak counter resets at MLX buffer-cache cleanups, so a later
        // decode sample can observe a lower window peak than an earlier one.
        mlx_memory_snapshot: Some(decode_snapshot(35_293_875_951)),
        expert_residency: None,
    };

    handle_worker_output(output_event, &health_snapshot(), &mut active_generation)
        .expect("the correlated output event should be accepted");

    assert_eq!(
        active_generation.maximum_mlx_peak_memory_bytes,
        Some(37_398_417_028)
    );
}

#[test]
fn should_fold_the_generation_progress_snapshot_peak_into_the_request_maximum() {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut active_generation = active_generation_with_token_budget(stream_event_sender, 200);
    active_generation.maximum_mlx_peak_memory_bytes = Some(30_000_000_000);
    let progress_event = WorkerEvent::GenerationProgress {
        request_id: RequestId::new(1),
        generated_token_count: 5,
        maximum_output_tokens: Some(200),
        elapsed_millis: 250,
        mlx_memory_snapshot: Some(decode_snapshot(36_954_430_548)),
        expert_residency: None,
    };

    handle_worker_generation_progress(progress_event, &health_snapshot(), &mut active_generation)
        .expect("the correlated progress event should be accepted");

    assert_eq!(
        active_generation.maximum_mlx_peak_memory_bytes,
        Some(36_954_430_548)
    );
}

#[test]
fn should_accept_unbounded_generation_progress_and_reject_mismatched_cap() {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(16);
    let mut unbounded_generation = active_generation_with_token_budget(stream_event_sender, 200);
    unbounded_generation.max_output_tokens = None;

    let matching_progress = WorkerEvent::GenerationProgress {
        request_id: RequestId::new(1),
        generated_token_count: 12,
        maximum_output_tokens: None,
        elapsed_millis: 250,
        mlx_memory_snapshot: None,
        expert_residency: None,
    };
    handle_worker_generation_progress(
        matching_progress,
        &health_snapshot(),
        &mut unbounded_generation,
    )
    .expect("unbounded generation progress with None cap should be accepted");

    let mismatched_progress = WorkerEvent::GenerationProgress {
        request_id: RequestId::new(1),
        generated_token_count: 13,
        maximum_output_tokens: Some(200),
        elapsed_millis: 260,
        mlx_memory_snapshot: None,
        expert_residency: None,
    };
    assert!(
        handle_worker_generation_progress(
            mismatched_progress,
            &health_snapshot(),
            &mut unbounded_generation,
        )
        .is_err(),
        "a capped progress event must not match an unbounded generation"
    );
}

fn drafting_report(request_id: u64) -> WorkerEvent {
    WorkerEvent::DraftingReport {
        request_id: RequestId::new(request_id),
        drafting: ipc_protocol::RequestDraftingStatistics {
            round_count: 26,
            drafted_token_count: 78,
            accepted_token_count: 74,
            skip_reason: None,
        },
    }
}

#[test]
fn should_keep_the_drafting_report_of_the_active_reply() {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(4);
    let mut active_request = active_generation_with_token_budget(stream_event_sender, 100);
    handle_worker_drafting_report(drafting_report(1), &mut active_request)
        .expect("a report for the active reply is accepted");
    assert_eq!(
        active_request
            .drafting_statistics
            .map(|reply_drafting| reply_drafting.accepted_token_count),
        Some(74)
    );
}

#[test]
fn should_refuse_a_drafting_report_for_another_reply() {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(4);
    let mut active_request = active_generation_with_token_budget(stream_event_sender, 100);
    assert!(handle_worker_drafting_report(drafting_report(2), &mut active_request).is_err());
    assert_eq!(active_request.drafting_statistics, None);
}
