//! Live subprocess IPC integration tests for multi-slot concurrent chat
//! serving and per-slot disconnect cancellation (#3093).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use astronomical_daemon::{
    ChatGenerationExecutor, ChatGenerationStreamEvent, WorkerHandle, WorkerHealthStatus,
};
use ipc_protocol::{ChatGenerationCommand, ChatGenerationCompletionReason, ChatMessage};
use tokio::time::{sleep, timeout};

use crate::support::daemon::{
    default_worker_startup_configuration, minimal_chat_command, receive_chat_stream_event,
    test_performance_log, wait_for_worker_health,
};

const PARALLEL_MODEL_ID: &str = "astronomical/test-worker";

async fn launch_two_slot_test_worker() -> WorkerHandle {
    let worker_executable_path = std::env::var("CARGO_BIN_EXE_astronomical-daemon-test-worker")
        .expect("Cargo should provide the test worker path");
    let temporary_directory = tempfile::tempdir().expect("temp dir should create");
    let mut startup_configuration = default_worker_startup_configuration(
        "parallel-slots-generation",
        temporary_directory.path(),
    );
    startup_configuration.parallel_slots = Some(2);
    let worker_handle = WorkerHandle::launch_with_startup_configuration(
        worker_executable_path,
        Duration::from_secs(5),
        test_performance_log(),
        Arc::new(HashMap::new()),
        startup_configuration,
    )
    .await
    .expect("two-slot test worker should launch");
    wait_for_worker_health(
        &worker_handle,
        WorkerHealthStatus::Ready,
        Duration::from_secs(5),
    )
    .await;
    timeout(Duration::from_secs(2), async {
        while worker_handle
            .worker_health_snapshot()
            .parallel_slots
            .as_ref()
            .map(|status| status.admitted_slots)
            != Some(2)
        {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("two-slot worker should publish admitted_slots == 2");
    let _leaked_dir = temporary_directory.keep();
    worker_handle
}

fn parallel_directive_command(request_id: u64, directive: &str) -> ChatGenerationCommand {
    let mut command = minimal_chat_command(PARALLEL_MODEL_ID, request_id, 16);
    command.messages = vec![ChatMessage::User {
        content: directive.to_owned(),
        images: Vec::new(),
    }];
    command
}

async fn start_held_slot_a(
    worker_handle: &WorkerHandle,
    request_id: u64,
) -> tokio::sync::mpsc::Receiver<ChatGenerationStreamEvent> {
    let mut stream = worker_handle
        .start_chat_generation(parallel_directive_command(request_id, "parallel:hold"))
        .await
        .expect("slot A should start");
    assert_eq!(
        receive_chat_stream_event(&mut stream, Duration::from_secs(2)).await,
        ChatGenerationStreamEvent::TextFragment("slot-a-0".to_owned())
    );
    stream
}

async fn assert_completed_eos(stream: &mut tokio::sync::mpsc::Receiver<ChatGenerationStreamEvent>) {
    assert!(matches!(
        receive_chat_stream_event(stream, Duration::from_secs(2)).await,
        ChatGenerationStreamEvent::Completed {
            reason: ChatGenerationCompletionReason::EndOfSequence,
            ..
        }
    ));
}

#[tokio::test]
async fn should_serve_two_concurrent_chat_requests_and_interleave_their_outputs() {
    let worker_handle = launch_two_slot_test_worker().await;
    let mut slot_a_stream = start_held_slot_a(&worker_handle, 1).await;

    let mut slot_b_stream = timeout(
        Duration::from_secs(2),
        worker_handle.start_chat_generation(parallel_directive_command(2, "parallel:release")),
    )
    .await
    .expect("slot B must admit concurrently while slot A is still running")
    .expect("slot B should start");

    assert_eq!(
        receive_chat_stream_event(&mut slot_b_stream, Duration::from_secs(2)).await,
        ChatGenerationStreamEvent::TextFragment("slot-b-0".to_owned())
    );
    assert_eq!(
        receive_chat_stream_event(&mut slot_a_stream, Duration::from_secs(2)).await,
        ChatGenerationStreamEvent::TextFragment("slot-a-1".to_owned())
    );
    assert_completed_eos(&mut slot_a_stream).await;
    assert_completed_eos(&mut slot_b_stream).await;
    worker_handle
        .shutdown()
        .await
        .expect("two-slot worker should shut down cleanly");
}

#[tokio::test]
async fn should_cancel_only_the_disconnected_chat_slot_and_preserve_its_live_sibling() {
    let worker_handle = launch_two_slot_test_worker().await;
    let slot_a_stream = start_held_slot_a(&worker_handle, 11).await;

    let mut slot_b_stream = timeout(
        Duration::from_secs(2),
        worker_handle
            .start_chat_generation(parallel_directive_command(12, "parallel:hold-for-cancel")),
    )
    .await
    .expect("slot B must admit concurrently while slot A is open")
    .expect("slot B should start");
    assert_eq!(
        receive_chat_stream_event(&mut slot_b_stream, Duration::from_secs(2)).await,
        ChatGenerationStreamEvent::TextFragment("slot-b-0".to_owned())
    );

    drop(slot_a_stream);

    assert_eq!(
        receive_chat_stream_event(&mut slot_b_stream, Duration::from_secs(2)).await,
        ChatGenerationStreamEvent::TextFragment("sibling-survived".to_owned())
    );
    assert_completed_eos(&mut slot_b_stream).await;
    assert_eq!(
        worker_handle.worker_health_snapshot().status,
        WorkerHealthStatus::Ready
    );
    worker_handle
        .shutdown()
        .await
        .expect("two-slot worker should shut down cleanly");
}
