//! Unit and component contracts for large-context concurrent slot gating
//! (#3620): prompt-token heuristic boundaries plus `WorkerHandle` semaphore
//! serialization, short-request concurrency, queue-drop cleanup, and
//! deadlock-freedom against exclusive modalities.

use std::sync::{Arc, RwLock, atomic::AtomicU64};
use std::time::Duration;

use ipc_protocol::{
    ChatGenerationCommand, ChatImageInput, ChatMessage, ChatToolDefinition, ParallelSlotsStatus,
    RequestId, StructuredGenerationConstraint,
};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tokio::time::timeout;

use super::{
    ESTIMATED_TOKENS_PER_IMAGE, ESTIMATED_UTF8_BYTES_PER_TOKEN,
    LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS, estimated_prompt_tokens,
    requires_large_context_slot,
};
use crate::worker::handle::{ACTIVE_GENERATION_SLOTS, GENERATION_QUEUE_DEPTH, WorkerHandle};
use crate::worker::loop_types::{ChatWork, WorkerLoopCommand};
use crate::worker::loop_types_tests::test_chat_generation_command;
use crate::{WorkerHealthSnapshot, WorkerHealthStatus};

const TEST_MODEL_ID: &str = "example/qwen4-35b";

fn chat_command_with_text_bytes(request_number: u64, text_bytes: usize) -> ChatGenerationCommand {
    test_chat_generation_command(request_number, TEST_MODEL_ID, "x".repeat(text_bytes), 64)
}

fn multi_slot_test_worker_handle(
    admitted_slots: u8,
) -> (WorkerHandle, mpsc::Receiver<WorkerLoopCommand>) {
    let (command_sender, command_receiver) = mpsc::channel(16);
    let mut snapshot = WorkerHealthSnapshot::unavailable(WorkerHealthStatus::Ready);
    snapshot.ready_model_id = Some(TEST_MODEL_ID.to_owned());
    let mut parallel_slots = ParallelSlotsStatus::solo(Some(admitted_slots), None);
    parallel_slots.admitted_slots = admitted_slots;
    snapshot.parallel_slots = Some(parallel_slots);
    let worker_handle = WorkerHandle {
        active_generation_permits: Arc::new(Semaphore::new(ACTIVE_GENERATION_SLOTS)),
        generation_queue_permits: Arc::new(Semaphore::new(GENERATION_QUEUE_DEPTH)),
        large_context_slot_permits: Arc::new(Semaphore::new(1)),
        command_sender: Some(command_sender),
        health_snapshot: Arc::new(RwLock::new(snapshot)),
        idle_model_unload_seconds: Arc::new(AtomicU64::new(0)),
        idle_clock_last_activity_millis: Arc::new(AtomicU64::new(0)),
        active_ngram_cancel: Arc::new(crate::worker::ngram_database::NgramCancelSignal::default()),
    };
    (worker_handle, command_receiver)
}

#[test]
fn should_gate_at_exact_large_context_threshold_boundary() {
    let exact_boundary_bytes =
        (LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS * ESTIMATED_UTF8_BYTES_PER_TOKEN) as usize;
    let boundary_command = chat_command_with_text_bytes(1, exact_boundary_bytes);
    let over_boundary_command = chat_command_with_text_bytes(2, exact_boundary_bytes + 1);

    assert_eq!(
        estimated_prompt_tokens(&boundary_command),
        LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS
    );
    assert!(!requires_large_context_slot(
        &boundary_command,
        ChatWork::Generate
    ));
    assert_eq!(
        estimated_prompt_tokens(&over_boundary_command),
        LARGE_CONTEXT_CONCURRENT_SLOT_THRESHOLD_TOKENS + 1
    );
    assert!(requires_large_context_slot(
        &over_boundary_command,
        ChatWork::Generate
    ));
}

#[test]
fn should_include_images_tools_structured_schema_and_preserved_reasoning_in_estimate() {
    let mut command = chat_command_with_text_bytes(3, 4);
    command.messages.push(ChatMessage::Assistant {
        content: Some("done".to_owned()),
        reasoning_content: Some("r".repeat(400)),
        tool_calls: Vec::new(),
    });
    command.tools.push(ChatToolDefinition {
        name: "search".to_owned(),
        description: Some("find files".to_owned()),
        parameters_json: r#"{"type":"object"}"#.to_owned(),
    });
    command.structured_generation = Some(StructuredGenerationConstraint::JsonSchema {
        schema_json: r#"{"type":"string"}"#.to_owned(),
    });
    if let ChatMessage::User { images, .. } = &mut command.messages[0] {
        for _ in 0..8 {
            images.push(ChatImageInput {
                mime_type: "image/png".to_owned(),
                decoded_bytes: vec![1, 2, 3],
            });
        }
    }

    let preserved_tokens = estimated_prompt_tokens(&command);
    assert!(preserved_tokens > 8 * ESTIMATED_TOKENS_PER_IMAGE);
    assert!(requires_large_context_slot(&command, ChatWork::Generate));

    command.settings.preserve_thinking = false;
    let dropped_reasoning_tokens = estimated_prompt_tokens(&command);
    assert_eq!(preserved_tokens - dropped_reasoning_tokens, 100);
}

#[test]
fn should_never_gate_prompt_token_counting_requests_regardless_of_size() {
    let huge_command = chat_command_with_text_bytes(4, 800_000);

    assert!(requires_large_context_slot(
        &huge_command,
        ChatWork::Generate
    ));
    assert!(!requires_large_context_slot(
        &huge_command,
        ChatWork::CountPromptTokens
    ));
}

fn spawn_chat_admission(
    worker_handle: &WorkerHandle,
    request_number: u64,
    payload_bytes: usize,
    chat_work: ChatWork,
    admission_sender: Option<oneshot::Sender<()>>,
) -> tokio::task::JoinHandle<
    Result<mpsc::Receiver<crate::ChatGenerationStreamEvent>, crate::GenerationStartError>,
> {
    let handle_clone = worker_handle.clone();
    tokio::spawn(async move {
        handle_clone
            .start_chat_generation_with_queue_admission(
                chat_command_with_text_bytes(request_number, payload_bytes),
                chat_work,
                admission_sender,
            )
            .await
    })
}

async fn receive_and_acknowledge_generate(
    command_receiver: &mut mpsc::Receiver<WorkerLoopCommand>,
) -> (RequestId, crate::worker::loop_types::ChatSlotPermits) {
    let command = timeout(Duration::from_secs(1), command_receiver.recv())
        .await
        .expect("expected Generate command to arrive promptly")
        .expect("worker command channel must remain open");
    let WorkerLoopCommand::Generate {
        slot_permits,
        queued_chat_request,
        start_sender,
        ..
    } = command
    else {
        panic!("expected WorkerLoopCommand::Generate");
    };
    start_sender
        .send(Ok(()))
        .expect("start acknowledgement should deliver");
    (
        queued_chat_request.generation_command.request_id,
        slot_permits,
    )
}

#[tokio::test]
async fn should_serialize_overlapping_large_context_requests_while_allowing_short_concurrent_slot()
{
    let (worker_handle, mut command_receiver) = multi_slot_test_worker_handle(4);
    let large_payload_bytes = 64_000;

    let large_1_task = spawn_chat_admission(
        &worker_handle,
        44,
        large_payload_bytes,
        ChatWork::Generate,
        None,
    );
    let (large_1_id, large_1_permits) =
        receive_and_acknowledge_generate(&mut command_receiver).await;
    assert_eq!(large_1_id, RequestId::new(44));
    assert!(large_1_permits.large_context_slot_permit.is_some());
    assert!(large_1_task.await.expect("join large 1").is_ok());

    let (large_2_queued_sender, large_2_queued_receiver) = oneshot::channel();
    let large_2_task = spawn_chat_admission(
        &worker_handle,
        45,
        large_payload_bytes,
        ChatWork::Generate,
        Some(large_2_queued_sender),
    );
    timeout(Duration::from_secs(1), large_2_queued_receiver)
        .await
        .expect("large request 2 must enter FIFO queue")
        .expect("admission signal should fire");
    tokio::task::yield_now().await;
    assert!(
        command_receiver.try_recv().is_err(),
        "second large-context request must stay queued while first holds large-context permit"
    );

    // Short sidecar request bypasses large_context_slot_permits concurrently.
    let short_task = spawn_chat_admission(&worker_handle, 46, 256, ChatWork::Generate, None);
    let (short_id, short_permits) = receive_and_acknowledge_generate(&mut command_receiver).await;
    assert_eq!(short_id, RequestId::new(46));
    assert!(short_permits.large_context_slot_permit.is_none());
    assert!(short_task.await.expect("join short").is_ok());
    drop(short_permits);

    // Releasing large request 1 unblocks queued large request 2 immediately.
    drop(large_1_permits);
    let (large_2_id, large_2_permits) =
        receive_and_acknowledge_generate(&mut command_receiver).await;
    assert_eq!(large_2_id, RequestId::new(45));
    assert!(large_2_permits.large_context_slot_permit.is_some());
    assert!(large_2_task.await.expect("join large 2").is_ok());
}

#[tokio::test]
async fn should_release_queue_permit_on_dropped_large_waiter_and_never_deadlock_exclusive_work() {
    let (worker_handle, mut command_receiver) = multi_slot_test_worker_handle(4);
    let large_payload_bytes = 64_000;

    let first_large_task = spawn_chat_admission(
        &worker_handle,
        1,
        large_payload_bytes,
        ChatWork::Generate,
        None,
    );
    let (_first_request_id, large_1_permits) =
        receive_and_acknowledge_generate(&mut command_receiver).await;
    assert!(first_large_task.await.expect("join 1").is_ok());

    let (waiter_admitted_sender, waiter_admitted_receiver) = oneshot::channel();
    let dropped_waiter = spawn_chat_admission(
        &worker_handle,
        2,
        large_payload_bytes,
        ChatWork::Generate,
        Some(waiter_admitted_sender),
    );
    waiter_admitted_receiver.await.expect("waiter queued");
    dropped_waiter.abort();
    let _ = dropped_waiter.await;
    assert_eq!(
        worker_handle.generation_queue_permits.available_permits(),
        GENERATION_QUEUE_DEPTH,
        "cancelling a large-context waiter must return its queue permit immediately"
    );

    // Queue an exclusive CountPromptTokens request and a third large Generate
    // request behind Large #1, then drop Large #1 to verify acyclic locking.
    let exclusive_task = spawn_chat_admission(
        &worker_handle,
        3,
        large_payload_bytes,
        ChatWork::CountPromptTokens,
        None,
    );
    let large_3_task = spawn_chat_admission(
        &worker_handle,
        4,
        large_payload_bytes,
        ChatWork::Generate,
        None,
    );
    tokio::task::yield_now().await;
    drop(large_1_permits);

    for _ in 0..2 {
        let (_request_id, slot_permits) =
            receive_and_acknowledge_generate(&mut command_receiver).await;
        drop(slot_permits);
    }
    assert!(exclusive_task.await.expect("join exclusive").is_ok());
    assert!(large_3_task.await.expect("join large 3").is_ok());
}
