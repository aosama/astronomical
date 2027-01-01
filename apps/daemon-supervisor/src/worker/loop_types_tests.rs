//! Unit contracts for the loop-carried types: the active request's per-modality
//! channel extractors the worker loop's `select!` branches depend on.

use std::sync::Arc;

use ipc_protocol::{ImageGenerationSettings, RequestId};
use tokio::sync::{Semaphore, mpsc};

use crate::worker::loop_types::{
    ActiveChatSlots, ActiveEmbeddingsGeneration, ActiveGeneration, ActiveImageGeneration,
    ActiveWorkerRequest,
};
use crate::{ChatGenerationStreamEvent, EmbeddingsExecutionError, ImageGenerationExecutionError};

fn acquirable_permit() -> tokio::sync::OwnedSemaphorePermit {
    Arc::new(Semaphore::new(1))
        .try_acquire_owned()
        .expect("the test semaphore permit should be acquirable")
}

pub fn test_chat_generation_command(
    request_number: u64,
    model_id: &str,
    user_content: String,
    max_output_tokens: u16,
) -> ipc_protocol::ChatGenerationCommand {
    ipc_protocol::ChatGenerationCommand {
        request_id: RequestId::new(request_number),
        model: model_id.to_owned(),
        messages: vec![ipc_protocol::ChatMessage::User {
            content: user_content,
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ipc_protocol::ChatToolChoice::Auto,
        settings: ipc_protocol::ChatGenerationSettings::with_max_output_tokens(max_output_tokens),
        structured_generation: None,
    }
}

pub fn test_active_generation(
    request_id: RequestId,
    stream_event_sender: mpsc::Sender<ChatGenerationStreamEvent>,
    max_output_tokens: u16,
) -> ActiveGeneration {
    ActiveGeneration {
        _active_generation_permit: acquirable_permit(),
        _large_context_slot_permit: None,
        generated_token_count: 0,
        generation_started_at: None,
        generation_preparation_started_at: None,
        generation_preparation_elapsed_millis: None,
        first_decode_forward_elapsed_millis: None,
        time_to_first_output_millis: None,
        final_resident_expert_count: None,
        final_resident_expert_payload_bytes: None,
        latest_generation_progress_token_count: 0,
        max_output_tokens: Some(max_output_tokens),
        next_sequence_number: 0,
        next_tool_call_index: 0,
        completed_tool_calls: Vec::new(),
        request_started_at: tokio::time::Instant::now(),
        preparation_stage_started_at: None,
        prefill_phase_started_at: None,
        prefill_work: Default::default(),
        maximum_mlx_peak_memory_bytes: None,
        last_mlx_active_memory_bytes: None,
        request_id,
        stream_event_sender,
        chat_work: crate::worker::loop_types::ChatWork::Generate,
        drafting_statistics: None,
        is_cancelling: false,
    }
}

pub fn test_decode_memory_snapshot(
    peak_memory_bytes: u64,
) -> ipc_protocol::WorkerMlxMemorySnapshot {
    ipc_protocol::WorkerMlxMemorySnapshot {
        source: ipc_protocol::MlxMemorySnapshotSource::DecodeSubmitted,
        active_memory_bytes: peak_memory_bytes / 2,
        mlx_buffer_cache_bytes: 0,
        peak_memory_bytes,
        expert_payload_bytes: 0,
        model_core_payload_bytes: 0,
        context_state_payload_bytes: 0,
        memory_ceiling_utilization: None,
        memory_ledger: None,
    }
}

fn active_chat_request(
    stream_event_sender: mpsc::Sender<ChatGenerationStreamEvent>,
) -> ActiveWorkerRequest {
    ActiveWorkerRequest::Chat(ActiveChatSlots::solo(test_active_generation(
        RequestId::new(1),
        stream_event_sender,
        200,
    )))
}

fn active_image_request(
    image_result_sender: mpsc::Sender<
        Result<crate::ImageGenerationOutput, ImageGenerationExecutionError>,
    >,
) -> ActiveWorkerRequest {
    ActiveWorkerRequest::Image(ActiveImageGeneration {
        _active_generation_permit: acquirable_permit(),
        request_id: RequestId::new(2),
        model_id: String::from("qwen-image"),
        settings: ImageGenerationSettings {
            width_pixels: 512,
            height_pixels: 512,
            steps: 4,
            guidance_thousandths: 4_500,
            seed: 7,
        },
        admitted_at: tokio::time::Instant::now(),
        queue_wait_elapsed: std::time::Duration::ZERO,
        swap_load_elapsed: std::time::Duration::ZERO,
        execution_started_at: tokio::time::Instant::now(),
        execution_deadline: tokio::time::Instant::now(),
        progress_stall_deadline: tokio::time::Instant::now(),
        progress_stall_timeout: std::time::Duration::ZERO,
        latest_phase: None,
        latest_completed_steps: 0,
        latest_elapsed_millis: 0,
        terminal_received_at: None,
        image_result_sender,
        terminal_outcome: None,
    })
}

fn active_embeddings_request(
    embeddings_result_sender: mpsc::Sender<
        Result<crate::EmbeddingsOutput, EmbeddingsExecutionError>,
    >,
) -> ActiveWorkerRequest {
    ActiveWorkerRequest::Embeddings(ActiveEmbeddingsGeneration {
        _active_generation_permit: acquirable_permit(),
        request_id: RequestId::new(3),
        terminal_received_at: None,
        execution_deadline: tokio::time::Instant::now(),
        result_sender: embeddings_result_sender,
        terminal_outcome: None,
    })
}

#[test]
fn should_return_the_chat_stream_channel_only_for_an_active_chat_request() {
    let (stream_event_sender, mut stream_event_receiver) = mpsc::channel(1);
    let active_request = active_chat_request(stream_event_sender);

    let extracted_chat_senders = active_request.chat_stream_event_senders();
    assert_eq!(
        extracted_chat_senders.len(),
        1,
        "a chat request must expose its stream-event channel"
    );
    assert!(
        active_request.image_result_sender().is_none(),
        "a chat request has no image result channel"
    );
    assert!(
        active_request.embeddings_result_sender().is_none(),
        "a chat request has no embeddings result channel"
    );

    // The extracted sender must address the very same channel the request
    // owns: an event sent through the clone arrives on the original receiver.
    let send_outcome =
        extracted_chat_senders[0]
            .1
            .try_send(ChatGenerationStreamEvent::TextFragment(String::from(
                "roundtrip",
            )));
    assert!(send_outcome.is_ok());
    let received_event = stream_event_receiver
        .try_recv()
        .expect("the extracted clone addresses the original channel");
    assert_eq!(
        received_event,
        ChatGenerationStreamEvent::TextFragment(String::from("roundtrip"))
    );
}

#[test]
fn should_return_the_image_result_channel_only_for_an_active_image_request() {
    let (image_result_sender, mut image_result_receiver) = mpsc::channel(1);
    let active_request = active_image_request(image_result_sender);

    let extracted_image_sender = active_request.image_result_sender();
    assert!(
        extracted_image_sender.is_some(),
        "an image request must expose its result channel"
    );
    assert!(
        active_request.chat_stream_event_senders().is_empty(),
        "an image request has no chat stream channel"
    );
    assert!(
        active_request.embeddings_result_sender().is_none(),
        "an image request has no embeddings result channel"
    );

    let send_outcome = extracted_image_sender
        .expect("checked above")
        .try_send(Err(ImageGenerationExecutionError::DeadlineExceeded));
    assert!(send_outcome.is_ok());
    let received_outcome = image_result_receiver
        .try_recv()
        .expect("the extracted clone addresses the original channel");
    assert!(matches!(
        received_outcome,
        Err(ImageGenerationExecutionError::DeadlineExceeded)
    ));
}

#[test]
fn should_return_the_embeddings_result_channel_only_for_an_active_embeddings_request() {
    let (embeddings_result_sender, mut embeddings_result_receiver) = mpsc::channel(1);
    let active_request = active_embeddings_request(embeddings_result_sender);

    let extracted_embeddings_sender = active_request.embeddings_result_sender();
    assert!(
        extracted_embeddings_sender.is_some(),
        "an embeddings request must expose its result channel"
    );
    assert!(
        active_request.chat_stream_event_senders().is_empty(),
        "an embeddings request has no chat stream channel"
    );
    assert!(
        active_request.image_result_sender().is_none(),
        "an embeddings request has no image result channel"
    );

    let send_outcome = extracted_embeddings_sender
        .expect("checked above")
        .try_send(Err(EmbeddingsExecutionError::WorkerUnavailable));
    assert!(send_outcome.is_ok());
    let received_outcome = embeddings_result_receiver
        .try_recv()
        .expect("the extracted clone addresses the original channel");
    assert!(matches!(
        received_outcome,
        Err(EmbeddingsExecutionError::WorkerUnavailable)
    ));
}

#[test]
fn should_isolate_preparation_and_prefill_phase_clocks_from_prior_request_stages() {
    let (stream_event_sender, _stream_event_receiver) = mpsc::channel(4);
    let mut active_generation = test_active_generation(RequestId::new(9), stream_event_sender, 64);
    let earlier_request_origin = tokio::time::Instant::now() - std::time::Duration::from_secs(46);
    active_generation.request_started_at = earlier_request_origin;

    // Positive: first preparation stage stamps a fresh origin strictly after request_started_at.
    let cache_restore_origin = active_generation.preparation_stage_started_at(
        ipc_protocol::PromptPreparationStage::RestoringAstroSsdPromptCache,
    );
    assert!(cache_restore_origin > earlier_request_origin);

    // Negative: repeated progress ticks in the same stage preserve its origin.
    assert_eq!(
        active_generation.preparation_stage_started_at(
            ipc_protocol::PromptPreparationStage::RestoringAstroSsdPromptCache
        ),
        cache_restore_origin
    );

    // Boundary: advancing to vision encoding resets preparation origin, and starting
    // target text prefill stamps an independent prefill origin unaffected by request_started_at.
    let vision_origin = active_generation
        .preparation_stage_started_at(ipc_protocol::PromptPreparationStage::EncodingImages);
    assert!(vision_origin >= cache_restore_origin);

    let target_prefill_origin = active_generation
        .prefill_phase_started_at(ipc_protocol::WorkerPromptProcessingPhase::Target);
    assert!(target_prefill_origin >= vision_origin);
    assert_eq!(
        active_generation
            .prefill_phase_started_at(ipc_protocol::WorkerPromptProcessingPhase::Target),
        target_prefill_origin
    );
}
