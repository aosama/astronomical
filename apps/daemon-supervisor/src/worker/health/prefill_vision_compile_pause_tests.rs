//! Unit tests for mid-prefill Apple Neural Engine vision bucket compilation
//! pause tracking on [`WorkerHealthSnapshot`] (#3799).

use std::sync::{Arc, RwLock};
use std::time::Duration;

use ipc_protocol::{
    NeuralEngineVisionState, NeuralEngineVisionStatus, WorkerPromptProcessingPhase,
};

use super::health_test_support::ready_snapshot;
use super::{
    ActiveRequestProgress, clear_active_request_progress, publish_active_request_progress,
    publish_neural_engine_vision,
};

fn vision_status(state: NeuralEngineVisionState) -> NeuralEngineVisionStatus {
    let mut status =
        NeuralEngineVisionStatus::ready(27, "fp16", vec![1_024, 2_304, 4_096], 900_000_000);
    status.state = state;
    status.active_bucket_patches = matches!(
        state,
        NeuralEngineVisionState::Compiling | NeuralEngineVisionState::Encoding
    )
    .then_some(1_024);
    status.loaded_bucket_count = 1;
    status
}

fn prefill_progress(
    phase_started_at: tokio::time::Instant,
    processed_tokens: u32,
) -> ActiveRequestProgress {
    ActiveRequestProgress::Prefill {
        prompt_processing_phase: WorkerPromptProcessingPhase::Target,
        processed_tokens,
        total_tokens: 4_096,
        phase_started_at,
        elapsed_millis: 500,
        completed_prefill_chunk_tokens: Some(processed_tokens),
        prompt_layer_progress: None,
    }
}

#[tokio::test(start_paused = true)]
async fn should_accumulate_and_close_vision_compile_pauses_across_active_prefill() {
    let health = Arc::new(RwLock::new(ready_snapshot()));
    let phase_start = tokio::time::Instant::now();
    publish_active_request_progress(&health, prefill_progress(phase_start, 512));

    // Encoding does not pause the prompt-prefill clock.
    publish_neural_engine_vision(
        &health,
        Some(vision_status(NeuralEngineVisionState::Encoding)),
    );
    tokio::time::advance(Duration::from_millis(800)).await;
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        0
    );

    // First cold bucket compile pauses live elapsed time, including repeated
    // `Compiling` announcements without double-counting.
    publish_neural_engine_vision(
        &health,
        Some(vision_status(NeuralEngineVisionState::Compiling)),
    );
    tokio::time::advance(Duration::from_millis(5_000)).await;
    publish_neural_engine_vision(
        &health,
        Some(vision_status(NeuralEngineVisionState::Compiling)),
    );
    tokio::time::advance(Duration::from_millis(6_789)).await;
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        11_789
    );

    // Closing back to Encoding freezes the accumulated 11,789 ms across chunk
    // progress updates on the same prefill phase.
    publish_neural_engine_vision(
        &health,
        Some(vision_status(NeuralEngineVisionState::Encoding)),
    );
    tokio::time::advance(Duration::from_millis(1_000)).await;
    publish_active_request_progress(&health, prefill_progress(phase_start, 2_048));
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        11_789
    );

    // Second cold compile during the same prefill adds to the total.
    publish_neural_engine_vision(
        &health,
        Some(vision_status(NeuralEngineVisionState::Compiling)),
    );
    tokio::time::advance(Duration::from_millis(2_500)).await;
    publish_neural_engine_vision(&health, Some(vision_status(NeuralEngineVisionState::Ready)));
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        14_289
    );
}

#[tokio::test(start_paused = true)]
async fn should_ignore_compile_outside_prefill_and_reset_on_new_phase_or_clear() {
    let health = Arc::new(RwLock::new(ready_snapshot()));

    // Negative: compiling while idle or during PromptPreparation must not pause Prefill.
    publish_neural_engine_vision(
        &health,
        Some(vision_status(NeuralEngineVisionState::Compiling)),
    );
    tokio::time::advance(Duration::from_millis(4_000)).await;
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        0
    );

    // Boundary: entering Prefill while vision is ALREADY Compiling starts the
    // pause clock at Prefill entry (not backdated to idle time).
    let first_phase_start = tokio::time::Instant::now();
    publish_active_request_progress(&health, prefill_progress(first_phase_start, 0));
    tokio::time::advance(Duration::from_millis(1_200)).await;
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        1_200
    );

    // Starting a new Prefill phase with a new `phase_started_at` resets prior pause.
    publish_neural_engine_vision(&health, Some(vision_status(NeuralEngineVisionState::Ready)));
    tokio::time::advance(Duration::from_millis(100)).await;
    let second_phase_start = tokio::time::Instant::now();
    publish_active_request_progress(&health, prefill_progress(second_phase_start, 0));
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        0
    );

    // Clearing active request progress also clears any open compile pause.
    publish_neural_engine_vision(
        &health,
        Some(vision_status(NeuralEngineVisionState::Compiling)),
    );
    tokio::time::advance(Duration::from_millis(3_000)).await;
    clear_active_request_progress(&health);
    assert_eq!(
        health
            .read()
            .unwrap()
            .effective_prefill_vision_compile_pause_millis(),
        0
    );
}
