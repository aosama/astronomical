//! Unit contracts for the pure image-event helpers: progress validation,
//! completed-result validation, and finalization duration accounting.

use std::sync::Arc;

use ipc_protocol::{
    GeneratedImage, ImageGenerationFailureReason, ImageGenerationPhase,
    ImageGenerationResultMetadata, ImageGenerationSettings, RequestId,
};
use tokio::sync::{Semaphore, mpsc};

use super::{
    WorkerControlError, image_finalization_durations, validate_image_completed_result,
    validate_image_generation_progress,
};
use crate::worker::loop_types::ActiveImageGeneration;

fn acquirable_permit() -> tokio::sync::OwnedSemaphorePermit {
    Arc::new(Semaphore::new(1))
        .try_acquire_owned()
        .expect("the test semaphore permit should be acquirable")
}

fn admitted_settings() -> ImageGenerationSettings {
    ImageGenerationSettings {
        width_pixels: 512,
        height_pixels: 512,
        steps: 4,
        guidance_thousandths: 4_500,
        seed: 7,
    }
}

fn active_image() -> ActiveImageGeneration {
    let (image_result_sender, _image_result_receiver) = mpsc::channel(1);
    ActiveImageGeneration {
        _active_generation_permit: acquirable_permit(),
        request_id: RequestId::new(2),
        model_id: String::from("qwen-image"),
        settings: admitted_settings(),
        admitted_at: tokio::time::Instant::now(),
        queue_wait_elapsed: std::time::Duration::from_millis(20),
        swap_load_elapsed: std::time::Duration::from_millis(30),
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
    }
}

fn matching_result_metadata(elapsed_millis: u64) -> ImageGenerationResultMetadata {
    ImageGenerationResultMetadata {
        width_pixels: 512,
        height_pixels: 512,
        steps: 4,
        guidance_thousandths: 4_500,
        seed: 7,
        elapsed_millis,
    }
}

fn png_encoded_image() -> GeneratedImage {
    GeneratedImage {
        mime_type: String::from("image/png"),
        encoded_bytes: vec![1, 2, 3],
    }
}

fn assert_protocol_violation<T: std::fmt::Debug>(
    validation_outcome: Result<T, WorkerControlError>,
    expected_description: &'static str,
) {
    match validation_outcome {
        Err(WorkerControlError::WorkerProtocolViolation { description }) => {
            assert_eq!(description, expected_description);
        }
        other => panic!("expected a worker protocol violation, got {other:?}"),
    }
}

#[test]
fn should_validate_image_generation_progress_and_reject_monotonicity_or_step_violations() {
    let fresh_image = active_image();
    assert!(
        validate_image_generation_progress(
            &fresh_image,
            ImageGenerationPhase::Denoising,
            2,
            4,
            150
        )
        .is_ok()
    );

    let mut mid_progress_image = active_image();
    mid_progress_image.latest_phase = Some(ImageGenerationPhase::Denoising);
    mid_progress_image.latest_completed_steps = 2;
    mid_progress_image.latest_elapsed_millis = 150;
    assert!(
        validate_image_generation_progress(
            &mid_progress_image,
            ImageGenerationPhase::Denoising,
            2,
            4,
            150,
        )
        .is_ok()
    );

    let mut decoding_image = active_image();
    decoding_image.latest_phase = Some(ImageGenerationPhase::Decoding);

    let mut terminated_image = active_image();
    terminated_image.terminal_outcome = Some(Err(ImageGenerationFailureReason::EngineBusy));

    for (target_image, completed_steps, total_steps) in [
        (&fresh_image, 2, 8),
        (&fresh_image, 5, 4),
        (&decoding_image, 3, 4),
        (&terminated_image, 2, 4),
    ] {
        let invalid_outcome = validate_image_generation_progress(
            target_image,
            ImageGenerationPhase::Denoising,
            completed_steps,
            total_steps,
            150,
        );
        assert_protocol_violation(invalid_outcome, "invalid image generation progress");
    }
}

#[test]
fn should_validate_completed_image_result_and_reject_invalid_payloads_or_late_completions() {
    let fresh_image = active_image();
    assert!(
        validate_image_completed_result(
            &fresh_image,
            &png_encoded_image(),
            &matching_result_metadata(500),
        )
        .is_ok()
    );

    let mut boundary_elapsed_image = active_image();
    boundary_elapsed_image.latest_elapsed_millis = 500;
    assert!(
        validate_image_completed_result(
            &boundary_elapsed_image,
            &png_encoded_image(),
            &matching_result_metadata(500),
        )
        .is_ok()
    );

    let jpeg_image = GeneratedImage {
        mime_type: String::from("image/jpeg"),
        encoded_bytes: vec![1, 2, 3],
    };
    let empty_png_image = GeneratedImage {
        mime_type: String::from("image/png"),
        encoded_bytes: Vec::new(),
    };
    let mut terminated_image = active_image();
    terminated_image.terminal_outcome = Some(Err(ImageGenerationFailureReason::EngineBusy));

    for invalid_outcome in [
        validate_image_completed_result(&fresh_image, &jpeg_image, &matching_result_metadata(500)),
        validate_image_completed_result(
            &fresh_image,
            &empty_png_image,
            &matching_result_metadata(500),
        ),
        validate_image_completed_result(
            &terminated_image,
            &png_encoded_image(),
            &matching_result_metadata(500),
        ),
    ] {
        assert_protocol_violation(invalid_outcome, "invalid completed image result");
    }
}

#[test]
fn should_measure_image_finalization_durations_and_reject_missing_terminal_receipt() {
    let mut measured_image = active_image();
    let admitted_at = tokio::time::Instant::now();
    measured_image.admitted_at = admitted_at;
    measured_image.execution_started_at = admitted_at + std::time::Duration::from_millis(300);
    measured_image.terminal_received_at = Some(admitted_at + std::time::Duration::from_millis(800));
    let finalized_at = admitted_at + std::time::Duration::from_millis(1_000);

    let durations = image_finalization_durations(&measured_image, finalized_at)
        .expect("terminal-acknowledged image produces finalization durations");
    assert_eq!(durations.total_elapsed_millis, 1_000);
    assert_eq!(durations.queue_wait_elapsed_millis, 20);
    assert_eq!(durations.swap_load_elapsed_millis, 30);
    assert_eq!(durations.execution_elapsed_millis, 500);
    assert_eq!(durations.finalization_elapsed_millis, 200);

    let mut instant_image = active_image();
    instant_image.admitted_at = admitted_at;
    let instant_mark = admitted_at + std::time::Duration::from_millis(100);
    instant_image.execution_started_at = instant_mark;
    instant_image.terminal_received_at = Some(instant_mark);
    let instant_durations = image_finalization_durations(&instant_image, instant_mark)
        .expect("instant terminal receipt produces zero execution and cleanup windows");
    assert_eq!(instant_durations.execution_elapsed_millis, 0);
    assert_eq!(instant_durations.finalization_elapsed_millis, 0);
    assert_eq!(instant_durations.total_elapsed_millis, 100);

    let mut unacknowledged_image = active_image();
    unacknowledged_image.terminal_received_at = None;
    assert_protocol_violation(
        image_finalization_durations(&unacknowledged_image, tokio::time::Instant::now()),
        "image finalization lost terminal timing",
    );
}
