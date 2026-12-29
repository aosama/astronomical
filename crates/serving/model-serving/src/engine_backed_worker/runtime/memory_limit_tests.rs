//! Unit contracts for the pure MLX memory-limit planning helpers.
//!
//! These helpers decide rejection, ceiling resolution, and image-failure
//! mapping before any protocol event is emitted, so they are covered as
//! pure units here.

use ipc_protocol::ImageGenerationFailureReason;

use super::{
    effective_requested_ceiling_after_wired_claim, is_mlx_memory_limit_request_out_of_bounds,
    map_image_memory_limit_failure_to_engine_error,
};
use crate::InferenceEngineError;

const MACHINE_MLX_MEMORY_CEILING_BYTES: u64 = 100_000;

#[test]
fn should_enforce_mlx_memory_limit_request_bounds() {
    assert!(is_mlx_memory_limit_request_out_of_bounds(
        0,
        MACHINE_MLX_MEMORY_CEILING_BYTES
    ));
    assert!(is_mlx_memory_limit_request_out_of_bounds(
        MACHINE_MLX_MEMORY_CEILING_BYTES + 1,
        MACHINE_MLX_MEMORY_CEILING_BYTES
    ));
    assert!(!is_mlx_memory_limit_request_out_of_bounds(
        MACHINE_MLX_MEMORY_CEILING_BYTES,
        MACHINE_MLX_MEMORY_CEILING_BYTES
    ));
    assert!(!is_mlx_memory_limit_request_out_of_bounds(
        MACHINE_MLX_MEMORY_CEILING_BYTES - 1,
        MACHINE_MLX_MEMORY_CEILING_BYTES
    ));
}

#[test]
fn should_resolve_effective_requested_ceiling_against_machine_and_wired_residency() {
    assert_eq!(
        effective_requested_ceiling_after_wired_claim(50_000, 200_000, None),
        50_000
    );
    assert_eq!(
        effective_requested_ceiling_after_wired_claim(
            MACHINE_MLX_MEMORY_CEILING_BYTES,
            MACHINE_MLX_MEMORY_CEILING_BYTES,
            None,
        ),
        MACHINE_MLX_MEMORY_CEILING_BYTES
    );
    // A 100,000-byte wired claim plans against 97,500 bytes (2.5% Metal working-set margin).
    assert_eq!(
        effective_requested_ceiling_after_wired_claim(99_000, 200_000, Some(100_000)),
        97_500
    );
    assert_eq!(
        effective_requested_ceiling_after_wired_claim(300_000, 200_000, Some(400_000)),
        200_000
    );
}

#[test]
fn should_map_image_memory_limit_failures_to_busy_or_fatal_engine_errors() {
    assert!(matches!(
        map_image_memory_limit_failure_to_engine_error(ImageGenerationFailureReason::EngineBusy),
        InferenceEngineError::EngineBusy
    ));

    for (image_failure, expected_reason) in [
        (
            ImageGenerationFailureReason::InvalidRequest {
                reason: "width out of range".to_owned(),
            },
            "width out of range",
        ),
        (
            ImageGenerationFailureReason::EncodingFailed {
                reason: "prompt encoding failed".to_owned(),
            },
            "prompt encoding failed",
        ),
        (
            ImageGenerationFailureReason::FatalExecution {
                reason: "command buffer failed".to_owned(),
            },
            "command buffer failed",
        ),
        (
            ImageGenerationFailureReason::Cancelled,
            "image memory-limit update failed: Cancelled",
        ),
    ] {
        let mapped_error = map_image_memory_limit_failure_to_engine_error(image_failure);
        let InferenceEngineError::Fatal { reason } = mapped_error else {
            panic!("expected a fatal error, got {mapped_error:?}");
        };
        assert_eq!(reason, expected_reason);
    }
}
