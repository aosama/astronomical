//! Contracts for Flash-Next inter-layer deferred write-back preservation (#3708).

use super::{
    FlashNextLaneState, OwnedPendingLaneWriteBack, should_defer_flash_next_write_back_for_boundary,
};

#[test]
fn should_defer_write_back_only_on_non_ngram_interior_flash_next_boundaries() {
    // Positive: interior Flash-Next layers after the n-gram layer defer write-back.
    assert!(should_defer_flash_next_write_back_for_boundary(
        1,
        40,
        Some(1),
        false
    ));
    assert!(should_defer_flash_next_write_back_for_boundary(
        38,
        40,
        Some(1),
        false
    ));

    // Boundary: layer right before the n-gram layer and the final layer must materialize.
    assert!(!should_defer_flash_next_write_back_for_boundary(
        0,
        40,
        Some(1),
        false
    ));
    assert!(!should_defer_flash_next_write_back_for_boundary(
        39,
        40,
        Some(1),
        false
    ));
    assert!(!should_defer_flash_next_write_back_for_boundary(
        0,
        1,
        Some(1),
        false
    ));

    // Negative: single-stream models and layers whose successor carries n-gram weights never defer.
    assert!(!should_defer_flash_next_write_back_for_boundary(
        5, 40, None, false
    ));
    assert!(!should_defer_flash_next_write_back_for_boundary(
        5,
        40,
        Some(1),
        true
    ));
    assert!(!should_defer_flash_next_write_back_for_boundary(
        40,
        40,
        Some(1),
        false
    ));
}

#[test]
#[serial_test::file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_account_for_pending_write_back_payload_and_roots_without_retaining_block_input() {
    use crate::qwen4_exp::hyper_connection::LaneRead;
    use mlx_bridge::MlxDtype;
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};

    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 128 * 1024 * 1024).expect("valid memory limits"),
    )
    .expect("direct MLX runtime should initialize");

    let lanes = runtime
        .zeros(&[1, 8, 64], MlxDtype::BFloat16)
        .expect("lanes");
    let block_input = runtime
        .zeros(&[1, 8, 16], MlxDtype::BFloat16)
        .expect("block_input");
    let block_output = runtime
        .zeros(&[1, 8, 16], MlxDtype::BFloat16)
        .expect("block_output");
    let write_back_weights = runtime
        .zeros(&[1, 8, 4], MlxDtype::BFloat16)
        .expect("write_back_weights");

    let expected_pending_bytes =
        (block_output.byte_count() + lanes.byte_count() + write_back_weights.byte_count()) as u64;
    let lane_read = LaneRead {
        block_input,
        lanes: lanes.retain().expect("retain lanes"),
        write_back_weights,
        pre_prepared_ane_tiles: None,
    };

    // Positive: pending state reports exact bytes (excluding dead block_input) and exposes extra roots.
    let pending = FlashNextLaneState::PendingWriteBack(OwnedPendingLaneWriteBack::from_lane_read(
        block_output,
        lane_read,
    ));
    assert_eq!(pending.payload_byte_count(), expected_pending_bytes);
    assert_eq!(pending.primary_evaluation_root().shape(), vec![1, 8, 16]);
    assert_eq!(pending.extra_evaluation_roots().len(), 2);
    assert!(pending.materialized_ref().is_none());

    // Positive: retained clone preserves payload bytes and shapes for OOM span rewind.
    let retained_pending = pending.retained().expect("retain pending state");
    assert_eq!(
        retained_pending.payload_byte_count(),
        expected_pending_bytes
    );

    // Boundary: materialized state exposes zero extra roots and returns its array directly.
    let materialized = FlashNextLaneState::Materialized(lanes);
    assert_eq!(materialized.payload_byte_count(), 8 * 64 * 2);
    assert_eq!(
        materialized.primary_evaluation_root().shape(),
        vec![1, 8, 64]
    );
    assert!(materialized.extra_evaluation_roots().is_empty());
    assert!(materialized.materialized_ref().is_some());
}
