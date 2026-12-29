//! Beside-source coverage for the load accounting: the memory floor sum and the metadata of the
//! two load outcomes. None of it needs a GPU.

use model_primitives::performance_attribution::PerformanceAttributionOutcome;

use super::{
    MAXIMUM_FAILURE_DESCRIPTION_CHARACTERS, failed_load_metadata, memory_floor_bytes,
    successful_load_metadata,
};
use crate::official_profile::{
    QWEN_IMAGE_21_ACTIVATION_HEADROOM_BYTES, qwen_image_21_official_model_id,
};

const ACTIVATION_HEADROOM_BYTES: u64 = QWEN_IMAGE_21_ACTIVATION_HEADROOM_BYTES as u64;
const REVIEWED_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

#[test]
fn should_sum_component_payloads_with_activation_headroom_and_reject_overflows() {
    assert_eq!(
        memory_floor_bytes([5_000, 700, 30]),
        Some(5_730 + ACTIVATION_HEADROOM_BYTES)
    );
    assert_eq!(
        memory_floor_bytes([0, 0, 0]),
        Some(ACTIVATION_HEADROOM_BYTES)
    );
    assert_eq!(
        memory_floor_bytes([u64::MAX - ACTIVATION_HEADROOM_BYTES, 0, 0]),
        Some(u64::MAX)
    );

    assert_eq!(memory_floor_bytes([u64::MAX, 1, 0]), None);
    assert_eq!(
        memory_floor_bytes([u64::MAX / 2 + 1, u64::MAX / 2 + 1, 0]),
        None
    );
    assert_eq!(
        memory_floor_bytes([u64::MAX - ACTIVATION_HEADROOM_BYTES + 1, 0, 0]),
        None
    );
}

#[test]
fn should_build_failed_and_successful_load_attribution_metadata() {
    let failure_metadata = failed_load_metadata(REVIEWED_REVISION, "a rejected artifact");
    assert_eq!(
        failure_metadata.outcome,
        PerformanceAttributionOutcome::Failed
    );
    assert_eq!(
        failure_metadata.model_id.as_deref(),
        Some(qwen_image_21_official_model_id())
    );
    assert_eq!(
        failure_metadata.model_revision.as_deref(),
        Some(REVIEWED_REVISION)
    );
    assert_eq!(failure_metadata.total_artifact_payload_bytes, None);
    assert_eq!(failure_metadata.resident_model_payload_bytes, Some(0));
    assert_eq!(failure_metadata.model_shard_count, None);
    assert_eq!(
        failure_metadata.failure_description.as_deref(),
        Some("a rejected artifact")
    );

    assert_eq!(
        failed_load_metadata(REVIEWED_REVISION, "")
            .failure_description
            .as_deref(),
        Some("")
    );

    let long_description = "é".repeat(MAXIMUM_FAILURE_DESCRIPTION_CHARACTERS + 40);
    let truncated_description = failed_load_metadata(REVIEWED_REVISION, &long_description)
        .failure_description
        .expect("a failed load always carries a description");
    assert_eq!(
        truncated_description.chars().count(),
        MAXIMUM_FAILURE_DESCRIPTION_CHARACTERS
    );

    let success_metadata =
        successful_load_metadata(REVIEWED_REVISION, 9_000 + ACTIVATION_HEADROOM_BYTES);
    assert_eq!(
        success_metadata.outcome,
        PerformanceAttributionOutcome::Success
    );
    assert_eq!(success_metadata.total_artifact_payload_bytes, Some(9_000));
    assert_eq!(success_metadata.resident_model_payload_bytes, Some(0));
    assert_eq!(success_metadata.model_shard_count, Some(3));
    assert_eq!(success_metadata.failure_description, None);

    let below_headroom = successful_load_metadata(REVIEWED_REVISION, ACTIVATION_HEADROOM_BYTES - 1);
    assert_eq!(below_headroom.total_artifact_payload_bytes, None);
}
