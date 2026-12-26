//! Unit tests for `QwenImage21MlxComponents` memory-limit updates and buffer-cache clamping.

use std::path::PathBuf;

use image_generation::image_engine_shell::ImageEngineComponents;
use model_primitives::FamilyEngineSettings;

use crate::artifact::QwenImage21ArtifactProvenance;
use crate::{
    QWEN_IMAGE_21_LICENSE_IDENTIFIER, QWEN_IMAGE_21_PROVIDER_MODEL_ID, QwenImage21MlxComponents,
};

use super::super::components::{QwenImage21EngineComponents, QwenImage21EngineRequest};

const ONE_GIB: usize = 1_073_741_824;
const PINNED_REVISION: &str = "4db4e8c0c0e7a1debf0320415bec8388e888494c";

fn build_test_components(
    startup_ceiling_bytes: usize,
    startup_buffer_cache_bytes: usize,
) -> QwenImage21MlxComponents {
    QwenImage21MlxComponents::new(
        PathBuf::from("unused-in-idle-limit-tests"),
        QwenImage21ArtifactProvenance::new(
            QWEN_IMAGE_21_PROVIDER_MODEL_ID,
            PINNED_REVISION,
            QWEN_IMAGE_21_LICENSE_IDENTIFIER,
        ),
        &FamilyEngineSettings {
            effective_mlx_memory_ceiling_bytes: startup_ceiling_bytes,
            mlx_buffer_cache_limit_bytes: startup_buffer_cache_bytes,
            floor_raise_limit_bytes: 0,
            performance_attribution_enabled: false,
            performance_attribution_log_path: PathBuf::from("unused-attribution.jsonl"),
        },
    )
}

#[test]
fn should_clamp_mlx_buffer_cache_limit_when_lowering_idle_memory_ceiling() {
    let mut components = build_test_components(26 * ONE_GIB, 26 * ONE_GIB);
    components.minimum_mlx_memory_ceiling_bytes = Some((12 * ONE_GIB) as u64);
    assert!(
        components.can_retain_resident_pipeline(),
        "26 GB ceiling exceeds 12 GB floor + 3 GB resident headroom"
    );

    let lowered_ceiling_bytes = (14 * ONE_GIB) as u64;
    let adjustment = components
        .update_mlx_memory_limit(lowered_ceiling_bytes)
        .expect("lowering idle ceiling above floor must clamp mlx_buffer_cache and succeed");
    assert!(
        !components.can_retain_resident_pipeline(),
        "14 GB ceiling is below 15 GB resident threshold so sequential component offload applies"
    );

    assert_eq!(
        adjustment.effective_mlx_memory_ceiling_bytes(),
        lowered_ceiling_bytes
    );
    assert_eq!(
        adjustment.mlx_buffer_cache_limit_bytes(),
        lowered_ceiling_bytes
    );

    let raised_ceiling_bytes = (30 * ONE_GIB) as u64;
    let raised_adjustment = components
        .update_mlx_memory_limit(raised_ceiling_bytes)
        .expect("raising ceiling above startup limit should cap buffer cache at original limit");
    assert_eq!(
        raised_adjustment.mlx_buffer_cache_limit_bytes(),
        (26 * ONE_GIB) as u64
    );
}

#[test]
fn should_accept_exact_floor_boundary_and_reject_below_floor_or_active_request() {
    let mut components = build_test_components(26 * ONE_GIB, 26 * ONE_GIB);
    let floor_bytes = (12 * ONE_GIB) as u64;
    components.minimum_mlx_memory_ceiling_bytes = Some(floor_bytes);

    let boundary_adjustment = components
        .update_mlx_memory_limit(floor_bytes)
        .expect("exact artifact floor ceiling must be accepted");
    assert_eq!(
        boundary_adjustment.effective_mlx_memory_ceiling_bytes(),
        floor_bytes
    );

    let below_floor_error = components
        .update_mlx_memory_limit(floor_bytes - 1)
        .expect_err("ceiling 1 byte below floor must be rejected");
    assert!(below_floor_error.contains("below the artifact floor"));

    components
        .start_request(
            ipc_protocol::RequestId::new(7),
            QwenImage21EngineRequest {
                prompt: "sunrise".to_owned(),
                width_pixels: 512,
                height_pixels: 512,
                steps: 4,
                seed: 42,
            },
        )
        .expect("starting idle request should succeed");
    let active_error = components
        .update_mlx_memory_limit((16 * ONE_GIB) as u64)
        .expect_err("changing memory ceiling during an active request must fail");
    assert!(active_error.contains("cannot change during image generation"));
}
