use std::path::PathBuf;

use model_primitives::FamilyEngineSettings;

use super::{
    MAXIMUM_IMAGE_FAILURE_DESCRIPTION_CHARACTERS, MlxImageRuntimeHost,
    bounded_image_failure_description, memory_readings_from_bytes,
};

#[test]
fn should_bound_failure_descriptions_and_convert_memory_readings() {
    // Edge: None stays None.
    assert_eq!(bounded_image_failure_description(None), None);

    // Positive: short description is preserved verbatim.
    assert_eq!(
        bounded_image_failure_description(Some("short failure")),
        Some("short failure".to_owned())
    );

    // Boundary: descriptions over 512 characters are truncated on char boundaries.
    let oversized_description = "é".repeat(MAXIMUM_IMAGE_FAILURE_DESCRIPTION_CHARACTERS + 25);
    let bounded = bounded_image_failure_description(Some(&oversized_description))
        .expect("bounded failure description should be Some");
    assert_eq!(
        bounded.chars().count(),
        MAXIMUM_IMAGE_FAILURE_DESCRIPTION_CHARACTERS
    );

    // Negative/positive memory readings conversion.
    assert_eq!(memory_readings_from_bytes(None), (None, None, None));
    assert_eq!(
        memory_readings_from_bytes(Some((10, 20, 30))),
        (Some(10), Some(20), Some(30))
    );
}

#[test]
fn should_initialize_host_settings_and_reject_missing_runtime() {
    let settings = FamilyEngineSettings {
        effective_mlx_memory_ceiling_bytes: 8 * 1024 * 1024 * 1024,
        floor_raise_limit_bytes: 0,
        mlx_buffer_cache_limit_bytes: 512 * 1024 * 1024,
        performance_attribution_enabled: true,
        performance_attribution_log_path: PathBuf::from("attribution.jsonl"),
    };
    let mut host = MlxImageRuntimeHost::new(&settings);
    assert!(host.new_attribution().is_enabled());
    assert!(host.collect_default_memory_telemetry().is_none());
    assert!(host.take_post_cleanup_memory_telemetry().is_none());

    // Negative: uninitialized host returns an error when runtime is requested.
    assert!(host.runtime().is_err());

    // Positive: adopting a floor-raise limit updates host state.
    host.adopt_floor_raise_limit(16 * 1024 * 1024 * 1024);
    assert_eq!(host.floor_raise_limit_bytes, 16 * 1024 * 1024 * 1024);
}
