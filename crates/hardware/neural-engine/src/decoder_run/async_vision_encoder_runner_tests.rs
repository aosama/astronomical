use std::path::PathBuf;

use super::AsyncVisionEncoderRunner;
use crate::core_ml::CoreMlComputeUnits;
#[cfg(target_os = "macos")]
use crate::core_ml::compile_model_to;
use crate::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use crate::decoder_run::vision_position_table::VisionPositionTable;
#[cfg(target_os = "macos")]
use crate::documents::package_layout::write_named_ml_package;
use crate::documents::vision_tower::VisionTowerShape;
#[cfg(target_os = "macos")]
use crate::documents::vision_tower::vision_tower_multifunction_document;
#[cfg(target_os = "macos")]
use crate::documents::vision_tower_weights::OwnedVisionTowerWeights;

#[cfg(target_os = "macos")]
fn build_synthetic_async_vision_runner(
    temp_dir: &std::path::Path,
) -> (AsyncVisionEncoderRunner, VisionTowerShape) {
    let shape = VisionTowerShape::new(256, 256, 8, 256, 2, 256, 1.0e-6);
    let owned_weights = OwnedVisionTowerWeights::synthetic(shape, 1);
    let (_, package_contents) =
        vision_tower_multifunction_document(shape, &owned_weights.as_borrowed(), &[256])
            .expect("build synthetic vision MIL");
    let mlpackage_path = write_named_ml_package(temp_dir, "vision_tower", &package_contents)
        .expect("write vision_tower.mlpackage");
    let compiled_path = temp_dir.join("vision_tower.mlmodelc");
    compile_model_to(&mlpackage_path, &compiled_path).expect("compile vision MIL");
    let pos_table_path = temp_dir.join("vision_pos_embed.bin");
    VisionPositionTable::new(4, shape.hidden_channels, vec![0_u16; 16 * 256])
        .expect("pos table")
        .write_to_file(&pos_table_path)
        .expect("write pos table");

    let sync_runner = VisionEncoderRunner::open(
        compiled_path,
        &pos_table_path,
        shape,
        vec![256],
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open vision runner");
    let async_runner = AsyncVisionEncoderRunner::spawn(sync_runner).expect("spawn vision worker");
    (async_runner, shape)
}

#[test]
fn should_reject_oversized_and_malformed_grids_on_background_vision_worker() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let pos_table_path = temp_dir.path().join("vision_pos_embed.bin");
    let shape = VisionTowerShape::new(256, 256, 8, 256, 2, 256, 1.0e-6);
    VisionPositionTable::new(4, shape.hidden_channels, vec![0_u16; 16 * 256])
        .expect("pos table")
        .write_to_file(&pos_table_path)
        .expect("write pos table");

    let sync_runner = VisionEncoderRunner::open(
        PathBuf::from("/nonexistent"),
        &pos_table_path,
        shape,
        vec![256],
        CoreMlComputeUnits::CpuAndNeuralEngine,
    )
    .expect("open lazy runner");
    let async_runner = AsyncVisionEncoderRunner::spawn(sync_runner).expect("spawn worker");
    assert_eq!(async_runner.loaded_bucket_count(), 0);
    assert!(!async_runner.is_bucket_loaded(256));
    assert_eq!(async_runner.release_loaded_buckets(), 0);

    let oversized = async_runner
        .submit_encode_image_patches(vec![0.0_f32; 576 * 256], 24, 24)
        .expect("submit oversized job");
    assert!(oversized.wait().is_err());

    let overflowed = async_runner
        .submit_encode_image_patches(Vec::new(), usize::MAX, 2)
        .expect("submit overflow job");
    assert!(overflowed.wait().is_err());
    assert_eq!(async_runner.loaded_bucket_count(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn should_encode_asynchronously_drain_on_early_drop_and_release_buckets() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (async_runner, shape) = build_synthetic_async_vision_runner(temp_dir.path());
    let valid_patches = vec![0.05_f32; 256 * shape.patch_input_channels];

    let pending_cold = async_runner
        .submit_encode_image_patches(valid_patches.clone(), 16, 16)
        .expect("submit first encode");
    let cold_outcome = pending_cold.wait().expect("first encode succeeds");
    assert_eq!(cold_outcome.bucket_patches, 256);
    assert!(cold_outcome.was_cold_bucket_load);
    assert_eq!(
        cold_outcome.row_major_fp16.len(),
        64 * shape.output_channels
    );
    assert_eq!(async_runner.loaded_bucket_count(), 1);
    assert!(async_runner.is_bucket_loaded(256));

    // Dropping an in-flight handle without calling `wait()` must drain the
    // worker cleanly so subsequent operations see a consistent runner.
    let abandoned_job = async_runner
        .submit_encode_image_patches(valid_patches.clone(), 16, 16)
        .expect("submit abandoned encode");
    drop(abandoned_job);

    let pending_warm = async_runner
        .submit_encode_image_patches(valid_patches, 16, 16)
        .expect("submit warm encode");
    let warm_outcome = pending_warm.wait().expect("warm encode succeeds");
    assert!(!warm_outcome.was_cold_bucket_load);
    assert_eq!(warm_outcome.row_major_fp16, cold_outcome.row_major_fp16);

    assert_eq!(async_runner.release_loaded_buckets(), 1);
    assert_eq!(async_runner.loaded_bucket_count(), 0);
}
