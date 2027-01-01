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

#[cfg(target_os = "macos")]
#[test]
fn should_run_worker_exit_hook_before_wait_and_honor_cooperative_cancellation() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (async_runner, shape) = build_synthetic_async_vision_runner(temp_dir.path());
    let valid_patches = vec![0.05_f32; 256 * shape.patch_input_channels];

    // #3793: `on_worker_exit` must decrement the pause counter on the worker
    // thread as soon as `predict()` completes, BEFORE the caller invokes `wait()`.
    let in_flight = Arc::new(AtomicUsize::new(1));
    let worker_in_flight = Arc::clone(&in_flight);
    let pending = async_runner
        .submit_encode_image_patches_with_hooks(
            valid_patches.clone(),
            16,
            16,
            None,
            Some(Box::new(move |maybe_outcome| {
                assert!(maybe_outcome.is_some());
                worker_in_flight.fetch_sub(1, Ordering::AcqRel);
            })),
        )
        .expect("submit job with exit hook");

    let deadline = Instant::now() + Duration::from_secs(10);
    while !pending.is_ready() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for background encode"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        in_flight.load(Ordering::Acquire),
        0,
        "worker exit hook must release pause counter before caller calls wait()"
    );
    let outcome = pending.wait().expect("encode succeeded");
    assert_eq!(outcome.bucket_patches, 256);

    // #3792: Pre-cancelled task skips execution immediately while still running
    // `on_worker_exit(None)` so no exclusion counter ever leaks.
    let cancel_token = Arc::new(AtomicBool::new(true));
    let cancelled_counter = Arc::new(AtomicUsize::new(1));
    let worker_cancelled_counter = Arc::clone(&cancelled_counter);
    let cancelled_job = async_runner
        .submit_encode_image_patches_with_hooks(
            valid_patches,
            16,
            16,
            Some(cancel_token),
            Some(Box::new(move |maybe_outcome| {
                assert!(maybe_outcome.is_none());
                worker_cancelled_counter.fetch_sub(1, Ordering::AcqRel);
            })),
        )
        .expect("submit pre-cancelled job");
    assert!(cancelled_job.wait().is_err());
    assert_eq!(cancelled_counter.load(Ordering::Acquire), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn should_prewarm_bucket_asynchronously_with_exit_hook_and_report_errors() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let (async_runner, _shape) = build_synthetic_async_vision_runner(temp_dir.path());
    assert!(!async_runner.is_worker_busy());
    assert_eq!(async_runner.loaded_bucket_count(), 0);

    // Positive: non-blocking cold prewarm loads bucket 256 and runs exit hook.
    let cold_loaded = Arc::new(AtomicBool::new(false));
    let cold_hook_flag = Arc::clone(&cold_loaded);
    async_runner
        .submit_load_bucket_with_hook(
            256,
            Some(Box::new(move |result| {
                assert!(matches!(result, Ok(true)));
                cold_hook_flag.store(true, Ordering::Release);
            })),
        )
        .expect("submit async bucket prewarm");

    let deadline = Instant::now() + Duration::from_secs(10);
    while !cold_loaded.load(Ordering::Acquire) || async_runner.is_worker_busy() {
        assert!(Instant::now() < deadline, "timed out waiting for prewarm");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(async_runner.loaded_bucket_count(), 1);
    assert!(async_runner.is_bucket_loaded(256));

    // Boundary: second async prewarm on an already-loaded bucket reports Ok(false).
    let warm_hit = Arc::new(AtomicBool::new(false));
    let warm_hook_flag = Arc::clone(&warm_hit);
    async_runner
        .submit_load_bucket_with_hook(
            256,
            Some(Box::new(move |result| {
                assert!(matches!(result, Ok(false)));
                warm_hook_flag.store(true, Ordering::Release);
            })),
        )
        .expect("submit warm bucket prewarm");
    while !warm_hit.load(Ordering::Acquire) || async_runner.is_worker_busy() {
        assert!(Instant::now() < deadline, "timed out waiting for warm hit");
        std::thread::sleep(Duration::from_millis(2));
    }

    // Negative: unknown bucket invokes exit hook with Err and clears busy state.
    let error_count = Arc::new(AtomicUsize::new(0));
    let error_hook_counter = Arc::clone(&error_count);
    async_runner
        .submit_load_bucket_with_hook(
            999,
            Some(Box::new(move |result| {
                assert!(result.is_err());
                error_hook_counter.fetch_add(1, Ordering::AcqRel);
            })),
        )
        .expect("submit invalid bucket prewarm");
    while error_count.load(Ordering::Acquire) == 0 || async_runner.is_worker_busy() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for error hook"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(async_runner.loaded_bucket_count(), 1);
}
