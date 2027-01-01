use std::fs;

use engine_core::inference_engine::{LoadProgressKind, LoadProgressReporter};
use ipc_protocol::NeuralEngineVisionState;
use mlx_bridge::{MlxCompiledElementwiseGraphs, MlxDtype};
use neural_engine::{
    decoder_run::vision_position_table::VisionPositionTable,
    documents::{
        package_layout::write_named_ml_package,
        vision_tower::{VisionTowerShape, vision_tower_multifunction_document},
        vision_tower_weights::OwnedVisionTowerWeights,
    },
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::{QwenNeuralEngineVisionTower, QwenVisionTowerBackend};
use crate::qwen3_5_core::artifacts::{
    QWEN_ANE_VISION_FORMAT_VERSION, QWEN_ANE_VISION_MANIFEST_FILE_NAME,
    QwenAneVisionAttentionTiling, QwenAneVisionManifest, QwenAneVisionWeightEncoding,
};
use crate::qwen3_5_core::vision::{ImageGrid, ProcessedImage, Qwen3_5VisionEncoder};

fn create_synthetic_ane_vision_sidecar(
    directory: &std::path::Path,
    patch_buckets: &[usize],
) -> crate::qwen3_5_core::artifacts::ValidatedQwenAneVisionSidecar {
    let shape = VisionTowerShape::new(256, 256, 8, 256, 2, 256, 1.0e-6);
    let owned_weights = OwnedVisionTowerWeights::synthetic(shape, 1);
    let (_, package_contents) =
        vision_tower_multifunction_document(shape, &owned_weights.as_borrowed(), patch_buckets)
            .expect("build synthetic vision MIL");
    write_named_ml_package(directory, "vision_tower", &package_contents)
        .expect("write vision_tower.mlpackage");
    VisionPositionTable::new(4, shape.hidden_channels, vec![0_u16; 16 * 256])
        .expect("pos table")
        .write_to_file(&directory.join("vision_pos_embed.bin"))
        .expect("write pos_embed");

    let manifest = QwenAneVisionManifest {
        format_version: QWEN_ANE_VISION_FORMAT_VERSION,
        source_revision: "synthetic-rev".to_owned(),
        vision_package_file: "vision_tower.mlpackage".to_owned(),
        compiled_vision_tower_file: None,
        pos_embed_file: "vision_pos_embed.bin".to_owned(),
        depth: 1,
        hidden_channels: 256,
        head_count: 8,
        logical_intermediate_channels: 256,
        padded_intermediate_channels: 256,
        output_channels: 256,
        layer_norm_epsilon: 1.0e-6,
        position_embedding_grid_side: 4,
        patch_size: 4,
        temporal_patch_size: 1,
        spatial_merge_size: 2,
        in_channels: 16,
        patch_buckets: patch_buckets.to_vec(),
        weight_encoding: QwenAneVisionWeightEncoding::Fp16,
        attention_tiling: QwenAneVisionAttentionTiling::QueryTiled,
        contraction_part_width: 2_048,
        content_sha256: "deadbeef".to_owned(),
    };
    fs::write(
        directory.join(QWEN_ANE_VISION_MANIFEST_FILE_NAME),
        serde_json::to_vec_pretty(&manifest).expect("serialize manifest"),
    )
    .expect("write manifest");

    QwenAneVisionManifest::read_optional_from_directory(directory)
        .expect("read manifest")
        .expect("sidecar present")
}

#[test]
#[file_serial]
fn should_keep_zero_loaded_buckets_until_first_image_and_release_after_request() {
    let model_dir = tempfile::tempdir().expect("model tempdir");
    let astro_neural_engine_program_cache_dir =
        tempfile::tempdir().expect("astro_neural_engine_program_cache tempdir");
    let sidecar = create_synthetic_ane_vision_sidecar(model_dir.path(), &[256]);
    let tower = QwenNeuralEngineVisionTower::new(
        sidecar,
        Some(astro_neural_engine_program_cache_dir.path().to_path_buf()),
        MlxDtype::BFloat16,
    );

    assert_eq!(tower.loaded_bucket_count(), 0);
    assert_eq!(tower.resident_payload_bytes(), 0);
    assert!(tower.tower_payload_bytes() > 0);

    // Reject an image larger than the maximum compiled bucket before loading Core ML.
    let oversized_image = ProcessedImage {
        encoded_image_sha256: [1_u8; 32],
        pixel_values: vec![0.0_f32; 576 * 256],
        pixel_values_row_count: 576,
        pixel_values_column_count: 256,
        image_grid: ImageGrid {
            temporal_patch_count: 1,
            height_patch_count: 24,
            width_patch_count: 24,
        },
        resized_height_pixels: 96,
        resized_width_pixels: 96,
        image_token_count_after_spatial_merge: 144,
    };
    assert!(tower.encode_image_to_fp16_bits(&oversized_image).is_err());
    assert_eq!(tower.loaded_bucket_count(), 0);

    // Valid image compiles portable .mlpackage -> astro_neural_engine_program_cache,
    // verifies off_ane == 0, encodes on ANE, and converts once to BFloat16 MlxArray.
    let valid_image = ProcessedImage {
        encoded_image_sha256: [2_u8; 32],
        pixel_values: vec![0.05_f32; 256 * 256],
        pixel_values_row_count: 256,
        pixel_values_column_count: 256,
        image_grid: ImageGrid {
            temporal_patch_count: 1,
            height_patch_count: 16,
            width_patch_count: 16,
        },
        resized_height_pixels: 64,
        resized_width_pixels: 64,
        image_token_count_after_spatial_merge: 64,
    };
    let limits =
        MlxMemoryLimits::new(2 * 1024 * 1024 * 1024, 512 * 1024 * 1024).expect("valid limits");
    let runtime = MlxRuntime::initialize_or_adopt_active_limits(limits).expect("mlx runtime");
    let compiled_graphs = MlxCompiledElementwiseGraphs::new().expect("compiled graphs");
    let mut backend = QwenVisionTowerBackend::NeuralEngine(Box::new(tower));
    let initial_status = backend
        .as_encoder()
        .neural_engine_vision_status()
        .expect("ANE vision status present at load");
    assert_eq!(initial_status.state, NeuralEngineVisionState::Ready);
    assert_eq!(initial_status.layer_count, 1);
    assert_eq!(initial_status.weight_encoding, "fp16");
    assert_eq!(initial_status.patch_buckets, vec![256]);
    assert_eq!(initial_status.loaded_bucket_count, 0);
    assert_eq!(initial_status.images_encoded_count, 0);

    let (progress_reporter, mut progress_receiver) = LoadProgressReporter::channel();
    let embeddings = backend
        .as_encoder()
        .encode_single_image(
            &runtime,
            &compiled_graphs,
            &valid_image,
            Some(&progress_reporter),
        )
        .expect("ANE vision encode succeeds");
    runtime
        .evaluate_arrays(&[&embeddings])
        .expect("evaluate embeddings");

    let mut observed_states = Vec::new();
    while let Ok(update) = progress_receiver.try_recv() {
        if let LoadProgressKind::NeuralEngineVision(status) = update.kind {
            observed_states.push((
                status.state,
                status.active_bucket_patches,
                status.images_encoded_count,
            ));
        }
    }
    assert_eq!(
        observed_states,
        vec![
            (NeuralEngineVisionState::Compiling, Some(256), 0),
            (NeuralEngineVisionState::Encoding, Some(256), 0),
            (NeuralEngineVisionState::Ready, None, 1),
        ]
    );
    let encoded_status = backend
        .as_encoder()
        .neural_engine_vision_status()
        .expect("ANE vision status after encode");
    assert_eq!(encoded_status.images_encoded_count, 1);
    assert_eq!(encoded_status.visual_tokens_encoded_count, 64);
    assert_eq!(encoded_status.last_bucket_patches, Some(256));
    assert_eq!(encoded_status.last_visual_token_count, Some(64));
    assert!(encoded_status.last_encode_ms.is_some());
    assert_eq!(encoded_status.loaded_bucket_count, 1);

    assert_eq!(embeddings.shape(), &[64, 256]);
    assert_eq!(embeddings.dtype(), MlxDtype::BFloat16);
    // ANE vision buckets hold 0 bytes in MLX GPU memory even while resident.
    assert_eq!(backend.resident_payload_bytes(), 0);

    // Warm second encode on the already-loaded bucket skips `Compiling` and
    // transitions directly `Encoding -> Ready`.
    let (warm_reporter, mut warm_receiver) = LoadProgressReporter::channel();
    let warm_embeddings = backend
        .as_encoder()
        .encode_single_image(
            &runtime,
            &compiled_graphs,
            &valid_image,
            Some(&warm_reporter),
        )
        .expect("warm ANE vision encode succeeds");
    runtime
        .evaluate_arrays(&[&warm_embeddings])
        .expect("evaluate warm embeddings");
    let mut warm_states = Vec::new();
    while let Ok(update) = warm_receiver.try_recv() {
        if let LoadProgressKind::NeuralEngineVision(status) = update.kind {
            warm_states.push((
                status.state,
                status.active_bucket_patches,
                status.images_encoded_count,
            ));
        }
    }
    assert_eq!(
        warm_states,
        vec![
            (NeuralEngineVisionState::Encoding, Some(256), 1),
            (NeuralEngineVisionState::Ready, None, 2),
        ]
    );

    assert!(
        backend
            .release_used_weights(&runtime)
            .expect("release buckets"),
        "releasing active bucket handles should return true"
    );
    assert_eq!(backend.resident_payload_bytes(), 0);
    let released_status = backend
        .as_encoder()
        .neural_engine_vision_status()
        .expect("ANE vision status after release");
    assert_eq!(released_status.loaded_bucket_count, 0);
    assert_eq!(released_status.images_encoded_count, 2);
    assert!(
        !backend
            .release_used_weights(&runtime)
            .expect("second release is a no-op")
    );

    // A fresh tower pointing at the same astro_neural_engine_program_cache
    // reuses the compiled vision_tower.mlmodelc while still reporting
    // `Compiling` during unloaded-bucket `MLModel.load_function`.
    let reloaded_sidecar = QwenAneVisionManifest::read_optional_from_directory(model_dir.path())
        .expect("read manifest")
        .expect("sidecar present");
    let reloaded_tower = QwenNeuralEngineVisionTower::new(
        reloaded_sidecar,
        Some(astro_neural_engine_program_cache_dir.path().to_path_buf()),
        MlxDtype::BFloat16,
    );
    let (reload_reporter, mut reload_receiver) = LoadProgressReporter::channel();
    let reloaded_embeddings = reloaded_tower
        .encode_single_image(
            &runtime,
            &compiled_graphs,
            &valid_image,
            Some(&reload_reporter),
        )
        .expect("warm cached ANE vision encode succeeds");
    runtime
        .evaluate_arrays(&[&reloaded_embeddings])
        .expect("evaluate reloaded embeddings");
    let mut reload_states = Vec::new();
    while let Ok(update) = reload_receiver.try_recv() {
        if let LoadProgressKind::NeuralEngineVision(status) = update.kind {
            reload_states.push((status.state, status.active_bucket_patches));
        }
    }
    assert_eq!(
        reload_states,
        vec![
            (NeuralEngineVisionState::Compiling, Some(256)),
            (NeuralEngineVisionState::Encoding, Some(256)),
            (NeuralEngineVisionState::Ready, None),
        ]
    );
    assert_eq!(reloaded_embeddings.shape(), &[64, 256]);
    assert_eq!(reloaded_embeddings.dtype(), MlxDtype::BFloat16);
    let off_ane = reloaded_tower
        .verify_bucket_placement(256)
        .expect("placement verification succeeds");
    // Virtualized macOS CI runners expose Core ML CPU execution without an
    // Apple Neural Engine; still verify placement reporting succeeds there
    // while strictly asserting zero off-ANE ops whenever ANE hardware exists.
    if neural_engine::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
        assert_eq!(off_ane, 0);
    }

    // Async background encode path (#3689): acquires `vision_in_flight_count`,
    // matches synchronous embeddings bit-for-bit, and releases the counter on
    // both `finish()` and early `drop()`.
    let in_flight_counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut async_tower = reloaded_tower;
    async_tower.set_vision_in_flight_counter(std::sync::Arc::clone(&in_flight_counter));
    assert!(async_tower.supports_async_background_encode());
    assert_eq!(
        in_flight_counter.load(std::sync::atomic::Ordering::Acquire),
        0
    );

    let pending_job = async_tower
        .submit_single_image_background(&valid_image, None)
        .expect("submit background ANE vision encode");
    // #3793 & #3794: Wait for the background worker to finish `predict()`
    // BEFORE calling `.finish()`, and verify that `vision_in_flight_count`
    // already returned to `0` on the worker thread and live telemetry already
    // transitioned to `Ready` with incremented `images_encoded_count`.
    let wait_deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !pending_job.is_ready() {
        assert!(
            std::time::Instant::now() < wait_deadline,
            "timed out waiting for background ANE vision encode"
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(
        in_flight_counter.load(std::sync::atomic::Ordering::Acquire),
        0,
        "worker thread must release VisionInFlightPauseGuard before finish() runs"
    );
    let polled_live = async_tower
        .poll_changed_live_status()
        .expect("live vision status changed when background encode completed");
    assert_eq!(
        polled_live.state,
        ipc_protocol::NeuralEngineVisionState::Ready
    );
    assert!(polled_live.images_encoded_count >= 1);
    assert!(async_tower.poll_changed_live_status().is_none());

    let async_embeddings = pending_job
        .finish(&runtime, None)
        .expect("background ANE vision encode succeeds");
    assert_eq!(
        in_flight_counter.load(std::sync::atomic::Ordering::Acquire),
        0
    );
    runtime
        .evaluate_arrays(&[&async_embeddings])
        .expect("evaluate async embeddings");
    assert_eq!(async_embeddings.shape(), reloaded_embeddings.shape());
    assert_eq!(async_embeddings.dtype(), reloaded_embeddings.dtype());
    let sync_values = runtime
        .astype(&reloaded_embeddings, MlxDtype::Float32)
        .expect("cast sync")
        .to_vec_f32()
        .expect("read sync");
    let async_values = runtime
        .astype(&async_embeddings, MlxDtype::Float32)
        .expect("cast async")
        .to_vec_f32()
        .expect("read async");
    assert_eq!(async_values, sync_values);

    let dropped_job = async_tower
        .submit_single_image_background(&valid_image, None)
        .expect("submit background encode to drop");
    drop(dropped_job);
    assert_eq!(
        in_flight_counter.load(std::sync::atomic::Ordering::Acquire),
        0
    );

    // #3794 regression contract: after `start_generation` drops its
    // `LoadProgressReceiver`, calling `finish(Some(&closed_reporter))` must NOT
    // poison `last_emitted_status`, so `poll_changed_live_status()` still
    // delivers the settled `Ready` status to the daemon.
    let (closed_reporter, dropped_receiver) = LoadProgressReporter::channel();
    let (live_startup_reporter, _open_receiver) = LoadProgressReporter::channel();
    let post_start_job = async_tower
        .submit_single_image_background(&valid_image, Some(&live_startup_reporter))
        .expect("submit pipelined background job during start_generation");
    drop(dropped_receiver);
    let _ = post_start_job
        .finish(&runtime, Some(&closed_reporter))
        .expect("finish pipelined job after start_generation closed receiver");
    let settled_after_closed_reporter = async_tower
        .poll_changed_live_status()
        .expect("poll_changed_live_status must emit settled Ready status after closed reporter");
    assert_eq!(
        settled_after_closed_reporter.state,
        ipc_protocol::NeuralEngineVisionState::Ready
    );
    assert_eq!(settled_after_closed_reporter.active_bucket_patches, None);
}

#[test]
#[file_serial]
fn should_prewarm_unloaded_vision_buckets_non_blocking_and_respect_memory_ceiling_suppression() {
    use engine_core::inference_engine::NeuralEngineVisionPrewarmStep;
    use std::time::{Duration, Instant};

    let model_dir = tempfile::tempdir().expect("model tempdir");
    let cache_dir = tempfile::tempdir().expect("program cache tempdir");
    let sidecar = create_synthetic_ane_vision_sidecar(model_dir.path(), &[256]);
    let tower = QwenNeuralEngineVisionTower::new(
        sidecar,
        Some(cache_dir.path().to_path_buf()),
        MlxDtype::BFloat16,
    );

    // Boundary: Tier-1 memory-ceiling suppression stops idle prewarming before
    // compiling or loading any bucket.
    tower.suppress_idle_prewarm_for_memory_ceiling();
    assert!(matches!(
        tower.advance_idle_bucket_prewarm(),
        NeuralEngineVisionPrewarmStep::Complete { .. }
    ));
    assert_eq!(tower.loaded_bucket_count(), 0);

    // Positive: re-enabling after ceiling raise compiles off-thread and loads
    // bucket 256 asynchronously without blocking the caller thread.
    tower.resume_idle_prewarm_after_memory_ceiling_raise();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut saw_compiling_status = false;
    let final_status = loop {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for idle ANE vision prewarming"
        );
        match tower.advance_idle_bucket_prewarm() {
            NeuralEngineVisionPrewarmStep::InProgress { status_update } => {
                if let Some(status) = status_update
                    && status.state == NeuralEngineVisionState::Compiling
                {
                    saw_compiling_status = true;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            NeuralEngineVisionPrewarmStep::Complete { status_update } => break status_update,
        }
    };
    assert!(saw_compiling_status);
    assert_eq!(tower.loaded_bucket_count(), 1);
    let ready = final_status.expect("final Ready status emitted on completion");
    assert_eq!(ready.state, NeuralEngineVisionState::Ready);
    assert_eq!(ready.loaded_bucket_count, 1);
    assert_eq!(ready.active_bucket_patches, None);
}

#[test]
#[file_serial]
fn should_fail_closed_without_spinning_when_idle_vision_prewarm_package_is_missing() {
    use engine_core::inference_engine::NeuralEngineVisionPrewarmStep;
    use std::time::{Duration, Instant};

    let model_dir = tempfile::tempdir().expect("model tempdir");
    let cache_dir = tempfile::tempdir().expect("program cache tempdir");
    let sidecar = create_synthetic_ane_vision_sidecar(model_dir.path(), &[256]);
    // Corrupt the source package after validation so background compile fails.
    fs::remove_dir_all(model_dir.path().join("vision_tower.mlpackage"))
        .expect("remove source mlpackage");
    let tower = QwenNeuralEngineVisionTower::new(
        sidecar,
        Some(cache_dir.path().to_path_buf()),
        MlxDtype::BFloat16,
    );

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        assert!(Instant::now() < deadline, "prewarm should fail closed");
        match tower.advance_idle_bucket_prewarm() {
            NeuralEngineVisionPrewarmStep::InProgress { .. } => {
                std::thread::sleep(Duration::from_millis(10));
            }
            NeuralEngineVisionPrewarmStep::Complete { .. } => break,
        }
    }
    // Subsequent calls stay Complete without respawning a failing compiler.
    assert_eq!(
        tower.advance_idle_bucket_prewarm(),
        NeuralEngineVisionPrewarmStep::DONE
    );
    assert_eq!(tower.loaded_bucket_count(), 0);
}
