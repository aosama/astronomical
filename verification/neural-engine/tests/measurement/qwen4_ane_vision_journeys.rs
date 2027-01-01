//! Hardware parity and latency verification for the hybrid Qwen4 27-layer
//! Apple Neural Engine Vision Transformer sidecar (issue #3660).
//!
//! Compares `QwenNeuralEngineVisionTower` (`CoreMlComputeUnits::CpuAndNeuralEngine`,
//! fail-closed `off_ane == 0`) directly against the MLX GPU BF16
//! `Qwen3_5VisionModel` on real checkpoint weights without loading the 33 GB
//! language model, across all five compiled patch buckets (`256`, `576`,
//! `1024`, `2304`, `4096`).

use std::error::Error;
use std::io::Cursor;
use std::time::Instant;

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use image::{ImageFormat, Rgb, RgbImage};
use mlx_bridge::{MlxCompiledElementwiseGraphs, MlxDtype};
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;
use qwen4_hybrid::{
    Qwen3_5ArtifactValidator, Qwen3_5ImageProcessor, Qwen3_5VisionEncoder, Qwen3_5VisionModel,
    QwenNeuralEngineVisionTower,
};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::serial;
use test_harness::test_run::TestRunContext;

const LOG_LABEL: &str = "qwen4-ane-vision";
const MINIMUM_VISION_COSINE: f64 = 0.99;

fn synthesize_textured_scene_png(width: u32, height: u32) -> Vec<u8> {
    let mut canvas = RgbImage::new(width, height);
    for row in 0..height {
        for col in 0..width {
            let u = col as f32 / width.max(1) as f32;
            let v = row as f32 / height.max(1) as f32;
            let wave = ((u * 23.0).sin() * (v * 17.0).cos() * 0.5 + 0.5) * 90.0;
            let checker = if ((col / 11) + (row / 13)) % 2 == 0 {
                28.0
            } else {
                0.0
            };
            let dx = u - 0.38;
            let dy = v - 0.45;
            let in_circle = dx * dx + dy * dy <= 0.065;
            let r = if in_circle {
                (195.0 + 55.0 * u).clamp(0.0, 255.0) as u8
            } else {
                (35.0 + 140.0 * u + wave * 0.4 + checker).clamp(0.0, 255.0) as u8
            };
            let g = if in_circle {
                (45.0 + 70.0 * v + checker).clamp(0.0, 255.0) as u8
            } else {
                (50.0 + 115.0 * v + wave * 0.7).clamp(0.0, 255.0) as u8
            };
            let b = if in_circle {
                (40.0 + 40.0 * (1.0 - u)).clamp(0.0, 255.0) as u8
            } else {
                (155.0 - 95.0 * u + wave * 0.5 + checker).clamp(0.0, 255.0) as u8
            };
            canvas.put_pixel(col, row, Rgb([r, g, b]));
        }
    }
    let mut png_bytes = Vec::new();
    canvas
        .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .expect("PNG encoding succeeds");
    png_bytes
}

#[test]
#[ignore = "real-hardware journey; run with `cargo test-neural-engine-journeys`"]
#[serial]
fn should_match_gpu_qwen4_vision_tower_across_buckets_on_ane() -> Result<(), Box<dyn Error>> {
    let context = TestRunContext::current();
    let gpu_model_dir = context.required_model_directory();
    let hybrid_ane_dir = context.required_reference_artifact_path();
    let astro_neural_engine_program_cache_dir = tempfile::tempdir()?;

    let limits = MlxMemoryLimits::new(8 * 1024 * 1024 * 1024, 2 * 1024 * 1024 * 1024)?;
    let runtime = MlxRuntime::initialize_or_adopt_active_limits(limits)?;
    let compiled_graphs = MlxCompiledElementwiseGraphs::new()?;

    let mut gpu_artifact = Qwen3_5ArtifactValidator::new().validate(&gpu_model_dir, 1_024)?;
    let gpu_vision = Qwen3_5VisionModel::load_from_sidecar(&runtime, &mut gpu_artifact)?
        .ok_or("source Qwen4 checkpoint has no separate GPU vision sidecar")?;

    let hybrid_artifact = Qwen3_5ArtifactValidator::new().validate(&hybrid_ane_dir, 1_024)?;
    let ane_sidecar = hybrid_artifact
        .ane_vision_sidecar()
        .cloned()
        .ok_or("hybrid artifact has no astronomical-ane-vision.json sidecar")?;
    let image_processor = Qwen3_5ImageProcessor::from_validated_artifact(&hybrid_artifact)
        .ok_or("hybrid artifact has no vision image processor")?;
    println!(
        "[{LOG_LABEL}] encoding={:?} tiling={:?} buckets={:?} max_pixels={}",
        ane_sidecar.manifest.weight_encoding,
        ane_sidecar.manifest.attention_tiling,
        ane_sidecar.manifest.patch_buckets,
        ane_sidecar.manifest.max_pixel_budget()
    );

    let mut ane_tower = QwenNeuralEngineVisionTower::new(
        ane_sidecar,
        Some(astro_neural_engine_program_cache_dir.path().to_path_buf()),
        MlxDtype::BFloat16,
    );
    let ane_tower_buckets: Vec<usize> = ane_tower
        .current_status()
        .patch_buckets
        .into_iter()
        .map(|bucket| bucket as usize)
        .collect();
    assert_eq!(ane_tower.loaded_bucket_count(), 0);
    assert_eq!(ane_tower.resident_payload_bytes(), 0);

    let geometries: [(u32, u32); 6] = [
        (256, 256),   // 256 patches -> bucket 256 (exact)
        (384, 384),   // 576 patches -> bucket 576 (exact)
        (512, 384),   // 768 patches -> bucket 1024 (padded)
        (768, 512),   // 1536 patches -> bucket 2304 (padded)
        (768, 768),   // 2304 patches -> bucket 2304 (exact)
        (1024, 1024), // 4096 patches -> bucket 4096 (exact)
    ];

    let mut minimum_cosine = f64::INFINITY;
    for &bucket in &ane_tower_buckets {
        assert_eq!(
            ane_tower.verify_bucket_placement(bucket)?,
            0,
            "ANE vision bucket {bucket} placed operations off the Neural Engine"
        );
    }
    for (width, height) in geometries {
        let cosine = verify_geometry_parity(
            &runtime,
            &compiled_graphs,
            &image_processor,
            &gpu_vision,
            &ane_tower,
            width,
            height,
        )?;
        minimum_cosine = minimum_cosine.min(cosine);
    }

    assert!(ane_tower.loaded_bucket_count() > 0);
    assert!(ane_tower.release_used_weights(&runtime)?);
    assert_eq!(ane_tower.loaded_bucket_count(), 0);
    assert_eq!(ane_tower.resident_payload_bytes(), 0);
    assert!(
        minimum_cosine >= MINIMUM_VISION_COSINE,
        "minimum ANE vision cosine {minimum_cosine:.6} fell below {MINIMUM_VISION_COSINE}"
    );
    Ok(())
}

struct GeometryMeasurement {
    patch_count: usize,
    merged_tokens: usize,
    gpu_ms: f64,
    ane_compute_ms: f64,
    ane_e2e_ms: f64,
    gpu_f32: Vec<f32>,
    ane_fp16_f32: Vec<f32>,
    ane_bf16_f32: Vec<f32>,
}

fn measure_gpu_and_ane_embeddings(
    runtime: &MlxRuntime,
    compiled_graphs: &MlxCompiledElementwiseGraphs,
    image_processor: &Qwen3_5ImageProcessor,
    gpu_vision: &Qwen3_5VisionModel,
    ane_tower: &QwenNeuralEngineVisionTower,
    width: u32,
    height: u32,
) -> Result<GeometryMeasurement, Box<dyn Error>> {
    let png_bytes = synthesize_textured_scene_png(width, height);
    let processed = image_processor.process_image_bytes(&png_bytes)?;
    let patch_count = processed.image_grid.height_patch_count as usize
        * processed.image_grid.width_patch_count as usize;

    let warmup_gpu = gpu_vision.encode_single_image(runtime, compiled_graphs, &processed, None)?;
    runtime.evaluate_arrays(&[&warmup_gpu])?;
    let warmup_ane = ane_tower.encode_single_image(runtime, compiled_graphs, &processed, None)?;
    runtime.evaluate_arrays(&[&warmup_ane])?;

    let gpu_started = Instant::now();
    let gpu_bf16 = gpu_vision.encode_single_image(runtime, compiled_graphs, &processed, None)?;
    runtime.evaluate_arrays(&[&gpu_bf16])?;
    let gpu_ms = gpu_started.elapsed().as_secs_f64() * 1_000.0;
    let gpu_f32 = runtime.astype(&gpu_bf16, MlxDtype::Float32)?.to_vec_f32()?;

    let ane_compute_started = Instant::now();
    let (ane_fp16_bits, merged_tokens, out_channels) =
        ane_tower.encode_image_to_fp16_bits(&processed)?;
    let ane_compute_ms = ane_compute_started.elapsed().as_secs_f64() * 1_000.0;
    let ane_fp16_f32 = f16_bits_slice_to_f32(&ane_fp16_bits);

    let ane_e2e_started = Instant::now();
    let ane_bf16 = ane_tower.encode_single_image(runtime, compiled_graphs, &processed, None)?;
    runtime.evaluate_arrays(&[&ane_bf16])?;
    let ane_e2e_ms = ane_e2e_started.elapsed().as_secs_f64() * 1_000.0;
    let ane_bf16_f32 = runtime.astype(&ane_bf16, MlxDtype::Float32)?.to_vec_f32()?;

    assert_eq!(
        merged_tokens,
        processed.image_token_count_after_spatial_merge
    );
    assert_eq!(
        ane_bf16.shape(),
        &[merged_tokens as i32, out_channels as i32]
    );
    assert_eq!(ane_bf16.dtype(), MlxDtype::BFloat16);

    Ok(GeometryMeasurement {
        patch_count,
        merged_tokens,
        gpu_ms,
        ane_compute_ms,
        ane_e2e_ms,
        gpu_f32,
        ane_fp16_f32,
        ane_bf16_f32,
    })
}

fn verify_geometry_parity(
    runtime: &MlxRuntime,
    compiled_graphs: &MlxCompiledElementwiseGraphs,
    image_processor: &Qwen3_5ImageProcessor,
    gpu_vision: &Qwen3_5VisionModel,
    ane_tower: &QwenNeuralEngineVisionTower,
    width: u32,
    height: u32,
) -> Result<f64, Box<dyn Error>> {
    let measurement = measure_gpu_and_ane_embeddings(
        runtime,
        compiled_graphs,
        image_processor,
        gpu_vision,
        ane_tower,
        width,
        height,
    )?;
    let non_finite = measurement
        .ane_bf16_f32
        .iter()
        .filter(|value| !value.is_finite())
        .count();
    assert_eq!(
        non_finite, 0,
        "ANE vision output contained non-finite values"
    );
    let comparison_fp16 = compare_values(&measurement.gpu_f32, &measurement.ane_fp16_f32)?;
    let comparison_bf16 = compare_values(&measurement.gpu_f32, &measurement.ane_bf16_f32)?;
    println!(
        "[{LOG_LABEL}] geometry={width}x{height} patches={} tokens={} gpu_ms={:.1} ane_compute_ms={:.1} ane_e2e_ms={:.1} ratio={:.2}x cos_fp16={:.6} cos_bf16={:.6} max_abs={:.4} non_finite={non_finite}",
        measurement.patch_count,
        measurement.merged_tokens,
        measurement.gpu_ms,
        measurement.ane_compute_ms,
        measurement.ane_e2e_ms,
        measurement.ane_e2e_ms / measurement.gpu_ms.max(0.001),
        comparison_fp16.cosine_similarity,
        comparison_bf16.cosine_similarity,
        comparison_bf16.maximum_absolute_error,
    );
    Ok(comparison_bf16.cosine_similarity)
}
