//! Unit tests and real-model Apple Silicon GPU-vs-ANE parity + A-B-A latency
//! verification for [`InklingAnePictureTower`].

use std::fs;
use std::io::Cursor;
use std::time::Instant;

use config::AstronomicalConfig;
use image::{ImageFormat, Rgb, RgbImage};
use mlx_bridge::MlxDtype;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::InklingAnePictureTower;
use crate::network::PackTensors;
use crate::pack::PackDescription;
use crate::vision::{Inkling2ImageProcessor, PictureTiling, VisionTower};

const OPTIQ_ANE_MODEL_ID: &str = "Inkling-2-Mini-OptiQ-4bit-MLX-ANE-vision-DFLASH2";
const REFERENCE_PICTURE: &[u8] = include_bytes!("../vision/fixtures/vision_reference_picture.png");
const GIGABYTE: usize = 1_073_741_824;

#[test]
fn should_return_none_when_ane_vision_sidecar_is_absent() {
    let directory =
        std::env::temp_dir().join(format!("inkling2-ane-absent-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).expect("create temp dir");
    assert!(InklingAnePictureTower::discover(&directory, MlxDtype::BFloat16).is_none());
    let _ = fs::remove_dir_all(&directory);
}

#[test]
fn should_return_none_when_ane_vision_manifest_is_corrupt() {
    let directory =
        std::env::temp_dir().join(format!("inkling2-ane-corrupt-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).expect("create temp dir");
    fs::write(
        directory.join("astronomical-ane-vision.json"),
        b"{ not valid json",
    )
    .expect("write corrupt manifest");
    assert!(InklingAnePictureTower::discover(&directory, MlxDtype::BFloat16).is_none());
    let _ = fs::remove_dir_all(&directory);
}

fn synthetic_png(width: u32, height: u32) -> Vec<u8> {
    let mut image = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 7 + y * 3) % 256) as u8;
            let g = ((x * 5 + y * 11 + 64) % 256) as u8;
            let b = ((x * 13 + y * 2 + 128) % 256) as u8;
            image.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    let mut png_bytes = Vec::new();
    image
        .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
        .expect("encode png");
    png_bytes
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> (f64, f32, usize) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut max_abs_diff = 0.0_f32;
    let mut non_finite = 0_usize;
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            non_finite += 1;
            continue;
        }
        dot += f64::from(x) * f64::from(y);
        norm_a += f64::from(x) * f64::from(x);
        norm_b += f64::from(y) * f64::from(y);
        max_abs_diff = max_abs_diff.max((x - y).abs());
    }
    let cosine = dot / (norm_a.sqrt() * norm_b.sqrt()).max(1e-12);
    (cosine, max_abs_diff, non_finite)
}

#[test]
#[ignore = "compares Inkling-2 ANE vision sidecar against GPU VisionTower on real Apple Silicon"]
#[file_serial]
fn should_match_gpu_vision_tower_on_ane_and_report_aba_latency() {
    let model_directory = AstronomicalConfig::load_from_development_location()
        .expect("config loads")
        .find_configured_model_directory_by_id(OPTIQ_ANE_MODEL_ID)
        .expect("model dirs readable")
        .unwrap_or_else(|| panic!("model {OPTIQ_ANE_MODEL_ID} not found"));

    let runtime =
        MlxRuntime::initialize(MlxMemoryLimits::new(16 * GIGABYTE, GIGABYTE).expect("limits"))
            .expect("mlx runtime");
    let description = PackDescription::read(&model_directory).expect("pack description");
    let tensors = PackTensors::open(&runtime, &model_directory).expect("pack tensors");
    let gpu_tower = VisionTower::load(&tensors, &description)
        .expect("gpu tower loads")
        .expect("pack has vision tower");
    let mut ane_tower =
        InklingAnePictureTower::discover(&model_directory, gpu_tower.output_dtype())
            .expect("pack must have validated astronomical-ane-vision.json sidecar");

    let processor = Inkling2ImageProcessor::new(PictureTiling {
        patch_edge_pixels: 20,
        merge_size: 2,
    });
    let medium_png = synthetic_png(640, 480);
    let large_png = synthetic_png(1280, 960);
    let test_cases: [(&str, &[u8]); 3] = [
        ("reference_small", REFERENCE_PICTURE),
        ("medium_640x480", &medium_png),
        ("large_1280x960", &large_png),
    ];

    for (label, png_bytes) in test_cases {
        let processed = processor
            .process_image_bytes(png_bytes)
            .expect("image processes");
        assert!(
            ane_tower.can_encode(&processed),
            "ANE tower must accept {label} ({} patches)",
            processed.pixel_values_row_count
        );

        // Warmup both paths once before A-B-A timing and parity check.
        let gpu_warm = gpu_tower
            .picture_rows(&runtime, &processed)
            .expect("gpu warm");
        runtime
            .evaluate_arrays(&[&gpu_warm])
            .expect("eval gpu warm");
        let ane_warm = ane_tower
            .encode_image(&runtime, &processed)
            .expect("ane warm");
        runtime
            .evaluate_arrays(&[&ane_warm])
            .expect("eval ane warm");

        let gpu_vec = runtime
            .astype(&gpu_warm, MlxDtype::Float32)
            .expect("widen gpu")
            .to_vec_f32()
            .expect("gpu to vec");
        let ane_vec = runtime
            .astype(&ane_warm, MlxDtype::Float32)
            .expect("widen ane")
            .to_vec_f32()
            .expect("ane to vec");
        let (cosine, max_abs_diff, non_finite) = cosine_similarity(&gpu_vec, &ane_vec);
        assert_eq!(non_finite, 0, "{label}: found non-finite outputs");

        // Interleaved A-B-A warm timing (3 GPU, 3 ANE).
        let mut gpu_ms = Vec::new();
        let mut ane_ms = Vec::new();
        for round in 0..3 {
            if round % 2 == 0 {
                let t0 = Instant::now();
                let out = gpu_tower.picture_rows(&runtime, &processed).expect("gpu");
                runtime.evaluate_arrays(&[&out]).expect("eval gpu");
                gpu_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);

                let t1 = Instant::now();
                let out = ane_tower.encode_image(&runtime, &processed).expect("ane");
                runtime.evaluate_arrays(&[&out]).expect("eval ane");
                ane_ms.push(t1.elapsed().as_secs_f64() * 1_000.0);
            } else {
                let t1 = Instant::now();
                let out = ane_tower.encode_image(&runtime, &processed).expect("ane");
                runtime.evaluate_arrays(&[&out]).expect("eval ane");
                ane_ms.push(t1.elapsed().as_secs_f64() * 1_000.0);

                let t0 = Instant::now();
                let out = gpu_tower.picture_rows(&runtime, &processed).expect("gpu");
                runtime.evaluate_arrays(&[&out]).expect("eval gpu");
                gpu_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
            }
        }
        gpu_ms.sort_by(f64::total_cmp);
        ane_ms.sort_by(f64::total_cmp);
        let gpu_med = gpu_ms[1];
        let ane_med = ane_ms[1];
        eprintln!(
            "[inkling2-ane-vision-parity] case={label} patches={} regions={} cosine={cosine:.6} max_abs_diff={max_abs_diff:.4} gpu_median_ms={gpu_med:.1} ane_median_ms={ane_med:.1} speedup={:.2}x",
            processed.pixel_values_row_count,
            processed.image_token_count_after_spatial_merge,
            gpu_med / ane_med
        );
        assert!(
            cosine >= 0.995,
            "{label}: expected ANE-vs-GPU vision cosine >= 0.995, got {cosine:.6} (max_abs_diff={max_abs_diff:.4})"
        );
    }

    let status = ane_tower.neural_engine_vision_status();
    assert_eq!(status.images_encoded_count, 12);
    ane_tower.release_loaded_buckets();
}
