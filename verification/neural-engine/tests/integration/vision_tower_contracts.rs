//! Core ML contracts for the multifunction Qwen3.5 vision tower MIL document
//! and [`VisionEncoderRunner`]: verifies compilation and padding-mask
//! invariance across patch buckets.

use std::error::Error;

use neural_engine::core_ml::{CoreMlComputeUnits, compile_model_to};
use neural_engine::decoder_run::vision_encoder_runner::VisionEncoderRunner;
use neural_engine::decoder_run::vision_position_table::VisionPositionTable;
use neural_engine::documents::package_layout::write_named_ml_package;
use neural_engine::documents::vision_tower::{
    VisionTowerShape, VisionTowerVariant, vision_tower_multifunction_document,
};
use neural_engine::documents::vision_tower_weights::OwnedVisionTowerWeights;
use neural_engine::weights::half_precision::{f16_bits_slice_to_f32, f32_to_f16_bits};

fn synthetic_vision_shape() -> VisionTowerShape {
    VisionTowerShape {
        patch_input_channels: 16,
        hidden_channels: 32,
        head_count: 2,
        intermediate_channels: 64,
        spatial_merge_size: 2,
        output_channels: 48,
        layer_norm_epsilon: 1.0e-6,
        variant: VisionTowerVariant::Qwen3_5,
    }
}

#[test]
#[cfg_attr(
    not(target_os = "macos"),
    ignore = "needs Core ML, which only macOS has"
)]
fn should_compile_vision_tower_and_preserve_embeddings_under_bucket_padding()
-> Result<(), Box<dyn Error>> {
    let shape = synthetic_vision_shape();
    let owned = OwnedVisionTowerWeights::synthetic(shape, 2);
    let weights = owned.as_borrowed();
    let (_interfaces, contents) = vision_tower_multifunction_document(shape, &weights, &[16, 32])?;

    let directory = tempfile::tempdir()?;
    let package_path = write_named_ml_package(directory.path(), "vision_tower", &contents)?;
    let compiled_path = directory.path().join("vision_tower.mlmodelc");
    compile_model_to(&package_path, &compiled_path)?;

    let mut pos_values = Vec::with_capacity(4 * 4 * shape.hidden_channels);
    for entry_index in 0..(4 * 4 * shape.hidden_channels) {
        pos_values.push(f32_to_f16_bits(((entry_index % 23) as f32 - 11.0) * 0.02));
    }
    let pos_table = VisionPositionTable::new(4, shape.hidden_channels, pos_values)?;
    let pos_path = directory.path().join("vision_pos_embed.bin");
    pos_table.write_to_file(&pos_path)?;

    let mut exact_runner = VisionEncoderRunner::open(
        compiled_path.clone(),
        &pos_path,
        shape,
        vec![16],
        CoreMlComputeUnits::CpuOnly,
    )?;
    let mut padded_runner = VisionEncoderRunner::open(
        compiled_path,
        &pos_path,
        shape,
        vec![32],
        CoreMlComputeUnits::CpuOnly,
    )?;

    let mut patches = Vec::with_capacity(16 * shape.patch_input_channels);
    for element_index in 0..(16 * shape.patch_input_channels) {
        patches.push(((element_index % 17) as f32 - 8.0) * 0.1);
    }

    let exact_fp16 = exact_runner.encode_image_patches(&patches, 4, 4)?;
    let padded_fp16 = padded_runner.encode_image_patches(&patches, 4, 4)?;
    assert_eq!(exact_fp16.len(), 4 * shape.output_channels);
    assert_eq!(padded_fp16.len(), exact_fp16.len());

    let exact_f32 = f16_bits_slice_to_f32(&exact_fp16);
    let padded_f32 = f16_bits_slice_to_f32(&padded_fp16);
    let mut dot = 0.0_f64;
    let mut norm_exact = 0.0_f64;
    let mut norm_padded = 0.0_f64;
    let mut max_abs_diff = 0.0_f32;
    for (&lhs, &rhs) in exact_f32.iter().zip(&padded_f32) {
        assert!(lhs.is_finite() && rhs.is_finite());
        dot += f64::from(lhs) * f64::from(rhs);
        norm_exact += f64::from(lhs) * f64::from(lhs);
        norm_padded += f64::from(rhs) * f64::from(rhs);
        max_abs_diff = max_abs_diff.max((lhs - rhs).abs());
    }
    let cosine = dot / (norm_exact.sqrt() * norm_padded.sqrt());
    assert!(
        cosine > 0.9999 && max_abs_diff < 2.0e-2,
        "padded bucket diverged from exact bucket: cosine={cosine:.6}, max_abs_diff={max_abs_diff}"
    );
    Ok(())
}
