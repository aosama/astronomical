use super::{
    DEFAULT_VISION_CONTRACTION_PART_WIDTH, VisionProjectionEncoding, VisionTowerBuildOptions,
    equal_contraction_part_count,
};
use crate::documents::vision_tower::{
    VisionTowerError, VisionTowerShape, vision_tower_multifunction_document_with_options,
};
use crate::documents::vision_tower_attention::{
    VisionAttentionTiling, adaptive_sram_query_tile_size,
};
use crate::documents::vision_tower_weights::{
    OwnedVisionTowerWeights, align_intermediate_channels_to_multiple_of_64,
};

fn small_qwen4_like_shape(intermediate_channels: usize) -> VisionTowerShape {
    VisionTowerShape {
        patch_input_channels: 16,
        hidden_channels: 32,
        head_count: 4,
        intermediate_channels,
        spatial_merge_size: 2,
        output_channels: 32,
        layer_norm_epsilon: 1.0e-6,
    }
}

#[test]
fn should_reject_zero_contraction_part_width() {
    let shape = small_qwen4_like_shape(64);
    let weights = OwnedVisionTowerWeights::synthetic(shape, 1);
    let options = VisionTowerBuildOptions {
        contraction_part_width: 0,
        ..VisionTowerBuildOptions::default()
    };

    let outcome = vision_tower_multifunction_document_with_options(
        shape,
        &weights.as_borrowed(),
        &[16],
        options,
    );
    assert!(matches!(
        outcome,
        Err(VisionTowerError::InvalidShape { .. })
    ));
}

#[test]
fn should_choose_64_aligned_equal_contraction_parts_for_qwen4_vit_widths() {
    // Qwen4 ViT widths: 1152 and 1536 fit unsplit; 4352 = 4 * 1088; 4608 = 3 * 1536.
    assert_eq!(equal_contraction_part_count(1_152, 2_048), 1);
    assert_eq!(equal_contraction_part_count(1_536, 2_048), 1);
    assert_eq!(equal_contraction_part_count(4_352, 2_048), 4);
    assert_eq!(equal_contraction_part_count(4_608, 2_048), 3);
    assert_eq!(4_352 / equal_contraction_part_count(4_352, 2_048), 1_088);
    assert_eq!(4_608 / equal_contraction_part_count(4_608, 2_048), 1_536);
}

#[test]
fn should_pad_unaligned_intermediate_channels_to_multiple_of_64_with_exact_zero_rows() {
    let unaligned_shape = small_qwen4_like_shape(80);
    let unaligned_weights = OwnedVisionTowerWeights::synthetic(unaligned_shape, 2);

    let (aligned_shape, aligned_weights) =
        align_intermediate_channels_to_multiple_of_64(unaligned_shape, &unaligned_weights)
            .expect("padding succeeds");

    assert_eq!(aligned_shape.intermediate_channels, 128);
    for (source_block, padded_block) in unaligned_weights
        .blocks
        .iter()
        .zip(aligned_weights.blocks.iter())
    {
        assert_eq!(
            padded_block.mlp_fc1.weight_fp16.len(),
            128 * unaligned_shape.hidden_channels
        );
        assert_eq!(padded_block.mlp_fc1.bias_fp16.len(), 128);
        assert!(
            padded_block.mlp_fc1.weight_fp16[80 * unaligned_shape.hidden_channels..]
                .iter()
                .all(|&bits| bits == 0)
        );
        assert!(
            padded_block.mlp_fc1.bias_fp16[80..]
                .iter()
                .all(|&bits| bits == 0)
        );

        assert_eq!(
            padded_block.mlp_fc2.weight_fp16.len(),
            unaligned_shape.hidden_channels * 128
        );
        for row_index in 0..unaligned_shape.hidden_channels {
            let source_row =
                &source_block.mlp_fc2.weight_fp16[row_index * 80..(row_index + 1) * 80];
            let padded_row =
                &padded_block.mlp_fc2.weight_fp16[row_index * 128..(row_index + 1) * 128];
            assert_eq!(&padded_row[..80], source_row);
            assert!(padded_row[80..].iter().all(|&bits| bits == 0));
        }
        assert_eq!(
            padded_block.mlp_fc2.bias_fp16,
            source_block.mlp_fc2.bias_fp16
        );
    }
}

#[test]
fn should_leave_already_64_aligned_intermediate_channels_unchanged() {
    let aligned_shape = small_qwen4_like_shape(64);
    let weights = OwnedVisionTowerWeights::synthetic(aligned_shape, 1);

    let (result_shape, result_weights) =
        align_intermediate_channels_to_multiple_of_64(aligned_shape, &weights)
            .expect("aligned shape stays unchanged");

    assert_eq!(result_shape, aligned_shape);
    assert_eq!(
        result_weights.blocks[0].mlp_fc1.weight_fp16,
        weights.blocks[0].mlp_fc1.weight_fp16
    );
}

fn vision_blob_len(
    shape: VisionTowerShape,
    weights: &OwnedVisionTowerWeights,
    buckets: &[usize],
    projection_encoding: VisionProjectionEncoding,
    contraction_part_width: usize,
) -> usize {
    vision_tower_multifunction_document_with_options(
        shape,
        &weights.as_borrowed(),
        buckets,
        VisionTowerBuildOptions {
            projection_encoding,
            contraction_part_width,
            attention_tiling: VisionAttentionTiling::AdaptiveSramTiled,
        },
    )
    .expect("vision multifunction package")
    .1
    .weight_blob_file
    .len()
}

#[test]
fn should_shrink_weight_blob_with_dynamic_w8a8_and_deduplicate_across_buckets() {
    let shape = small_qwen4_like_shape(128);
    let weights = OwnedVisionTowerWeights::synthetic(shape, 2);

    let fp16_bytes = vision_blob_len(
        shape,
        &weights,
        &[16, 32],
        VisionProjectionEncoding::DenseFp16,
        DEFAULT_VISION_CONTRACTION_PART_WIDTH,
    );
    let w8_single_bytes = vision_blob_len(
        shape,
        &weights,
        &[16],
        VisionProjectionEncoding::DynamicW8A8,
        64,
    );
    let w8_multi_bytes = vision_blob_len(
        shape,
        &weights,
        &[16, 32],
        VisionProjectionEncoding::DynamicW8A8,
        64,
    );

    assert_eq!(
        w8_single_bytes, w8_multi_bytes,
        "DynamicW8A8 weight blobs must deduplicate across patch buckets"
    );
    assert!(
        w8_multi_bytes < fp16_bytes,
        "DynamicW8A8 weight blob ({w8_multi_bytes}) must be smaller than dense fp16 ({fp16_bytes})"
    );
}

#[test]
fn should_shrink_weight_blob_with_lut4_and_mixed_precision_and_deduplicate_across_buckets() {
    let shape = small_qwen4_like_shape(128);
    let weights = OwnedVisionTowerWeights::synthetic(shape, 2);

    let fp16_bytes = vision_blob_len(
        shape,
        &weights,
        &[16, 32],
        VisionProjectionEncoding::DenseFp16,
        DEFAULT_VISION_CONTRACTION_PART_WIDTH,
    );
    let lut4_single_bytes = vision_blob_len(
        shape,
        &weights,
        &[16],
        VisionProjectionEncoding::lut4_default(),
        64,
    );
    let lut4_multi_bytes = vision_blob_len(
        shape,
        &weights,
        &[16, 32],
        VisionProjectionEncoding::lut4_default(),
        64,
    );
    let mixed_lut4_bytes = vision_blob_len(
        shape,
        &weights,
        &[16, 32],
        VisionProjectionEncoding::fp16_attention_lut4_mlp_default(),
        64,
    );

    assert_eq!(lut4_single_bytes, lut4_multi_bytes);
    assert!(lut4_multi_bytes < mixed_lut4_bytes);
    assert!(mixed_lut4_bytes < fp16_bytes);
}

#[test]
fn should_bound_adaptive_sram_query_tile_sizes_for_qwen4_16_head_buckets() {
    assert_eq!(adaptive_sram_query_tile_size(16, 256), None);
    assert_eq!(adaptive_sram_query_tile_size(16, 576), None);
    assert_eq!(adaptive_sram_query_tile_size(16, 1_024), None);
    assert_eq!(adaptive_sram_query_tile_size(16, 2_048), Some(256));
    assert_eq!(adaptive_sram_query_tile_size(16, 2_304), Some(192));
    assert_eq!(adaptive_sram_query_tile_size(16, 4_096), Some(128));
}

#[cfg(target_os = "macos")]
mod macos_hardware_contracts {
    use super::*;
    use crate::documents::vision_tower::tests::macos_hardware_contracts::run_vision_tower_with_options;
    use crate::documents::vision_tower_weights::OwnedVisionAffine;
    use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

    fn rescale_affine(affine: &mut OwnedVisionAffine, factor: f32) {
        for bits in &mut affine.weight_fp16 {
            *bits = f32_to_f16_bits(f16_bits_to_f32(*bits) * factor);
        }
    }

    /// Scales synthetic weights down to realistic ViT initialization variance
    /// (~0.02 std) so wide hidden dimensions stay well-conditioned across blocks.
    fn well_conditioned_synthetic_weights(
        shape: VisionTowerShape,
        block_count: usize,
    ) -> OwnedVisionTowerWeights {
        let mut weights = OwnedVisionTowerWeights::synthetic(shape, block_count);
        rescale_affine(&mut weights.patch_embed, 0.25);
        for block in &mut weights.blocks {
            rescale_affine(&mut block.qkv, 0.2);
            rescale_affine(&mut block.attn_proj, 0.2);
            rescale_affine(&mut block.mlp_fc1, 0.2);
            rescale_affine(&mut block.mlp_fc2, 0.2);
        }
        rescale_affine(&mut weights.merger_fc1, 0.2);
        rescale_affine(&mut weights.merger_fc2, 0.2);
        weights
    }

    fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
        let mut dot = 0.0_f64;
        let mut norm_l = 0.0_f64;
        let mut norm_r = 0.0_f64;
        for (&a, &b) in left.iter().zip(right.iter()) {
            dot += f64::from(a) * f64::from(b);
            norm_l += f64::from(a) * f64::from(a);
            norm_r += f64::from(b) * f64::from(b);
        }
        dot / (norm_l.sqrt() * norm_r.sqrt())
    }

    #[test]
    fn should_match_dense_fp16_with_padded_intermediate_split_contraction_and_dynamic_w8a8_on_ane()
    {
        let unaligned_shape = VisionTowerShape::new(256, 256, 8, 528, 2, 256, 1.0e-6);
        let unaligned_weights = well_conditioned_synthetic_weights(unaligned_shape, 2);
        let (aligned_shape, aligned_weights) =
            align_intermediate_channels_to_multiple_of_64(unaligned_shape, &unaligned_weights)
                .expect("align intermediate");
        assert_eq!(aligned_shape.intermediate_channels, 576);

        let (ref_output, ref_off_ane) = run_vision_tower_with_options(
            unaligned_shape,
            &unaligned_weights,
            256,
            VisionTowerBuildOptions {
                projection_encoding: VisionProjectionEncoding::DenseFp16,
                contraction_part_width: 4096,
                attention_tiling: VisionAttentionTiling::Untiled,
            },
        );
        let (padded_split_fp16, padded_off_ane) = run_vision_tower_with_options(
            aligned_shape,
            &aligned_weights,
            256,
            VisionTowerBuildOptions {
                projection_encoding: VisionProjectionEncoding::DenseFp16,
                contraction_part_width: 256,
                attention_tiling: VisionAttentionTiling::QueryTiled {
                    minimum_patch_count: 64,
                    query_tile_size: 64,
                },
            },
        );
        let (dyn_w8_output, w8_off_ane) = run_vision_tower_with_options(
            aligned_shape,
            &aligned_weights,
            256,
            VisionTowerBuildOptions {
                projection_encoding: VisionProjectionEncoding::DynamicW8A8,
                contraction_part_width: 256,
                attention_tiling: VisionAttentionTiling::QueryTiled {
                    minimum_patch_count: 64,
                    query_tile_size: 64,
                },
            },
        );

        // Virtualized macOS CI runners expose Core ML CPU execution without an
        // Apple Neural Engine; still verify exact numerical parity there while
        // asserting zero off-ANE placement whenever ANE hardware is present.
        if crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine() {
            assert_eq!(ref_off_ane, 0, "fp16 reference must execute 100% on ANE");
            assert_eq!(
                padded_off_ane, 0,
                "padded+split fp16 must execute 100% on ANE"
            );
            assert_eq!(
                w8_off_ane, 0,
                "DynamicW8A8 vision tower must execute 100% on ANE"
            );
        }
        assert!(padded_split_fp16.iter().all(|v| v.is_finite()));
        assert!(dyn_w8_output.iter().all(|v| v.is_finite()));

        let padded_cosine = cosine_similarity(&ref_output, &padded_split_fp16);
        assert!(
            padded_cosine > 0.999,
            "padded+split fp16 cosine {padded_cosine:.6} must match unpadded reference"
        );
        let w8_cosine = cosine_similarity(&ref_output, &dyn_w8_output);
        assert!(
            w8_cosine > 0.999,
            "DynamicW8A8 cosine {w8_cosine:.6} must match fp16 reference"
        );
    }
}
