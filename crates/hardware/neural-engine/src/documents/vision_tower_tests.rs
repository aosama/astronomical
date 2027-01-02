use super::{
    VISION_ATTENTION_MASK_NAME, VISION_EMBEDDINGS_OUTPUT_NAME, VISION_PATCH_INPUTS_NAME,
    VISION_POSITION_EMBEDDINGS_NAME, VISION_ROTARY_COSINES_NAME, VISION_ROTARY_SINES_NAME,
    VisionTowerError, VisionTowerShape, vision_function_name_for_patches,
    vision_tower_function_interface, vision_tower_multifunction_document,
    vision_tower_multifunction_document_with_tiling,
};
use crate::documents::vision_tower_attention::VisionAttentionTiling;
use crate::documents::vision_tower_weights::OwnedVisionTowerWeights;

fn tiny_shape() -> VisionTowerShape {
    VisionTowerShape {
        patch_input_channels: 12,
        hidden_channels: 16,
        head_count: 2,
        intermediate_channels: 32,
        spatial_merge_size: 2,
        output_channels: 24,
        layer_norm_epsilon: 1.0e-6,
        variant: super::VisionTowerVariant::Qwen3_5,
    }
}

#[test]
fn should_build_inkling2_vision_tower_mil_with_cls_pre_norm_and_no_merger_norm() {
    let shape = super::VisionTowerShape::with_variant(
        128,
        64,
        4,
        128,
        2,
        128,
        1e-5,
        super::VisionTowerVariant::Inkling2,
    );
    let owned = OwnedVisionTowerWeights::synthetic(shape, 2);
    let (interfaces, package) =
        vision_tower_multifunction_document(shape, &owned.as_borrowed(), &[16, 32])
            .expect("Inkling-2 vision MIL builds");
    assert_eq!(interfaces.functions().len(), 2);
    let iface_16 = vision_tower_function_interface(shape, 16).expect("interface 16");
    assert_eq!(iface_16.inputs()[0].width(), 16);
    assert_eq!(
        iface_16.inputs()[2].width(),
        16 + super::INKLING2_VISION_SEQUENCE_PADDING
    );
    assert_eq!(iface_16.outputs()[0].width(), 4);
    assert!(!package.weight_blob_file.is_empty());

    let mut missing_cls = owned.clone();
    missing_cls.class_token_fp16 = None;
    assert!(vision_tower_multifunction_document(shape, &missing_cls.as_borrowed(), &[16]).is_err());
}

#[test]
fn should_build_multifunction_vision_tower_sharing_one_weight_blob() {
    let shape = tiny_shape();
    let owned = OwnedVisionTowerWeights::synthetic(shape, 2);
    let weights = owned.as_borrowed();

    let (single_interfaces, single_package) =
        vision_tower_multifunction_document(shape, &weights, &[16]).expect("single bucket");
    let (multi_interfaces, multi_package) =
        vision_tower_multifunction_document(shape, &weights, &[16, 32]).expect("two buckets");

    assert_eq!(single_interfaces.default_function_name(), "patches_16");
    assert_eq!(multi_interfaces.functions().len(), 2);
    assert_eq!(
        single_package.weight_blob_file.len(),
        multi_package.weight_blob_file.len(),
        "weight blob must be deduplicated across patch buckets"
    );

    let expected_32 = vision_tower_function_interface(shape, 32).expect("interface");
    assert_eq!(
        multi_interfaces.interface(&vision_function_name_for_patches(32)),
        Some(&expected_32)
    );
    assert!(expected_32.input_index(VISION_PATCH_INPUTS_NAME).is_some());
    assert!(
        expected_32
            .input_index(VISION_POSITION_EMBEDDINGS_NAME)
            .is_some()
    );
    assert!(
        expected_32
            .input_index(VISION_ROTARY_COSINES_NAME)
            .is_some()
    );
    assert!(expected_32.input_index(VISION_ROTARY_SINES_NAME).is_some());
    assert!(
        expected_32
            .input_index(VISION_ATTENTION_MASK_NAME)
            .is_some()
    );
    assert!(
        expected_32
            .output_index(VISION_EMBEDDINGS_OUTPUT_NAME)
            .is_some()
    );
}

#[test]
fn should_reject_patch_bucket_not_divisible_by_merge_area() {
    let shape = tiny_shape();
    let outcome = vision_tower_function_interface(shape, 6);
    assert!(matches!(
        outcome,
        Err(VisionTowerError::InvalidPatchBucket {
            patch_count: 6,
            merge_area: 4
        })
    ));
}

#[test]
fn should_reject_empty_blocks_and_empty_buckets() {
    let shape = tiny_shape();
    let empty_owned = OwnedVisionTowerWeights::synthetic(shape, 0);
    let empty_blocks = empty_owned.as_borrowed();
    assert!(matches!(
        vision_tower_multifunction_document(shape, &empty_blocks, &[16]),
        Err(VisionTowerError::EmptyBlockStack)
    ));
    let one_owned = OwnedVisionTowerWeights::synthetic(shape, 1);
    let one_block = one_owned.as_borrowed();
    assert!(matches!(
        vision_tower_multifunction_document(shape, &one_block, &[]),
        Err(VisionTowerError::EmptyPatchBuckets)
    ));
}

#[test]
fn should_reject_zero_vision_query_tile_size() {
    let shape = tiny_shape();
    let owned = OwnedVisionTowerWeights::synthetic(shape, 1);
    let weights = owned.as_borrowed();

    for invalid_tiling in [
        VisionAttentionTiling::QueryTiled {
            minimum_patch_count: 8,
            query_tile_size: 0,
        },
        VisionAttentionTiling::SplitHead4dQueryTiled {
            minimum_patch_count: 8,
            query_tile_size: 0,
        },
    ] {
        let result =
            vision_tower_multifunction_document_with_tiling(shape, &weights, &[16], invalid_tiling);
        assert!(
            matches!(result, Err(VisionTowerError::InvalidShape { .. })),
            "expected invalid shape error for {invalid_tiling:?}"
        );
    }
}

#[test]
fn should_keep_small_buckets_untiled_and_tile_exact_and_uneven_large_buckets() {
    let shape = tiny_shape();
    let owned = OwnedVisionTowerWeights::synthetic(shape, 1);
    let weights = owned.as_borrowed();

    let (_, untiled_16) = vision_tower_multifunction_document_with_tiling(
        shape,
        &weights,
        &[16],
        VisionAttentionTiling::Untiled,
    )
    .expect("untiled 16");
    let (_, threshold_16) = vision_tower_multifunction_document_with_tiling(
        shape,
        &weights,
        &[16],
        VisionAttentionTiling::QueryTiled {
            minimum_patch_count: 16,
            query_tile_size: 8,
        },
    )
    .expect("threshold boundary 16 stays untiled");
    assert_eq!(untiled_16.model_document, threshold_16.model_document);

    // Exact multiple (24 / 8 = 3 tiles) and uneven tail (20 / 8 = 8 + 8 + 4).
    let (interfaces, tiled) = vision_tower_multifunction_document_with_tiling(
        shape,
        &weights,
        &[24, 20],
        VisionAttentionTiling::QueryTiled {
            minimum_patch_count: 8,
            query_tile_size: 8,
        },
    )
    .expect("tiled buckets compile to MIL");
    assert_eq!(interfaces.functions().len(), 2);
    assert!(tiled.model_document.len() > untiled_16.model_document.len());
}

#[cfg(target_os = "macos")]
pub(crate) mod macos_hardware_contracts {
    use super::*;
    use crate::core_ml::{CoreMlComputeUnits, CoreMlGraphProgram};
    use crate::documents::package_layout::write_named_ml_package;
    use crate::documents::vision_tower::vision_tower_multifunction_document_with_options;
    use crate::documents::vision_tower_projection::VisionTowerBuildOptions;
    use crate::weights::half_precision::{f16_bits_slice_to_f32, f32_slice_to_f16_bits};

    fn populate_synthetic_vision_inputs(
        program: &mut CoreMlGraphProgram,
        shape: VisionTowerShape,
        patch_count: usize,
        masked_tail_patches: usize,
    ) {
        let patches: Vec<f32> = (0..shape.patch_input_channels * patch_count)
            .map(|index| (((index * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let positions: Vec<f32> = (0..shape.hidden_channels * patch_count)
            .map(|index| (((index * 13 + 7) % 19) as f32 - 9.0) * 0.02)
            .collect();
        let cosines = vec![1.0_f32; shape.head_dimension() * patch_count];
        let sines = vec![0.0_f32; shape.head_dimension() * patch_count];
        let mut mask = vec![0.0_f32; patch_count];
        let unmasked_patches = patch_count.saturating_sub(masked_tail_patches);
        for slot in &mut mask[unmasked_patches..] {
            *slot = crate::documents::vision_tower::VISION_MASKED_ATTENTION_SCORE;
        }
        program
            .write_input(VISION_PATCH_INPUTS_NAME, &f32_slice_to_f16_bits(&patches))
            .expect("patches");
        program
            .write_input(
                VISION_POSITION_EMBEDDINGS_NAME,
                &f32_slice_to_f16_bits(&positions),
            )
            .expect("positions");
        program
            .write_input(VISION_ROTARY_COSINES_NAME, &f32_slice_to_f16_bits(&cosines))
            .expect("cosines");
        program
            .write_input(VISION_ROTARY_SINES_NAME, &f32_slice_to_f16_bits(&sines))
            .expect("sines");
        program
            .write_input(VISION_ATTENTION_MASK_NAME, &f32_slice_to_f16_bits(&mask))
            .expect("mask");
    }

    /// Compiles, verifies placement, and runs one synthetic vision bucket on ANE.
    pub(crate) fn run_vision_tower_with_options(
        shape: VisionTowerShape,
        owned: &OwnedVisionTowerWeights,
        patch_count: usize,
        options: VisionTowerBuildOptions,
    ) -> (Vec<f32>, usize) {
        run_vision_tower_with_options_and_padding(shape, owned, patch_count, 0, options)
    }

    fn execute_loaded_vision_program(
        program: &mut CoreMlGraphProgram,
        shape: VisionTowerShape,
        patch_count: usize,
        masked_tail_patches: usize,
    ) -> Result<(Vec<f32>, usize), String> {
        let off_ane = program
            .placement_report()
            .expect("placement report")
            .operations_off_neural_engine()
            .len();
        populate_synthetic_vision_inputs(program, shape, patch_count, masked_tail_patches);
        program
            .predict()
            .map_err(|error| format!("predict: {error}"))?;
        let merged_tokens = patch_count / shape.spatial_merge_area();
        let mut output_bits = vec![0_u16; shape.output_channels * merged_tokens];
        program
            .read_output(VISION_EMBEDDINGS_OUTPUT_NAME, &mut output_bits)
            .expect("read");
        Ok((f16_bits_slice_to_f32(&output_bits), off_ane))
    }

    fn run_vision_tower_on_units(
        shape: VisionTowerShape,
        owned: &OwnedVisionTowerWeights,
        patch_count: usize,
        masked_tail_patches: usize,
        options: VisionTowerBuildOptions,
        compute_units: CoreMlComputeUnits,
        use_function_name: bool,
    ) -> Result<(Vec<f32>, usize), String> {
        let weights = owned.as_borrowed();
        let (interfaces, package) = vision_tower_multifunction_document_with_options(
            shape,
            &weights,
            &[patch_count],
            options,
        )
        .map_err(|error| format!("build: {error}"))?;
        let directory = tempfile::tempdir().expect("tempdir");
        let package_path =
            write_named_ml_package(directory.path(), "vision_tiled", &package).expect("write");
        let function_name = vision_function_name_for_patches(patch_count);
        let interface = interfaces.interface(&function_name).expect("iface").clone();
        let mut program = CoreMlGraphProgram::load_function(
            &package_path,
            use_function_name.then_some(function_name.as_str()),
            interface,
            compute_units,
        )
        .map_err(|error| format!("load: {error}"))?;
        execute_loaded_vision_program(&mut program, shape, patch_count, masked_tail_patches)
    }

    fn run_vision_tower_with_options_and_padding(
        shape: VisionTowerShape,
        owned: &OwnedVisionTowerWeights,
        patch_count: usize,
        masked_tail_patches: usize,
        options: VisionTowerBuildOptions,
    ) -> (Vec<f32>, usize) {
        run_vision_tower_on_units(
            shape,
            owned,
            patch_count,
            masked_tail_patches,
            options,
            CoreMlComputeUnits::CpuAndNeuralEngine,
            true,
        )
        .expect("Core ML loads vision tower")
    }

    fn run_vision_tower(
        shape: VisionTowerShape,
        owned: &OwnedVisionTowerWeights,
        patch_count: usize,
        masked_tail_patches: usize,
        tiling: VisionAttentionTiling,
    ) -> (Vec<f32>, usize) {
        run_vision_tower_with_options_and_padding(
            shape,
            owned,
            patch_count,
            masked_tail_patches,
            VisionTowerBuildOptions {
                attention_tiling: tiling,
                ..VisionTowerBuildOptions::default()
            },
        )
    }

    pub(crate) fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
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

    pub(crate) fn well_conditioned_synthetic_weights(
        shape: VisionTowerShape,
        block_count: usize,
        patch_factor: f32,
        block_factor: f32,
        merger_factor: f32,
    ) -> OwnedVisionTowerWeights {
        use crate::documents::vision_tower_weights::OwnedVisionAffine;
        use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};
        fn rescale(affine: &mut OwnedVisionAffine, factor: f32) {
            for bits in &mut affine.weight_fp16 {
                *bits = f32_to_f16_bits(f16_bits_to_f32(*bits) * factor);
            }
        }
        let mut weights = OwnedVisionTowerWeights::synthetic(shape, block_count);
        rescale(&mut weights.patch_embed, patch_factor);
        for block in &mut weights.blocks {
            rescale(&mut block.qkv, block_factor);
            rescale(&mut block.attn_proj, block_factor);
            rescale(&mut block.mlp_fc1, block_factor);
            rescale(&mut block.mlp_fc2, block_factor);
        }
        rescale(&mut weights.merger_fc1, merger_factor);
        rescale(&mut weights.merger_fc2, merger_factor);
        weights
    }

    fn assert_candidate_parity(
        label: &str,
        padding_label: &str,
        reference: &[f32],
        candidate: &[f32],
        off_ane: usize,
        has_ane: bool,
    ) {
        if has_ane {
            assert_eq!(
                off_ane, 0,
                "{label}/{padding_label} placed {off_ane} ops off ANE"
            );
        }
        assert!(
            candidate.iter().all(|value| value.is_finite()),
            "{label}/{padding_label} produced non-finite values"
        );
        // ANE's Q15.16 fixed-point MAC accumulator rounds spatial vs channel
        // softmax slightly differently across 1,152-channel ViT blocks
        // (matching #3482's 0.9955 full-ViT cosine); exact algebraic equality
        // is additionally asserted to <= 3e-3 on CPU in the uneven-tail test.
        let cosine = cosine_similarity(reference, candidate);
        assert!(
            cosine >= 0.995,
            "{label}/{padding_label} drifted from untiled ANE reference: cosine={cosine:.6}"
        );
    }

    fn tiled_attention_modes(
        minimum_patch_count: usize,
        tile_size: usize,
    ) -> [(&'static str, VisionAttentionTiling); 2] {
        [
            (
                "query_tiled",
                VisionAttentionTiling::QueryTiled {
                    minimum_patch_count,
                    query_tile_size: tile_size,
                },
            ),
            (
                "split_head_4d_query_tiled",
                VisionAttentionTiling::SplitHead4dQueryTiled {
                    minimum_patch_count,
                    query_tile_size: tile_size,
                },
            ),
        ]
    }

    #[test]
    fn should_match_untiled_vision_attention_numerically_on_neural_engine() {
        // Real Qwen4 ViT head geometry (H=16, D=72, P=576) with compact MLP
        // so all strategies compile fast and cross Core ML's ANE placement
        // threshold cleanly (`off_ane == 0`).
        let shape = VisionTowerShape::new(256, 1_152, 16, 256, 2, 256, 1.0e-6);
        let owned = well_conditioned_synthetic_weights(shape, 1, 0.10, 0.10, 0.05);
        let has_ane =
            crate::core_ml::compute_device_report::report_compute_devices().has_neural_engine();
        let mut modes = vec![("split_head_4d", VisionAttentionTiling::SplitHead4D)];
        modes.extend(tiled_attention_modes(128, 192));
        for (padding_label, masked_tail_patches) in
            [("unpadded", 0_usize), ("padded_tail", 128_usize)]
        {
            let (untiled, untiled_off_ane) = run_vision_tower(
                shape,
                &owned,
                576,
                masked_tail_patches,
                VisionAttentionTiling::Untiled,
            );
            if has_ane {
                assert_eq!(untiled_off_ane, 0, "untiled/{padding_label} off ANE");
            }
            for &(label, mode) in &modes {
                let (candidate, off_ane) =
                    run_vision_tower(shape, &owned, 576, masked_tail_patches, mode);
                assert_candidate_parity(
                    label,
                    padding_label,
                    &untiled,
                    &candidate,
                    off_ane,
                    has_ane,
                );
            }
        }
    }

    #[test]
    fn should_match_untiled_vision_attention_across_uneven_tail_tiles_on_cpu() {
        let shape = tiny_shape();
        let owned = OwnedVisionTowerWeights::synthetic(shape, 2);
        let (untiled, _) = run_vision_tower_on_units(
            shape,
            &owned,
            20,
            8,
            VisionTowerBuildOptions {
                attention_tiling: VisionAttentionTiling::Untiled,
                ..VisionTowerBuildOptions::default()
            },
            CoreMlComputeUnits::CpuOnly,
            true,
        )
        .expect("untiled cpu");
        for (label, mode) in tiled_attention_modes(8, 8) {
            let (candidate, _) = run_vision_tower_on_units(
                shape,
                &owned,
                20,
                8,
                VisionTowerBuildOptions {
                    attention_tiling: mode,
                    ..VisionTowerBuildOptions::default()
                },
                CoreMlComputeUnits::CpuOnly,
                true,
            )
            .expect("candidate cpu");
            let max_abs_diff = untiled
                .iter()
                .zip(candidate.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_abs_diff <= 3.0e-3,
                "{label} uneven-tail drifted on CPU: max_abs_diff={max_abs_diff}"
            );
        }
    }
}
