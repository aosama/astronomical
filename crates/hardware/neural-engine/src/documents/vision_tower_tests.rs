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
    }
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

    let result = vision_tower_multifunction_document_with_tiling(
        shape,
        &weights,
        &[16],
        VisionAttentionTiling::QueryTiled {
            minimum_patch_count: 8,
            query_tile_size: 0,
        },
    );
    assert!(matches!(result, Err(VisionTowerError::InvalidShape { .. })));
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
    ) {
        let patches: Vec<f32> = (0..shape.patch_input_channels * patch_count)
            .map(|index| (((index * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let positions: Vec<f32> = (0..shape.hidden_channels * patch_count)
            .map(|index| (((index * 13 + 7) % 19) as f32 - 9.0) * 0.02)
            .collect();
        let cosines = vec![1.0_f32; shape.head_dimension() * patch_count];
        let sines = vec![0.0_f32; shape.head_dimension() * patch_count];
        let mask = vec![0.0_f32; patch_count];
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
        let weights = owned.as_borrowed();
        let (interfaces, package) = vision_tower_multifunction_document_with_options(
            shape,
            &weights,
            &[patch_count],
            options,
        )
        .expect("build vision package");
        let directory = tempfile::tempdir().expect("tempdir");
        let package_path =
            write_named_ml_package(directory.path(), "vision_tiled", &package).expect("write");
        let function_name = vision_function_name_for_patches(patch_count);
        let interface = interfaces.interface(&function_name).expect("iface").clone();
        let mut program = CoreMlGraphProgram::load_function(
            &package_path,
            Some(&function_name),
            interface,
            CoreMlComputeUnits::CpuAndNeuralEngine,
        )
        .expect("Core ML loads vision tower");
        let off_ane = program
            .placement_report()
            .expect("placement report")
            .operations_off_neural_engine()
            .len();
        populate_synthetic_vision_inputs(&mut program, shape, patch_count);
        program.predict().expect("predict");
        let merged_tokens = patch_count / shape.spatial_merge_area();
        let mut output_bits = vec![0_u16; shape.output_channels * merged_tokens];
        program
            .read_output(VISION_EMBEDDINGS_OUTPUT_NAME, &mut output_bits)
            .expect("read");
        (f16_bits_slice_to_f32(&output_bits), off_ane)
    }

    fn run_vision_tower(
        shape: VisionTowerShape,
        owned: &OwnedVisionTowerWeights,
        patch_count: usize,
        tiling: VisionAttentionTiling,
    ) -> Vec<f32> {
        run_vision_tower_with_options(
            shape,
            owned,
            patch_count,
            VisionTowerBuildOptions {
                attention_tiling: tiling,
                ..VisionTowerBuildOptions::default()
            },
        )
        .0
    }

    #[test]
    fn should_match_untiled_vision_attention_numerically_on_neural_engine() {
        let shape = tiny_shape();
        let owned = OwnedVisionTowerWeights::synthetic(shape, 2);
        let untiled = run_vision_tower(shape, &owned, 20, VisionAttentionTiling::Untiled);
        for (label, mode) in [
            (
                "query_tiled",
                VisionAttentionTiling::QueryTiled {
                    minimum_patch_count: 8,
                    query_tile_size: 8,
                },
            ),
            ("split_head_4d", VisionAttentionTiling::SplitHead4D),
        ] {
            let candidate = run_vision_tower(shape, &owned, 20, mode);
            let max_abs_diff = untiled
                .iter()
                .zip(candidate.iter())
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_abs_diff <= 2.0e-3,
                "{label} attention drifted from untiled: max_abs_diff={max_abs_diff}"
            );
        }
    }
}
