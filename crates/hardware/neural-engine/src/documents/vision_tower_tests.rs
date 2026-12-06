use super::{
    VISION_ATTENTION_MASK_NAME, VISION_EMBEDDINGS_OUTPUT_NAME, VISION_PATCH_INPUTS_NAME,
    VISION_POSITION_EMBEDDINGS_NAME, VISION_ROTARY_COSINES_NAME, VISION_ROTARY_SINES_NAME,
    VisionTowerError, VisionTowerShape, vision_function_name_for_patches,
    vision_tower_function_interface, vision_tower_multifunction_document,
};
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
