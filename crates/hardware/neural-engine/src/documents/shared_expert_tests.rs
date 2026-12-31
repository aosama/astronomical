use super::{
    SharedExpertBuildOptions, SharedExpertError, SharedExpertLayerWeights, SharedExpertShape,
    shared_expert_function_interface, shared_expert_multifunction_package,
};
use crate::documents::w8a8_linear_projection::LinearProjectionEncoding;

#[test]
fn should_build_multifunction_fp16_shared_expert_package_for_multiple_layers() {
    let shape = SharedExpertShape::new(64, 32, 32);
    let gate_up_len = 32 * 64;
    let gate_w = vec![0.02_f32; gate_up_len];
    let up_w = vec![-0.01_f32; gate_up_len];
    let down_w = vec![0.015_f32; gate_up_len];
    let out_gate_w = vec![0.05_f32; 64];
    let layer = SharedExpertLayerWeights {
        gate_projection_f32: &gate_w,
        up_projection_f32: &up_w,
        down_projection_f32: &down_w,
        output_gate_projection_f32: &out_gate_w,
    };

    let interface = shared_expert_function_interface(shape).expect("valid interface");
    assert_eq!(interface.inputs()[0].channel_count(), 64);
    assert_eq!(interface.outputs()[0].channel_count(), 64);

    let (interfaces, package) = shared_expert_multifunction_package(
        shape,
        &[layer, layer],
        SharedExpertBuildOptions::dense_fp16(),
    )
    .expect("build multifunction shared expert");

    assert_eq!(interfaces.functions().len(), 2);
    assert!(!package.weight_blob_file.is_empty());
}

#[test]
fn should_reject_invalid_shared_expert_shapes_and_mismatched_weights() {
    let invalid_shape = SharedExpertShape::new(0, 32, 32);
    assert!(matches!(
        shared_expert_function_interface(invalid_shape),
        Err(SharedExpertError::InvalidShape { .. })
    ));

    let shape = SharedExpertShape::new(64, 32, 32);
    assert!(matches!(
        shared_expert_multifunction_package(shape, &[], SharedExpertBuildOptions::dense_fp16()),
        Err(SharedExpertError::InvalidShape { .. })
    ));

    let short_weights = vec![0.0_f32; 16];
    let bad_layer = SharedExpertLayerWeights {
        gate_projection_f32: &short_weights,
        up_projection_f32: &short_weights,
        down_projection_f32: &short_weights,
        output_gate_projection_f32: &short_weights,
    };
    assert!(matches!(
        shared_expert_multifunction_package(
            shape,
            &[bad_layer],
            SharedExpertBuildOptions {
                encoding: LinearProjectionEncoding::DynamicW8A8,
                contraction_part_width: 2048,
            },
        ),
        Err(SharedExpertError::InvalidShape { .. })
    ));
}
