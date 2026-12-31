use super::{
    AttentionInBuildOptions, AttentionInError, AttentionInLayerSpec, attention_in_layer_interface,
    attention_in_multifunction_package,
};
use crate::documents::w8a8_linear_projection::LinearProjectionEncoding;

#[test]
fn should_build_heterogeneous_multifunction_attention_in_package() {
    let gdn_weights = vec![0.01_f32; 192 * 64];
    let full_weights = vec![-0.02_f32; 128 * 64];
    let layers = [
        AttentionInLayerSpec {
            layer_index: 0,
            output_channels: 192,
            weights_f32: &gdn_weights,
        },
        AttentionInLayerSpec {
            layer_index: 3,
            output_channels: 128,
            weights_f32: &full_weights,
        },
    ];
    let (interfaces, package) = attention_in_multifunction_package(
        64,
        32,
        &layers,
        AttentionInBuildOptions::pre_scaled_w8a8(),
    )
    .expect("build heterogeneous attention_in package");

    assert_eq!(interfaces.functions().len(), 2);
    assert_eq!(
        interfaces.interface("layer_00").unwrap().outputs()[0].channel_count(),
        192
    );
    assert_eq!(
        interfaces.interface("layer_03").unwrap().outputs()[0].channel_count(),
        128
    );
    assert!(!package.weight_blob_file.is_empty());
}

#[test]
fn should_reject_invalid_attention_in_shapes_and_empty_layers() {
    assert!(matches!(
        attention_in_layer_interface(0, 128, 32),
        Err(AttentionInError::InvalidShape { .. })
    ));
    assert!(matches!(
        attention_in_multifunction_package(64, 32, &[], AttentionInBuildOptions::pre_scaled_w8a8(),),
        Err(AttentionInError::InvalidShape { .. })
    ));
    let zero_out = [AttentionInLayerSpec {
        layer_index: 0,
        output_channels: 0,
        weights_f32: &[],
    }];
    assert!(matches!(
        attention_in_multifunction_package(
            64,
            32,
            &zero_out,
            AttentionInBuildOptions {
                encoding: LinearProjectionEncoding::DenseFp16,
                contraction_part_width: 2048,
            },
        ),
        Err(AttentionInError::InvalidShape { .. })
    ));
}
