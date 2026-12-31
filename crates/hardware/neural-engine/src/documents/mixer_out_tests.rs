use super::{
    MIXER_OUT_INPUT_NAME, MIXER_OUT_OUTPUT_NAME, MixerOutBuildOptions, MixerOutError,
    MixerOutShape, mixer_out_function_interface, mixer_out_function_name,
    mixer_out_multifunction_package, mixer_out_multifunction_package_for_layer_range,
};
use crate::documents::w8a8_linear_projection::LinearProjectionEncoding;

#[test]
fn should_format_layer_function_names_and_interfaces() {
    assert_eq!(mixer_out_function_name(0), "layer_00");
    assert_eq!(mixer_out_function_name(9), "layer_09");
    assert_eq!(mixer_out_function_name(39), "layer_39");

    let interface = mixer_out_function_interface(MixerOutShape::new(4_096, 2_048, 512))
        .expect("valid interface");
    assert_eq!(interface.inputs()[0].name(), MIXER_OUT_INPUT_NAME);
    assert_eq!(interface.inputs()[0].channel_count(), 4_096);
    assert_eq!(interface.inputs()[0].width(), 512);
    assert_eq!(interface.outputs()[0].name(), MIXER_OUT_OUTPUT_NAME);
    assert_eq!(interface.outputs()[0].channel_count(), 2_048);
    assert_eq!(interface.outputs()[0].width(), 512);
}

#[test]
fn should_reject_empty_layers_or_invalid_shapes() {
    let valid_weights = vec![0.01_f32; 64 * 128];
    let refs = [valid_weights.as_slice()];

    assert!(matches!(
        mixer_out_multifunction_package(
            MixerOutShape::new(128, 64, 16),
            &[],
            MixerOutBuildOptions::default(),
        ),
        Err(MixerOutError::InvalidShape { .. })
    ));
    assert!(matches!(
        mixer_out_multifunction_package(
            MixerOutShape::new(0, 64, 16),
            &refs,
            MixerOutBuildOptions::default(),
        ),
        Err(MixerOutError::InvalidShape { .. })
    ));
    assert!(matches!(
        mixer_out_multifunction_package(
            MixerOutShape::new(128, 64, 16),
            &refs,
            MixerOutBuildOptions {
                encoding: LinearProjectionEncoding::DynamicW8A8,
                contraction_part_width: 0,
            },
        ),
        Err(MixerOutError::InvalidShape { .. })
    ));
}

#[test]
fn should_build_multifunction_package_for_layer_range_with_both_encodings() {
    let shape = MixerOutShape::new(128, 64, 16);
    let layer_a = vec![0.02_f32; 64 * 128];
    let layer_b = vec![-0.03_f32; 64 * 128];
    let refs = [layer_a.as_slice(), layer_b.as_slice()];

    for encoding in [
        LinearProjectionEncoding::DynamicW8A8,
        LinearProjectionEncoding::DenseFp16,
    ] {
        let (interfaces, package) = mixer_out_multifunction_package_for_layer_range(
            4,
            shape,
            &refs,
            MixerOutBuildOptions {
                encoding,
                contraction_part_width: 64,
            },
        )
        .expect("build range package");
        assert_eq!(interfaces.default_function_name(), "layer_04");
        assert_eq!(interfaces.functions().len(), 2);
        assert!(interfaces.interface("layer_04").is_some());
        assert!(interfaces.interface("layer_05").is_some());
        assert!(!package.model_document.is_empty());
        assert!(!package.weight_blob_file.is_empty());
    }
}
