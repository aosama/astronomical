//! The add-on path of a linear layer, on small known values.

use serial_test::file_serial;

use super::*;
use crate::synthetic_weights_test_support::initialize_test_runtime;

const RANK_ONE_DOWN_VALUES: [f32; 2] = [2.0, -1.0];

fn rank_one_adapter(up_values: &[f32]) -> [LinearAdapterWeights<'_>; 1] {
    [LinearAdapterWeights {
        target: "layers.0.attn.Wo",
        rank: 1,
        input_width: 2,
        output_width: 3,
        down_values: &RANK_ONE_DOWN_VALUES,
        up_values,
    }]
}

#[test]
fn should_have_no_add_ons_when_built_empty() {
    assert!(LinearAdapters::default().is_empty());
}

#[test]
#[file_serial]
fn should_apply_target_adapters_skip_untargeted_layers_and_preserve_bfloat16_zero_up() {
    let runtime = initialize_test_runtime();

    // Positive: active rank-1 adapter adds `up * (down · input)` and leaves untargeted layers untouched.
    let adapters = LinearAdapters::upload(&runtime, &rank_one_adapter(&[1.0, 0.5, -2.0])).unwrap();
    let layer_input = runtime.array_from_f32(&[3.0, 1.0], &[1, 2]).unwrap();
    let base_output = runtime
        .array_from_f32(&[10.0, 20.0, 30.0], &[1, 3])
        .unwrap();
    let adapted = adapters
        .adapted_output(&runtime, "layers.0.attn.Wo", &layer_input, base_output)
        .unwrap();
    assert_eq!(adapted.to_vec_f32().unwrap(), vec![15.0, 22.5, 20.0]);

    let untargeted_base = runtime.array_from_f32(&[4.0, 5.0], &[1, 2]).unwrap();
    let untargeted = adapters
        .adapted_output(
            &runtime,
            "layers.0.attn.Wqkv",
            &layer_input,
            untargeted_base,
        )
        .unwrap();
    assert_eq!(untargeted.to_vec_f32().unwrap(), vec![4.0, 5.0]);

    // Pairing trainable arrays in target order.
    let targets = vec!["first".to_owned(), "second".to_owned()];
    let trainable_arrays = vec![
        runtime.array_from_f32(&[1.0], &[1, 1]).unwrap(),
        runtime.array_from_f32(&[2.0], &[1, 1]).unwrap(),
        runtime.array_from_f32(&[3.0], &[1, 1]).unwrap(),
        runtime.array_from_f32(&[4.0], &[1, 1]).unwrap(),
    ];
    let paired = LinearAdapters::from_trainable_arrays(&targets, &trainable_arrays).unwrap();
    assert_eq!(
        paired.targets().collect::<Vec<_>>(),
        vec!["first", "second"]
    );
    let paired_out = paired
        .adapted_output(
            &runtime,
            "second",
            &runtime.array_from_f32(&[1.0], &[1, 1]).unwrap(),
            runtime.array_from_f32(&[0.0], &[1, 1]).unwrap(),
        )
        .unwrap();
    assert_eq!(paired_out.to_vec_f32().unwrap(), vec![12.0]);

    // Boundary: zero `up` on BFloat16 preserves both dtype and exact bit values.
    let zero_adapters = LinearAdapters::upload(&runtime, &rank_one_adapter(&[0.0; 3])).unwrap();
    let bf16_input = runtime
        .astype(&layer_input, mlx_bridge::MlxDtype::BFloat16)
        .unwrap();
    let bf16_base = runtime
        .astype(
            &runtime
                .array_from_f32(&[10.125, -0.3, 7.0], &[1, 3])
                .unwrap(),
            mlx_bridge::MlxDtype::BFloat16,
        )
        .unwrap();
    let expected_bf16 = runtime
        .astype(&bf16_base, mlx_bridge::MlxDtype::Float32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let zero_adapted = zero_adapters
        .adapted_output(&runtime, "layers.0.attn.Wo", &bf16_input, bf16_base)
        .unwrap();
    assert_eq!(zero_adapted.dtype(), mlx_bridge::MlxDtype::BFloat16);
    assert_eq!(
        runtime
            .astype(&zero_adapted, mlx_bridge::MlxDtype::Float32)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        expected_bf16
    );
}
