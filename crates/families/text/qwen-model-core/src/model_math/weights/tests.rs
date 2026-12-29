use mlx_bridge::MlxArray;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::configuration::Qwen3_5Config;
use crate::frozen_config_test_support::frozen_ornith_1_0_config_bytes;

use super::{
    WeightBindingDtype, apply_rms_norm_storage_convention, binds_widened_to_float32,
    bound_in_binding_dtype, is_language_rms_norm_weight_tensor,
    is_published_pytorch_convolution_layout, is_raw_hugging_face_norm_offset_weight_tensor,
};

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the jangtq2 norm test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

fn config_with_norm_convention(norm_convention: &str) -> Qwen3_5Config {
    let mut config_value =
        serde_json::from_slice::<serde_json::Value>(&frozen_ornith_1_0_config_bytes())
            .expect("the frozen Qwen3.5 config should decode");
    config_value["norm_convention"] = serde_json::Value::String(norm_convention.to_owned());
    let config_bytes = serde_json::to_vec(&config_value)
        .expect("the synthetic norm-convention config should serialize");
    Qwen3_5Config::from_json_bytes(&config_bytes)
        .expect("the synthetic norm-convention config should parse")
}

fn test_norm_weight(runtime: &MlxRuntime) -> MlxArray {
    runtime
        .array_from_f32(&[0.25, -0.5], &[2])
        .expect("the synthetic norm weight should be valid")
}

#[test]
fn should_classify_raw_hugging_face_norm_offset_tensor_names() {
    assert!(is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.norm.weight"
    ));
    assert!(is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.layers.0.input_layernorm.weight"
    ));
    assert!(is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.layers.3.post_attention_layernorm.weight"
    ));
    assert!(is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.layers.3.self_attn.q_norm.weight"
    ));
    assert!(is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.layers.3.self_attn.k_norm.weight"
    ));
}

#[test]
fn should_exclude_non_offset_tensors_from_the_raw_hugging_face_convention() {
    assert!(!is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.layers.0.linear_attn.norm.weight"
    ));
    assert!(!is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.embed_tokens.weight"
    ));
    assert!(!is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.lm_head.weight"
    ));
    assert!(!is_raw_hugging_face_norm_offset_weight_tensor(
        "language_model.model.layers.0.mlp.up_proj.weight"
    ));
}

#[test]
fn should_detect_the_published_pytorch_convolution_layout_exactly() {
    assert!(is_published_pytorch_convolution_layout(&[8, 1, 3], 8, 3));
    assert!(!is_published_pytorch_convolution_layout(&[8, 3, 1], 8, 3));
    assert!(!is_published_pytorch_convolution_layout(&[8, 2, 3], 8, 3));
    assert!(!is_published_pytorch_convolution_layout(&[8, 1], 8, 3));
}

#[test]
fn should_widen_half_precision_only_when_binding_for_a_cpu_compute_device() {
    for stored_dtype in [
        mlx_bridge::MlxDtype::BFloat16,
        mlx_bridge::MlxDtype::Float16,
    ] {
        assert!(binds_widened_to_float32(
            stored_dtype,
            WeightBindingDtype::ForComputeDevice,
            true
        ));
        assert!(!binds_widened_to_float32(
            stored_dtype,
            WeightBindingDtype::ForComputeDevice,
            false
        ));
        assert!(!binds_widened_to_float32(
            stored_dtype,
            WeightBindingDtype::AsStored,
            true
        ));
    }
}

#[test]
fn should_never_widen_packed_integer_or_float32_tensors() {
    for stored_dtype in [
        mlx_bridge::MlxDtype::UInt32,
        mlx_bridge::MlxDtype::UInt8,
        mlx_bridge::MlxDtype::Int32,
        mlx_bridge::MlxDtype::Float32,
    ] {
        assert!(!binds_widened_to_float32(
            stored_dtype,
            WeightBindingDtype::ForComputeDevice,
            true
        ));
    }
}

fn assert_rms_norm_storage_conventions(runtime: &MlxRuntime) {
    let plus_one_config = config_with_norm_convention("qwen3_5_language_mlx_plus_one");
    let direct_config = config_with_norm_convention("direct");

    assert!(is_language_rms_norm_weight_tensor(
        "language_model.model.layers.0.self_attn.q_norm.weight"
    ));
    assert!(is_language_rms_norm_weight_tensor(
        "language_model.model.layers.0.linear_attn.norm.weight"
    ));
    assert!(!is_language_rms_norm_weight_tensor(
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight"
    ));

    let cases = [
        (
            &plus_one_config,
            false,
            "language_model.model.layers.0.input_layernorm.weight",
            [1.25_f32, 0.5],
        ),
        (
            &direct_config,
            false,
            "language_model.model.layers.0.input_layernorm.weight",
            [0.25, -0.5],
        ),
        (
            &direct_config,
            true,
            "language_model.model.layers.0.input_layernorm.weight",
            [1.25, 0.5],
        ),
        (
            &direct_config,
            true,
            "language_model.model.layers.0.linear_attn.norm.weight",
            [0.25, -0.5],
        ),
        (
            &plus_one_config,
            true,
            "language_model.model.layers.0.input_layernorm.weight",
            [1.25, 0.5],
        ),
    ];
    for (config, is_raw_hf, tensor_name, expected_values) in cases {
        let adjusted = apply_rms_norm_storage_convention(
            runtime,
            config,
            is_raw_hf,
            tensor_name,
            test_norm_weight(runtime),
        )
        .expect("RMSNorm storage convention applies");
        assert_eq!(adjusted.to_vec_f32().unwrap(), expected_values);
    }
}

#[test]
#[file_serial]
fn should_apply_rms_norm_storage_conventions_and_bind_bfloat16_in_compute_dtype() {
    let runtime = test_runtime();
    assert_rms_norm_storage_conventions(&runtime);

    let mlx_computes_on_cpu =
        runtime_integration::mlx_computes_on_cpu().expect("the backend query should answer");
    for weight_binding_dtype in [
        WeightBindingDtype::AsStored,
        WeightBindingDtype::ForComputeDevice,
    ] {
        let stored_tensor = runtime
            .astype(&test_norm_weight(&runtime), mlx_bridge::MlxDtype::BFloat16)
            .expect("the stored tensor should cast");
        let bound_tensor = bound_in_binding_dtype(&runtime, stored_tensor, weight_binding_dtype)
            .expect("binding should succeed");
        let expected_dtype = if binds_widened_to_float32(
            mlx_bridge::MlxDtype::BFloat16,
            weight_binding_dtype,
            mlx_computes_on_cpu,
        ) {
            mlx_bridge::MlxDtype::Float32
        } else {
            mlx_bridge::MlxDtype::BFloat16
        };
        assert_eq!(bound_tensor.dtype(), expected_dtype);
        assert_eq!(
            runtime
                .astype(&bound_tensor, mlx_bridge::MlxDtype::Float32)
                .unwrap()
                .to_vec_f32()
                .unwrap(),
            vec![0.25, -0.5]
        );
    }
}
