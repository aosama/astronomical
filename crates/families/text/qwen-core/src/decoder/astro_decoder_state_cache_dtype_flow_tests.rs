//! Unit coverage for the shared decoder dtype replay: promotion rules, affine
//! and embedding contracts, per-attention and per-MLP flows, and the routed
//! expert plan lookups — positive, boundary, and negative cases.

use std::path::PathBuf;

use mlx_bridge::MlxDtype;

use crate::artifacts::{
    QuantizationMode, QuantizedExpertLayerPlan, QuantizedTensorSource, SafetensorsDtype,
};
use crate::astro_decoder_state_cache::AstroDecoderStateCacheTensorDtype;
use crate::decoder::Qwen3_5AstroDecoderStateCacheLayerDtypes;
use text_generation::execution_error::TextExecutionError;

use super::astro_decoder_state_cache_dtype_flow::{
    AffineDtypeContract, DenseMlpDtypeFlow, FullAttentionDtypeFlow, LinearAttentionDtypeFlow,
    MixtureOfExpertsDtypeFlow, affine_output_dtype, astro_decoder_state_cache_tensor_dtype,
    dense_mlp_output_dtype, embedding_output_dtype, expert_parameter_dtype,
    expert_projection_output_dtype, full_attention_dtypes, linear_attention_dtypes,
    mixture_of_experts_output_dtype, promote_floating_dtypes,
};

fn native_affine_contract() -> AffineDtypeContract {
    AffineDtypeContract::Native {
        weight: MlxDtype::BFloat16,
    }
}

fn codebook_affine_contract() -> AffineDtypeContract {
    AffineDtypeContract::Jangtq2Codebook
}

fn quantized_affine_contract(scales: MlxDtype, biases: MlxDtype) -> AffineDtypeContract {
    AffineDtypeContract::Quantized { scales, biases }
}

fn expert_tensor_source(
    projection_name: &str,
    parameter_name: &str,
    dtype: SafetensorsDtype,
) -> QuantizedTensorSource {
    QuantizedTensorSource {
        tensor_name: format!("{projection_name}_{parameter_name}"),
        projection_name: projection_name.to_owned(),
        parameter_name: parameter_name.to_owned(),
        quantization_bits: 4,
        quantization_group_size: 64,
        source_file: PathBuf::new(),
        source_file_size_bytes: 0,
        dtype,
        full_shape: Vec::new(),
        tensor_payload_offset: 0,
        bytes_per_expert: 0,
        expert_stride_bytes: 0,
        expert_capacity: 1,
    }
}

fn affine_expert_layer_plan(
    scale_dtype: SafetensorsDtype,
    bias_dtype: SafetensorsDtype,
) -> QuantizedExpertLayerPlan {
    let mut tensor_sources = Vec::new();
    for projection_name in ["gate_proj", "up_proj", "down_proj"] {
        tensor_sources.push(expert_tensor_source(projection_name, "scales", scale_dtype));
        tensor_sources.push(expert_tensor_source(projection_name, "biases", bias_dtype));
    }
    QuantizedExpertLayerPlan {
        layer_prefix: "model.layers.7.mlp.experts.0".to_owned(),
        tensor_sources,
        jangtq2_projection_rotations: Vec::new(),
        expert_capacity: 1,
        quantization_bits: 4,
        quantization_group_size: 64,
        quantization_mode: QuantizationMode::Affine,
    }
}

fn unquantized_expert_layer_plan() -> QuantizedExpertLayerPlan {
    QuantizedExpertLayerPlan {
        layer_prefix: "model.layers.7.mlp.experts.0".to_owned(),
        tensor_sources: Vec::new(),
        jangtq2_projection_rotations: Vec::new(),
        expert_capacity: 1,
        quantization_bits: 0,
        quantization_group_size: 0,
        quantization_mode: QuantizationMode::Unquantized,
    }
}

fn assert_invalid_input_description<T: std::fmt::Debug>(
    outcome: Result<T, TextExecutionError>,
    expected_description: &str,
) {
    let Err(TextExecutionError::InvalidInput { description }) = outcome else {
        panic!("expected an InvalidInput error, got {outcome:?}");
    };
    assert_eq!(description, expected_description);
}

/// A folded ternary pack whose every auxiliary is narrowed to float16.
fn float16_pack_linear_attention_flow(invariant_scale_dtype: MlxDtype) -> LinearAttentionDtypeFlow {
    LinearAttentionDtypeFlow {
        normalized_input_dtype: MlxDtype::Float16,
        invariant_scale_dtype,
        input_queries_keys_values_projection: quantized_affine_contract(
            MlxDtype::Float16,
            MlxDtype::Float16,
        ),
        convolution_weight_dtype: MlxDtype::Float16,
        normalization_weight_dtype: MlxDtype::Float16,
        output_gate_projection: quantized_affine_contract(MlxDtype::Float16, MlxDtype::Float16),
        output_projection: quantized_affine_contract(MlxDtype::Float16, MlxDtype::Float16),
    }
}

#[test]
fn should_promote_floating_dtypes_and_narrow_astro_decoder_state_cache_dtypes() {
    for (left_dtype, right_dtype, expected_dtype) in [
        (MlxDtype::Float16, MlxDtype::Float16, MlxDtype::Float16),
        (MlxDtype::BFloat16, MlxDtype::BFloat16, MlxDtype::BFloat16),
        (MlxDtype::Float32, MlxDtype::Float32, MlxDtype::Float32),
        (MlxDtype::Float16, MlxDtype::BFloat16, MlxDtype::Float32),
        (MlxDtype::BFloat16, MlxDtype::Float16, MlxDtype::Float32),
        (MlxDtype::Float32, MlxDtype::BFloat16, MlxDtype::Float32),
        (MlxDtype::Float16, MlxDtype::Float32, MlxDtype::Float32),
    ] {
        assert_eq!(
            promote_floating_dtypes(left_dtype, right_dtype).expect("valid float promotion"),
            expected_dtype
        );
    }
    assert_invalid_input_description(
        promote_floating_dtypes(MlxDtype::Int32, MlxDtype::Float16),
        "decoder dtype flow encountered an unsupported MLX dtype",
    );

    assert_eq!(
        astro_decoder_state_cache_tensor_dtype(MlxDtype::Float16).expect("fp16 state"),
        AstroDecoderStateCacheTensorDtype::Float16
    );
    assert_eq!(
        astro_decoder_state_cache_tensor_dtype(MlxDtype::Float32).expect("fp32 state"),
        AstroDecoderStateCacheTensorDtype::Float32
    );
    assert_invalid_input_description(
        astro_decoder_state_cache_tensor_dtype(MlxDtype::Int32),
        "astro decoder state cache state has an unsupported MLX dtype",
    );
}

#[test]
fn should_derive_embedding_and_affine_output_dtypes_and_reject_non_floating_scales() {
    let float32_native_contract = AffineDtypeContract::Native {
        weight: MlxDtype::Float32,
    };
    assert_eq!(
        embedding_output_dtype(&native_affine_contract()).expect("bf16 native embedding"),
        MlxDtype::BFloat16
    );
    assert_eq!(
        embedding_output_dtype(&float32_native_contract).expect("fp32 native embedding"),
        MlxDtype::Float32
    );
    assert_eq!(
        embedding_output_dtype(&codebook_affine_contract()).expect("codebook embedding"),
        MlxDtype::BFloat16
    );
    // Embedding dequantize follows the scale dtype alone without bias promotion.
    assert_eq!(
        embedding_output_dtype(&quantized_affine_contract(
            MlxDtype::Float32,
            MlxDtype::Float16
        ))
        .expect("quantized embedding"),
        MlxDtype::Float32
    );

    for (activation_dtype, contract, expected_output_dtype) in [
        (
            MlxDtype::Float16,
            quantized_affine_contract(MlxDtype::Float16, MlxDtype::Float16),
            MlxDtype::Float16,
        ),
        (
            MlxDtype::Float16,
            quantized_affine_contract(MlxDtype::Float16, MlxDtype::BFloat16),
            MlxDtype::Float32,
        ),
        (
            MlxDtype::BFloat16,
            native_affine_contract(),
            MlxDtype::BFloat16,
        ),
        (
            MlxDtype::BFloat16,
            float32_native_contract,
            MlxDtype::Float32,
        ),
        (
            MlxDtype::Float16,
            codebook_affine_contract(),
            MlxDtype::Float32,
        ),
    ] {
        assert_eq!(
            affine_output_dtype(activation_dtype, &contract).expect("valid affine dtype"),
            expected_output_dtype
        );
    }

    assert_invalid_input_description(
        affine_output_dtype(
            MlxDtype::Float16,
            &quantized_affine_contract(MlxDtype::Int32, MlxDtype::Int32),
        ),
        "decoder dtype flow encountered an unsupported MLX dtype",
    );
}

#[test]
fn should_derive_native_and_mixed_linear_and_full_attention_dtypes() {
    let bfloat16_linear_flow = LinearAttentionDtypeFlow {
        normalized_input_dtype: MlxDtype::BFloat16,
        invariant_scale_dtype: MlxDtype::BFloat16,
        input_queries_keys_values_projection: native_affine_contract(),
        convolution_weight_dtype: MlxDtype::BFloat16,
        normalization_weight_dtype: MlxDtype::BFloat16,
        output_gate_projection: native_affine_contract(),
        output_projection: native_affine_contract(),
    };
    assert_eq!(
        linear_attention_dtypes(&bfloat16_linear_flow).expect("bf16 linear attention"),
        (
            Qwen3_5AstroDecoderStateCacheLayerDtypes::LinearAttention {
                convolution: AstroDecoderStateCacheTensorDtype::BFloat16,
            },
            MlxDtype::BFloat16
        )
    );

    let mixed_linear_flow = LinearAttentionDtypeFlow {
        normalized_input_dtype: MlxDtype::Float16,
        invariant_scale_dtype: MlxDtype::BFloat16,
        input_queries_keys_values_projection: quantized_affine_contract(
            MlxDtype::Float16,
            MlxDtype::Float16,
        ),
        convolution_weight_dtype: MlxDtype::BFloat16,
        normalization_weight_dtype: MlxDtype::BFloat16,
        output_gate_projection: native_affine_contract(),
        output_projection: native_affine_contract(),
    };
    assert_eq!(
        linear_attention_dtypes(&mixed_linear_flow).expect("mixed linear attention"),
        (
            Qwen3_5AstroDecoderStateCacheLayerDtypes::LinearAttention {
                convolution: AstroDecoderStateCacheTensorDtype::Float16,
            },
            MlxDtype::Float32
        )
    );

    let full_attention_flow = FullAttentionDtypeFlow {
        normalized_input_dtype: MlxDtype::BFloat16,
        query_projection: native_affine_contract(),
        query_normalization_weight_dtype: MlxDtype::BFloat16,
        key_projection: quantized_affine_contract(MlxDtype::Float32, MlxDtype::Float32),
        key_normalization_weight_dtype: MlxDtype::BFloat16,
        value_projection: native_affine_contract(),
        output_projection: native_affine_contract(),
    };
    assert_eq!(
        full_attention_dtypes(&full_attention_flow).expect("full attention"),
        (
            Qwen3_5AstroDecoderStateCacheLayerDtypes::FullAttention {
                keys: AstroDecoderStateCacheTensorDtype::Float32,
                values: AstroDecoderStateCacheTensorDtype::BFloat16,
            },
            MlxDtype::Float32
        )
    );
}

#[test]
fn should_derive_float16_pack_linear_attention_dtypes_and_reject_non_floating_scales() {
    for (invariant_scale_dtype, expected_output_dtype) in [
        (MlxDtype::Float16, MlxDtype::Float16),
        (MlxDtype::BFloat16, MlxDtype::Float32),
        (MlxDtype::Float32, MlxDtype::Float32),
    ] {
        let (cache_dtypes, output_dtype) =
            linear_attention_dtypes(&float16_pack_linear_attention_flow(invariant_scale_dtype))
                .expect("float16 pack linear attention");
        assert_eq!(
            cache_dtypes,
            Qwen3_5AstroDecoderStateCacheLayerDtypes::LinearAttention {
                convolution: AstroDecoderStateCacheTensorDtype::Float16,
            }
        );
        assert_eq!(output_dtype, expected_output_dtype);
    }
    assert_invalid_input_description(
        linear_attention_dtypes(&float16_pack_linear_attention_flow(MlxDtype::Int32)),
        "decoder dtype flow encountered an unsupported MLX dtype",
    );
}

#[test]
fn should_derive_dense_mlp_and_mixture_of_experts_output_dtypes() {
    let dense_flow = DenseMlpDtypeFlow {
        normalized_attention_dtype: MlxDtype::Float16,
        gate_projection: native_affine_contract(),
        up_projection: native_affine_contract(),
        down_projection: quantized_affine_contract(MlxDtype::Float32, MlxDtype::Float32),
    };
    assert_eq!(
        dense_mlp_output_dtype(&dense_flow).expect("dense mlp"),
        MlxDtype::Float32
    );

    let float16_expert_plan =
        affine_expert_layer_plan(SafetensorsDtype::Float16, SafetensorsDtype::Float16);
    assert_eq!(
        expert_projection_output_dtype(MlxDtype::Float16, &float16_expert_plan, "gate_proj")
            .expect("expert projection"),
        MlxDtype::Float16
    );

    let mixed_moe_flow = MixtureOfExpertsDtypeFlow {
        normalized_attention_dtype: MlxDtype::Float16,
        shared_expert_gate_projection: native_affine_contract(),
        shared_expert_up_projection: native_affine_contract(),
        shared_expert_down_projection: native_affine_contract(),
        shared_expert_output_gate_projection: native_affine_contract(),
    };
    assert_eq!(
        mixture_of_experts_output_dtype(&mixed_moe_flow, &float16_expert_plan).expect("mixed moe"),
        MlxDtype::Float32
    );

    let bfloat16_moe_flow = MixtureOfExpertsDtypeFlow {
        normalized_attention_dtype: MlxDtype::BFloat16,
        ..mixed_moe_flow
    };
    assert_eq!(
        mixture_of_experts_output_dtype(&bfloat16_moe_flow, &unquantized_expert_layer_plan())
            .expect("bfloat16 unquantized moe"),
        MlxDtype::BFloat16
    );
}

#[test]
fn should_reject_missing_or_non_floating_expert_affine_parameters() {
    let mut plan_missing_biases =
        affine_expert_layer_plan(SafetensorsDtype::Float16, SafetensorsDtype::Float16);
    plan_missing_biases
        .tensor_sources
        .retain(|tensor_source| tensor_source.parameter_name != "biases");
    assert_invalid_input_description(
        expert_parameter_dtype(&plan_missing_biases, "gate_proj", "biases"),
        "expert layer plan is missing an affine parameter dtype",
    );

    let non_floating_scale_plan =
        affine_expert_layer_plan(SafetensorsDtype::Int32, SafetensorsDtype::Float16);
    assert_invalid_input_description(
        expert_parameter_dtype(&non_floating_scale_plan, "gate_proj", "scales"),
        "expert affine parameter has a non-floating dtype",
    );
}
