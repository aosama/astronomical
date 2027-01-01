//! Shared `AstroDecoderStateCacheLayout` derivation for 1-lane hybrid Qwen
//! models (`qwen35-dense` and `prism-ternary`).

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use mlx_bridge::MlxDtype;
use model_primitives::affine_concatenation::OwnedAffineWeights;

pub use super::astro_decoder_state_cache_dtype_flow::AffineDtypeContract;
use super::astro_decoder_state_cache_dtype_flow::{
    DenseMlpDtypeFlow, FullAttentionDtypeFlow, LinearAttentionDtypeFlow, dense_mlp_output_dtype,
    embedding_output_dtype, full_attention_dtypes, linear_attention_dtypes,
    promote_floating_dtypes,
};
use super::astro_decoder_state_cache_layout::qwen3_5_astro_decoder_state_cache_layout;
use crate::configuration::Qwen3_5Config;

/// Extracts the [`AffineDtypeContract`] from quantized scale/bias dtypes.
#[must_use]
pub const fn quantized_affine_dtype_contract(
    scales: MlxDtype,
    biases: MlxDtype,
) -> AffineDtypeContract {
    AffineDtypeContract::Quantized { scales, biases }
}

/// Extracts the [`AffineDtypeContract`] from an optional [`OwnedAffineWeights`]
/// matrix, falling back to quantized `fallback_dtype` for register-ordered
/// projections.
#[must_use]
pub fn projection_affine_dtype_contract(
    weights: Option<&OwnedAffineWeights>,
    fallback_dtype: MlxDtype,
) -> AffineDtypeContract {
    match weights {
        Some(weights) => owned_affine_dtype_contract(weights),
        None => quantized_affine_dtype_contract(fallback_dtype, fallback_dtype),
    }
}

/// Extracts the [`AffineDtypeContract`] from an [`OwnedAffineWeights`] matrix.
#[must_use]
pub fn owned_affine_dtype_contract(weights: &OwnedAffineWeights) -> AffineDtypeContract {
    match weights {
        OwnedAffineWeights::Quantized {
            quantization_scales,
            quantization_biases,
            ..
        } => quantized_affine_dtype_contract(
            quantization_scales.dtype(),
            quantization_biases.dtype(),
        ),
        OwnedAffineWeights::Unquantized { weight } => AffineDtypeContract::Native {
            weight: weight.dtype(),
        },
    }
}

/// Plain dtype inputs describing one 1-lane hybrid decoder layer for cache
/// layout derivation.
pub enum HybridAttentionDtypeInputs {
    Linear {
        invariant_scale_dtype: MlxDtype,
        qkv_contract: AffineDtypeContract,
        convolution_weight_dtype: MlxDtype,
        normalization_weight_dtype: MlxDtype,
        output_gate_contract: AffineDtypeContract,
        output_projection_contract: AffineDtypeContract,
    },
    Full {
        query_contract: AffineDtypeContract,
        query_normalization_weight_dtype: MlxDtype,
        key_contract: AffineDtypeContract,
        key_normalization_weight_dtype: MlxDtype,
        value_contract: AffineDtypeContract,
        output_projection_contract: AffineDtypeContract,
    },
}

/// Convenience builder for a single decoder layer's linear-attention dtypes.
#[must_use]
pub fn hybrid_linear_layer_dtype_inputs(
    input_norm: MlxDtype,
    post_attn_norm: MlxDtype,
    invariant_scale_dtype: MlxDtype,
    (qkv_contract, conv_dtype, norm_dtype, z_contract, out_contract): (
        AffineDtypeContract,
        MlxDtype,
        MlxDtype,
        AffineDtypeContract,
        AffineDtypeContract,
    ),
    (gate_contract, up_contract, down_contract): (
        AffineDtypeContract,
        AffineDtypeContract,
        AffineDtypeContract,
    ),
) -> HybridLayerDtypeInputs {
    HybridLayerDtypeInputs {
        input_normalization_weight_dtype: input_norm,
        post_attention_normalization_weight_dtype: post_attn_norm,
        attention: HybridAttentionDtypeInputs::Linear {
            invariant_scale_dtype,
            qkv_contract,
            convolution_weight_dtype: conv_dtype,
            normalization_weight_dtype: norm_dtype,
            output_gate_contract: z_contract,
            output_projection_contract: out_contract,
        },
        gate_contract,
        up_contract,
        down_contract,
    }
}

/// Convenience builder for a single decoder layer's full-attention dtypes.
#[must_use]
pub fn hybrid_full_layer_dtype_inputs(
    input_norm: MlxDtype,
    post_attn_norm: MlxDtype,
    (q_contract, q_norm_dtype, k_contract, k_norm_dtype, v_contract, out_contract): (
        AffineDtypeContract,
        MlxDtype,
        AffineDtypeContract,
        MlxDtype,
        AffineDtypeContract,
        AffineDtypeContract,
    ),
    (gate_contract, up_contract, down_contract): (
        AffineDtypeContract,
        AffineDtypeContract,
        AffineDtypeContract,
    ),
) -> HybridLayerDtypeInputs {
    HybridLayerDtypeInputs {
        input_normalization_weight_dtype: input_norm,
        post_attention_normalization_weight_dtype: post_attn_norm,
        attention: HybridAttentionDtypeInputs::Full {
            query_contract: q_contract,
            query_normalization_weight_dtype: q_norm_dtype,
            key_contract: k_contract,
            key_normalization_weight_dtype: k_norm_dtype,
            value_contract: v_contract,
            output_projection_contract: out_contract,
        },
        gate_contract,
        up_contract,
        down_contract,
    }
}

/// Plain dtype inputs for one complete 1-lane hybrid decoder layer.
pub struct HybridLayerDtypeInputs {
    pub input_normalization_weight_dtype: MlxDtype,
    pub post_attention_normalization_weight_dtype: MlxDtype,
    pub attention: HybridAttentionDtypeInputs,
    pub gate_contract: AffineDtypeContract,
    pub up_contract: AffineDtypeContract,
    pub down_contract: AffineDtypeContract,
}

/// Propagates floating-point activation dtypes through every decoder layer
/// produced by `describe_layer` and builds the exact
/// [`AstroDecoderStateCacheLayout`].
pub fn derive_hybrid_decoder_state_layout_from_layers<'layer, L>(
    config: &Qwen3_5Config,
    embedding: &OwnedAffineWeights,
    layers: &'layer [L],
    kv_growth_tokens: usize,
    mut describe_layer: impl FnMut(&'layer L) -> HybridLayerDtypeInputs,
) -> Result<AstroDecoderStateCacheLayout, String> {
    let layer_inputs: Vec<_> = layers.iter().map(&mut describe_layer).collect();
    derive_hybrid_decoder_state_layout(
        config,
        &owned_affine_dtype_contract(embedding),
        &layer_inputs,
        kv_growth_tokens,
    )
}

/// Computes `(cache_dtypes, attention_output_dtype)` for one hybrid attention
/// layer given its normalized input dtype and [`HybridAttentionDtypeInputs`].
pub fn hybrid_attention_layer_dtypes(
    norm_input_dtype: MlxDtype,
    attention: &HybridAttentionDtypeInputs,
) -> Result<(super::Qwen3_5AstroDecoderStateCacheLayerDtypes, MlxDtype), String> {
    match attention {
        HybridAttentionDtypeInputs::Linear {
            invariant_scale_dtype,
            qkv_contract,
            convolution_weight_dtype,
            normalization_weight_dtype,
            output_gate_contract,
            output_projection_contract,
        } => linear_attention_dtypes(&LinearAttentionDtypeFlow {
            normalized_input_dtype: norm_input_dtype,
            invariant_scale_dtype: *invariant_scale_dtype,
            input_queries_keys_values_projection: *qkv_contract,
            convolution_weight_dtype: *convolution_weight_dtype,
            normalization_weight_dtype: *normalization_weight_dtype,
            output_gate_projection: *output_gate_contract,
            output_projection: *output_projection_contract,
        })
        .map_err(|err| err.to_string()),
        HybridAttentionDtypeInputs::Full {
            query_contract,
            query_normalization_weight_dtype,
            key_contract,
            key_normalization_weight_dtype,
            value_contract,
            output_projection_contract,
        } => full_attention_dtypes(&FullAttentionDtypeFlow {
            normalized_input_dtype: norm_input_dtype,
            query_projection: *query_contract,
            query_normalization_weight_dtype: *query_normalization_weight_dtype,
            key_projection: *key_contract,
            key_normalization_weight_dtype: *key_normalization_weight_dtype,
            value_projection: *value_contract,
            output_projection: *output_projection_contract,
        })
        .map_err(|err| err.to_string()),
    }
}

/// Builds [`HybridAttentionDtypeInputs`] from generic hybrid attention weights
/// using `proj_contract` to resolve each projection's affine dtype contract.
pub fn hybrid_attention_dtype_inputs_from_weights<P, LL, FL>(
    attention: &text_generation::layers::hybrid_weights::HybridAttentionWeights<P, LL, FL>,
    proj_contract: impl Fn(&P) -> AffineDtypeContract,
) -> HybridAttentionDtypeInputs {
    use text_generation::layers::hybrid_weights::HybridAttentionWeights;
    match attention {
        HybridAttentionWeights::Linear(linear) => {
            let qkv = linear.fused_input_projections.as_ref().map_or_else(
                || proj_contract(&linear.qkv_projection),
                |f| proj_contract(&f.combined),
            );
            let gate = linear.fused_input_projections.as_ref().map_or_else(
                || proj_contract(&linear.output_gate_projection),
                |f| proj_contract(&f.combined),
            );
            HybridAttentionDtypeInputs::Linear {
                invariant_scale_dtype: MlxDtype::BFloat16,
                qkv_contract: qkv,
                convolution_weight_dtype: linear.convolution_weight.dtype(),
                normalization_weight_dtype: linear.normalization_weight.dtype(),
                output_gate_contract: gate,
                output_projection_contract: proj_contract(&linear.output_projection),
            }
        }
        HybridAttentionWeights::Full(full) => {
            let qkv = full.fused_qkv_projection.as_ref().map_or_else(
                || proj_contract(&full.query_projection),
                |f| proj_contract(&f.combined),
            );
            HybridAttentionDtypeInputs::Full {
                query_contract: qkv,
                query_normalization_weight_dtype: full.query_normalization_weight.dtype(),
                key_contract: qkv,
                key_normalization_weight_dtype: full.key_normalization_weight.dtype(),
                value_contract: qkv,
                output_projection_contract: proj_contract(&full.output_projection),
            }
        }
    }
}

/// Propagates floating-point activation dtypes through every decoder layer and
/// builds the exact [`AstroDecoderStateCacheLayout`].
pub fn derive_hybrid_decoder_state_layout(
    config: &Qwen3_5Config,
    embedding_contract: &AffineDtypeContract,
    layers: &[HybridLayerDtypeInputs],
    kv_growth_tokens: usize,
) -> Result<AstroDecoderStateCacheLayout, String> {
    let mut activation_dtype =
        embedding_output_dtype(embedding_contract).map_err(|err| err.to_string())?;
    let mut layer_dtypes = Vec::with_capacity(layers.len());
    for layer in layers {
        let norm_input =
            promote_floating_dtypes(activation_dtype, layer.input_normalization_weight_dtype)
                .map_err(|err| err.to_string())?;
        let (cache_dtypes, attn_out) = hybrid_attention_layer_dtypes(norm_input, &layer.attention)?;
        let residual =
            promote_floating_dtypes(activation_dtype, attn_out).map_err(|err| err.to_string())?;
        let norm_attn =
            promote_floating_dtypes(residual, layer.post_attention_normalization_weight_dtype)
                .map_err(|err| err.to_string())?;
        let mlp_out = dense_mlp_output_dtype(&DenseMlpDtypeFlow {
            normalized_attention_dtype: norm_attn,
            gate_projection: layer.gate_contract,
            up_projection: layer.up_contract,
            down_projection: layer.down_contract,
        })
        .map_err(|err| err.to_string())?;
        activation_dtype =
            promote_floating_dtypes(residual, mlp_out).map_err(|err| err.to_string())?;
        layer_dtypes.push(cache_dtypes);
    }
    qwen3_5_astro_decoder_state_cache_layout(config, kv_growth_tokens, &layer_dtypes)
        .map_err(|err| err.to_string())
}
