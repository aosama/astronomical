//! Multi-shard and Expert Atlas resident binding for `qwen35-moe`, reusing
//! `qwen_format::decoder::{hybrid_binding, hybrid_layout_derivation}`.

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheLayout;
use engine_core::expert_paging::QuantizedExpertLayerPlan;
use mlx_bridge::MlxDtype;
use model_primitives::PerformanceAttribution;
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::decoder::astro_decoder_state_cache_dtype_flow::{
    AffineDtypeContract, MixtureOfExpertsDtypeFlow, embedding_output_dtype,
    mixture_of_experts_output_dtype, promote_floating_dtypes,
};
use qwen_format::decoder::astro_decoder_state_cache_layout::qwen3_5_astro_decoder_state_cache_layout;
use qwen_format::decoder::hybrid_binding::{
    BoundHybridArtifact, HybridLayerBindingContext, QwenTensorReader,
    bind_hybrid_layer_norms_and_attention, bind_owned_affine_module,
    load_and_bind_hybrid_qwen_artifact,
};
use qwen_format::decoder::hybrid_layout_derivation::{
    hybrid_attention_dtype_inputs_from_weights, hybrid_attention_layer_dtypes,
    owned_affine_dtype_contract, projection_affine_dtype_contract,
};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::hybrid_weights::fuse_all_hybrid_layers;

use super::fusion::{FusedProjectionCounts, fuse_decoder_layer_shared_projections};
use super::layer_weights::{
    MoeDecoderLayerWeights, MoeFeedForwardWeights, MoeModelWeights, MoeRouterGateWeights,
};
use super::projection::MoeProjection;
use crate::artifact::ValidatedQwen35MoeArtifact;

/// Complete bound resident payload for a native 1-lane sparse MoE Qwen 3.5 model.
pub type BoundMoeArtifact =
    BoundHybridArtifact<MoeProjection, MoeDecoderLayerWeights, FusedProjectionCounts>;

/// Binds non-expert tensors from validated shards (or the Atlas resident
/// bundle), optionally loads safetensors vision, fuses sibling attention
/// projections, and derives the exact `AstroDecoderStateCacheLayout`.
pub fn bind_moe_artifact(
    runtime: &MlxRuntime,
    validated_artifact: &mut ValidatedQwen35MoeArtifact,
    layer_plans: &[QuantizedExpertLayerPlan],
    should_bind_vision_weights: bool,
    kv_growth_tokens: usize,
    _attribution: &mut PerformanceAttribution,
) -> Result<BoundMoeArtifact, TextExecutionError> {
    let (loaded, scaffold, raw_hf_offsets) = load_and_bind_hybrid_qwen_artifact(
        runtime,
        validated_artifact,
        should_bind_vision_weights,
        "validated qwen3_5_moe vision artifact lacks vision_config",
        MoeProjection::named,
        bind_decoder_layer,
    )?;
    let mut weights = MoeModelWeights::from_scaffold(scaffold, raw_hf_offsets, loaded.shard_maps);
    let fused_projection_counts = fuse_all_hybrid_layers(
        runtime,
        &mut weights.decoder_layer_weights,
        fuse_decoder_layer_shared_projections,
    )?;
    let astro_decoder_state_cache_layout =
        derive_moe_cache_layout(&loaded.config, &weights, layer_plans, kv_growth_tokens)?;
    Ok(BoundMoeArtifact::new(
        loaded.config,
        weights,
        loaded.vision_model,
        fused_projection_counts,
        astro_decoder_state_cache_layout,
    ))
}

fn bind_decoder_layer(
    ctx: &HybridLayerBindingContext<'_>,
) -> Result<MoeDecoderLayerWeights, TextExecutionError> {
    let (input_normalization_weight, post_attention_normalization_weight, attention_weights) =
        bind_hybrid_layer_norms_and_attention(ctx, MoeProjection::named)?;
    let moe_weights = bind_moe_feed_forward(ctx.reader, ctx.config, ctx.layer_prefix)?;
    Ok(MoeDecoderLayerWeights {
        input_normalization_weight,
        post_attention_normalization_weight,
        attention_weights,
        moe_weights,
    })
}

pub(crate) fn bind_moe_feed_forward(
    reader: &dyn QwenTensorReader,
    config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<MoeFeedForwardWeights, TextExecutionError> {
    let mlp = format!("{layer_prefix}.mlp");
    let gate_module = format!("{mlp}.gate");
    let router_projection = if reader.contains(&format!("{gate_module}.scales")) {
        MoeRouterGateWeights::Affine(bind_owned_affine_module(reader, config, &gate_module)?)
    } else {
        MoeRouterGateWeights::Unquantized(reader.take_tensor(&format!("{gate_module}.weight"))?)
    };
    Ok(MoeFeedForwardWeights {
        router_projection,
        shared_expert_gate_projection: bind_owned_affine_module(
            reader,
            config,
            &format!("{mlp}.shared_expert.gate_proj"),
        )?,
        shared_expert_up_projection: bind_owned_affine_module(
            reader,
            config,
            &format!("{mlp}.shared_expert.up_proj"),
        )?,
        shared_expert_down_projection: bind_owned_affine_module(
            reader,
            config,
            &format!("{mlp}.shared_expert.down_proj"),
        )?,
        shared_expert_output_gate_projection: bind_owned_affine_module(
            reader,
            config,
            &format!("{mlp}.shared_expert_gate"),
        )?,
    })
}

fn derive_moe_cache_layout(
    config: &Qwen3_5Config,
    weights: &MoeModelWeights,
    layer_plans: &[QuantizedExpertLayerPlan],
    kv_growth_tokens: usize,
) -> Result<AstroDecoderStateCacheLayout, TextExecutionError> {
    let mut activation_dtype =
        embedding_output_dtype(&owned_affine_dtype_contract(&weights.embedding_weights))?;
    let mut layer_dtypes = Vec::with_capacity(weights.decoder_layer_weights.len());
    for (layer_index, layer) in weights.decoder_layer_weights.iter().enumerate() {
        let norm_input =
            promote_floating_dtypes(activation_dtype, layer.input_normalization_weight.dtype())?;
        let attention_inputs =
            hybrid_attention_dtype_inputs_from_weights(&layer.attention_weights, proj_contract);
        let (cache_dtypes, attn_out) = hybrid_attention_layer_dtypes(norm_input, &attention_inputs)
            .map_err(
                |description| TextExecutionError::InvalidAstroDecoderStateCacheLayout {
                    description,
                },
            )?;
        let residual = promote_floating_dtypes(activation_dtype, attn_out)?;
        let norm_attn =
            promote_floating_dtypes(residual, layer.post_attention_normalization_weight.dtype())?;
        let expert_plan = layer_plans
            .get(layer_index)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
        let mlp_out = mixture_of_experts_output_dtype(
            &MixtureOfExpertsDtypeFlow {
                normalized_attention_dtype: norm_attn,
                shared_expert_gate_projection: owned_affine_dtype_contract(
                    &layer.moe_weights.shared_expert_gate_projection,
                ),
                shared_expert_up_projection: owned_affine_dtype_contract(
                    &layer.moe_weights.shared_expert_up_projection,
                ),
                shared_expert_down_projection: owned_affine_dtype_contract(
                    &layer.moe_weights.shared_expert_down_projection,
                ),
                shared_expert_output_gate_projection: owned_affine_dtype_contract(
                    &layer.moe_weights.shared_expert_output_gate_projection,
                ),
            },
            expert_plan,
        )?;
        activation_dtype = promote_floating_dtypes(residual, mlp_out)?;
        layer_dtypes.push(cache_dtypes);
    }
    qwen3_5_astro_decoder_state_cache_layout(config, kv_growth_tokens, &layer_dtypes).map_err(
        |err| TextExecutionError::InvalidAstroDecoderStateCacheLayout {
            description: err.to_string(),
        },
    )
}

fn proj_contract(projection: &MoeProjection) -> AffineDtypeContract {
    projection_affine_dtype_contract(projection.bound(), MlxDtype::BFloat16)
}
