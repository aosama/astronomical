//! Multi-shard binding for native dense Qwen 3.5 artifacts (`qwen3_5`),
//! reusing `qwen_format::decoder::{hybrid_binding, hybrid_layout_derivation}`.

use std::collections::HashMap;

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::PerformanceAttribution;
use qwen_format::configuration::Qwen3_5Config;
use qwen_format::decoder::hybrid_binding::{
    BoundHybridArtifact, HybridLayerBindingContext, QwenMapTensorReader, QwenTensorReader,
    bind_hybrid_layer_norms_and_attention, bind_owned_affine_module,
    load_and_bind_hybrid_qwen_artifact,
};
use qwen_format::decoder::hybrid_layout_derivation::{self as layout, AffineDtypeContract};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;
use text_generation::layers::hybrid_weights::fuse_all_hybrid_layers;

use super::fusion::{FusedProjectionCounts, fuse_decoder_layer_shared_projections};
use super::layer_weights::{DenseDecoderLayerWeights, DenseMlpWeights, DenseModelWeights};
use super::projection::DenseProjection;
use crate::artifact::ValidatedQwen35DenseArtifact;

/// Complete bound native dense Qwen 3.5 runtime payload.
pub type BoundDenseArtifact =
    BoundHybridArtifact<DenseProjection, DenseDecoderLayerWeights, FusedProjectionCounts>;

/// Binds validated shards into `DenseModelWeights`, optionally loads the
/// safetensors vision tower, fuses native sibling projections, and derives
/// the exact `AstroDecoderStateCacheLayout`.
pub fn bind_dense_artifact(
    runtime: &MlxRuntime,
    validated_artifact: &mut ValidatedQwen35DenseArtifact,
    should_bind_vision_weights: bool,
    kv_growth_tokens: usize,
    _performance_attribution: &mut PerformanceAttribution,
) -> Result<BoundDenseArtifact, TextExecutionError> {
    let (loaded, scaffold, raw_hf_offsets) = load_and_bind_hybrid_qwen_artifact(
        runtime,
        validated_artifact,
        should_bind_vision_weights,
        "validated dense Qwen3.5 vision artifact lacks vision_config",
        DenseProjection::named,
        bind_decoder_layer_with,
    )?;
    let mut weights = DenseModelWeights::from_scaffold(scaffold, raw_hf_offsets, loaded.shard_maps);
    let fused_projection_counts = fuse_all_hybrid_layers(
        runtime,
        &mut weights.decoder_layer_weights,
        fuse_decoder_layer_shared_projections,
    )?;
    let astro_decoder_state_cache_layout = layout::derive_hybrid_decoder_state_layout_from_layers(
        &loaded.config,
        &weights.embedding_weights,
        &weights.decoder_layer_weights,
        kv_growth_tokens,
        dense_layer_dtype_inputs,
    )
    .map_err(
        |description| TextExecutionError::InvalidAstroDecoderStateCacheLayout { description },
    )?;
    Ok(BoundDenseArtifact::new(
        loaded.config,
        weights,
        loaded.vision_model,
        fused_projection_counts,
        astro_decoder_state_cache_layout,
    ))
}

/// Binds one decoder layer from a pre-loaded tensor map (used by SSD dense
/// layer streaming).
pub fn bind_dense_decoder_layer_from_tensors(
    runtime: &MlxRuntime,
    config: &Qwen3_5Config,
    layer_index: usize,
    raw_hf_offsets: bool,
    mut tensors: HashMap<String, MlxArray>,
) -> Result<DenseDecoderLayerWeights, TextExecutionError> {
    let layer_prefix = format!("language_model.model.layers.{layer_index}");
    let reader = QwenMapTensorReader(&mut tensors);
    let ctx = HybridLayerBindingContext {
        runtime,
        reader: &reader,
        config,
        layer_index,
        layer_prefix: &layer_prefix,
        raw_hf_offsets,
    };
    bind_decoder_layer_with(&ctx)
}

fn bind_decoder_layer_with(
    ctx: &HybridLayerBindingContext<'_>,
) -> Result<DenseDecoderLayerWeights, TextExecutionError> {
    let (input_normalization_weight, post_attention_normalization_weight, attention_weights) =
        bind_hybrid_layer_norms_and_attention(ctx, DenseProjection::named)?;
    let mlp_weights = bind_dense_mlp(ctx.reader, ctx.config, ctx.layer_prefix)?;
    Ok(DenseDecoderLayerWeights {
        input_normalization_weight,
        post_attention_normalization_weight,
        attention_weights,
        mlp_weights,
    })
}

fn bind_dense_mlp(
    reader: &dyn QwenTensorReader,
    config: &Qwen3_5Config,
    layer_prefix: &str,
) -> Result<DenseMlpWeights, TextExecutionError> {
    let mlp = format!("{layer_prefix}.mlp");
    let proj = |suffix: &str| {
        let name = format!("{mlp}.{suffix}");
        Ok::<DenseProjection, TextExecutionError>(DenseProjection::named(
            &name,
            bind_owned_affine_module(reader, config, &name)?,
        ))
    };
    Ok(DenseMlpWeights {
        gate_projection: proj("gate_proj")?,
        up_projection: proj("up_proj")?,
        down_projection: proj("down_proj")?,
        fused_gate_up_projection: None,
    })
}

fn dense_layer_dtype_inputs(layer: &DenseDecoderLayerWeights) -> layout::HybridLayerDtypeInputs {
    let gate_up = layer
        .mlp_weights
        .fused_gate_up_projection
        .as_ref()
        .map_or_else(
            || proj_contract(&layer.mlp_weights.gate_projection),
            |f| proj_contract(&f.combined),
        );
    layout::HybridLayerDtypeInputs {
        input_normalization_weight_dtype: layer.input_normalization_weight.dtype(),
        post_attention_normalization_weight_dtype: layer
            .post_attention_normalization_weight
            .dtype(),
        attention: layout::hybrid_attention_dtype_inputs_from_weights(
            &layer.attention_weights,
            proj_contract,
        ),
        gate_contract: gate_up,
        up_contract: gate_up,
        down_contract: proj_contract(&layer.mlp_weights.down_projection),
    }
}

fn proj_contract(proj: &DenseProjection) -> AffineDtypeContract {
    layout::projection_affine_dtype_contract(proj.bound(), MlxDtype::BFloat16)
}
