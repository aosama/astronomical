//! Decoder-layer and draft-tree dispatch helpers for 1-lane hybrid models,
//! split out of `hybrid_forward` to keep each module focused and concise.

use engine_core::astro_decoder_state_cache::AstroDecoderStateCacheState;
use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;

use super::hybrid_forward::{
    HybridProjectionModel, finish_gdn_projection, forward_hybrid_mlp, pair_state,
    project_and_rotate_hybrid_full_qkv, project_hybrid_linear_inputs,
};
use super::hybrid_model::{
    GdnLayerParameters, forward_hybrid_decoder_layer_with, run_hybrid_full_attention_sdpa,
    run_hybrid_linear_attention_core, run_hybrid_tree_full_attention_sdpa,
};
use super::hybrid_weights::{
    HybridAttentionWeights, HybridDecoderLayerWeights, HybridFullAttentionWeights,
};
use super::tree_layer_rows::TreeLayerRows;
use crate::AstroSsdPromptCacheBoundaryCheckpointCollector;
use crate::execution_error::TextExecutionError;
use crate::speculative::hybrid_tree::{HybridTreeInputs, run_hybrid_tree_linear_attention_core};

/// Borrowed norm weights and attention block for one 1-lane hybrid decoder
/// layer.
pub struct HybridLayerRef<'layer, P, LL, FL> {
    pub input_norm: &'layer MlxArray,
    pub post_attn_norm: &'layer MlxArray,
    pub attention: &'layer HybridAttentionWeights<P, LL, FL>,
}

/// Runs one 1-lane hybrid decoder layer with caller-supplied full-attention
/// QKV projection/rotation and feed-forward callbacks (shared by dense and MoE
/// hybrid families).
#[allow(clippy::too_many_arguments)]
pub fn forward_hybrid_decoder_layer_custom<M: HybridProjectionModel + ?Sized>(
    model: &M,
    hidden_states: &MlxArray,
    layer: HybridLayerRef<'_, M::Projection, M::LinearLayout, M::FullLayout>,
    token_count: i32,
    layer_index: usize,
    layer_state: &mut AstroDecoderStateCacheState,
    boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    attribution: &mut PerformanceAttribution,
    mismatch_message: &'static str,
    project_full_qkv: impl FnOnce(
        &MlxArray,
        &HybridFullAttentionWeights<M::Projection, M::FullLayout>,
    ) -> Result<
        (MlxArray, MlxArray, MlxArray, MlxArray),
        TextExecutionError,
    >,
    forward_ffn: impl FnOnce(
        &MlxArray,
        &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError>,
) -> Result<MlxArray, TextExecutionError> {
    let eps = model.hybrid_config().rms_norm_epsilon;
    let norm_input = model
        .runtime()
        .rms_norm(hidden_states, layer.input_norm, eps)?;
    let (linear_pair, full_pair) =
        pair_state(layer.attention, layer_state, layer_index, mismatch_message)?;
    let attn_out = if let Some((linear, convolution, recurrent)) = linear_pair {
        let projected = project_hybrid_linear_inputs(model, &norm_input, linear, token_count)?;
        let rec_out = run_hybrid_linear_attention_core(
            model.runtime(),
            model.hybrid_kernels(),
            model.hybrid_config(),
            &projected,
            GdnLayerParameters {
                convolution_weight: &linear.convolution_weight,
                decay_rate_logarithm: &linear.decay_rate_logarithm,
                decay_interval_bias: &linear.decay_interval_bias,
            },
            token_count,
            layer_index,
            convolution,
            recurrent,
            boundary_collector,
            attribution,
        )?;
        finish_gdn_projection(model, &rec_out, &projected, linear, token_count)?
    } else if let Some((full, kv_state)) = full_pair {
        let (rq, rk, tv, gate) = project_full_qkv(&norm_input, full)?;
        let gated = run_hybrid_full_attention_sdpa(
            model.runtime(),
            model.hybrid_kernels(),
            model.hybrid_config(),
            &rq,
            &rk,
            &tv,
            &gate,
            kv_state,
        )?;
        model.project_single(&gated, &full.output_projection)?
    } else {
        unreachable!("pair_state always yields linear or full");
    };
    let attn_residual = model.runtime().add(hidden_states, &attn_out)?;
    let norm_attn = model
        .runtime()
        .rms_norm(&attn_residual, layer.post_attn_norm, eps)?;
    let mlp_out = forward_ffn(&norm_attn, attribution)?;
    Ok(model.runtime().add(&attn_residual, &mlp_out)?)
}

/// Runs one 1-lane hybrid draft-tree decoder layer with caller-supplied
/// full-attention QKV projection/rotation and feed-forward callbacks.
#[allow(clippy::too_many_arguments)]
pub fn forward_hybrid_tree_decoder_layer_custom<M: HybridProjectionModel + ?Sized>(
    model: &M,
    hidden_states: &MlxArray,
    layer: HybridLayerRef<'_, M::Projection, M::LinearLayout, M::FullLayout>,
    inputs: &HybridTreeInputs,
    context_offset: i32,
    layer_index: usize,
    layer_state: &mut AstroDecoderStateCacheState,
    mismatch_message: &'static str,
    project_full_qkv: impl FnOnce(
        &MlxArray,
        &HybridFullAttentionWeights<M::Projection, M::FullLayout>,
    ) -> Result<
        (MlxArray, MlxArray, MlxArray, MlxArray),
        TextExecutionError,
    >,
    forward_ffn: impl FnOnce(&MlxArray) -> Result<MlxArray, TextExecutionError>,
) -> Result<(MlxArray, TreeLayerRows), TextExecutionError> {
    let eps = model.hybrid_config().rms_norm_epsilon;
    forward_hybrid_decoder_layer_with(
        model.runtime(),
        hidden_states,
        layer.input_norm,
        layer.post_attn_norm,
        eps,
        |norm_input| {
            let (linear_pair, full_pair) =
                pair_state(layer.attention, layer_state, layer_index, mismatch_message)?;
            if let Some((linear, convolution, recurrent)) = linear_pair {
                let projected =
                    project_hybrid_linear_inputs(model, norm_input, linear, inputs.row_count)?;
                let (rec_out, keys, decays, deltas) = run_hybrid_tree_linear_attention_core(
                    model.runtime(),
                    model.hybrid_kernels(),
                    model.hybrid_config(),
                    inputs,
                    &projected,
                    GdnLayerParameters {
                        convolution_weight: &linear.convolution_weight,
                        decay_rate_logarithm: &linear.decay_rate_logarithm,
                        decay_interval_bias: &linear.decay_interval_bias,
                    },
                    convolution,
                    recurrent,
                )?;
                let out =
                    finish_gdn_projection(model, &rec_out, &projected, linear, inputs.row_count)?;
                Ok((
                    out,
                    TreeLayerRows::LinearAttention {
                        mixed_queries_keys_values: projected.mixed_qkv,
                        keys,
                        decays,
                        deltas,
                    },
                ))
            } else if let Some((full, kv_state)) = full_pair {
                let (rq, rk, tv, gate) = project_full_qkv(norm_input, full)?;
                let gated = run_hybrid_tree_full_attention_sdpa(
                    model.runtime(),
                    model.hybrid_kernels(),
                    model.hybrid_config(),
                    &inputs.tree_rows,
                    &inputs.row_chains,
                    context_offset,
                    &rq,
                    &rk,
                    &tv,
                    &gate,
                    kv_state,
                )?;
                let out = model.project_single(&gated, &full.output_projection)?;
                Ok((
                    out,
                    TreeLayerRows::FullAttention {
                        rotated_keys: rk,
                        transposed_values: tv,
                    },
                ))
            } else {
                unreachable!("pair_state always yields linear or full");
            }
        },
        forward_ffn,
    )
}

/// Runs one complete 1-lane hybrid decoder layer.
#[allow(clippy::too_many_arguments)]
pub fn forward_hybrid_decoder_layer<M: HybridProjectionModel + ?Sized>(
    model: &M,
    hidden_states: &MlxArray,
    token_count: i32,
    rope_offset_tokens: i32,
    layer_index: usize,
    layer: &HybridDecoderLayerWeights<M::Projection, M::LinearLayout, M::FullLayout>,
    layer_state: &mut AstroDecoderStateCacheState,
    boundary_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
    attribution: &mut PerformanceAttribution,
    mismatch_message: &'static str,
) -> Result<MlxArray, TextExecutionError> {
    let layer_ref = HybridLayerRef {
        input_norm: &layer.input_normalization_weight,
        post_attn_norm: &layer.post_attention_normalization_weight,
        attention: &layer.attention_weights,
    };
    forward_hybrid_decoder_layer_custom(
        model,
        hidden_states,
        layer_ref,
        token_count,
        layer_index,
        layer_state,
        boundary_collector,
        attribution,
        mismatch_message,
        |norm_input, full| {
            project_and_rotate_hybrid_full_qkv(
                model,
                norm_input,
                full,
                token_count,
                rope_offset_tokens,
                None,
            )
        },
        |norm_attn, _attr| forward_hybrid_mlp(model, norm_attn, &layer.mlp_weights),
    )
}

/// Runs one complete 1-lane hybrid draft-tree decoder layer.
#[allow(clippy::too_many_arguments)]
pub fn forward_hybrid_tree_decoder_layer<M: HybridProjectionModel + ?Sized>(
    model: &M,
    hidden_states: &MlxArray,
    inputs: &HybridTreeInputs,
    context_offset: i32,
    layer_index: usize,
    layer: &HybridDecoderLayerWeights<M::Projection, M::LinearLayout, M::FullLayout>,
    layer_state: &mut AstroDecoderStateCacheState,
    mismatch_message: &'static str,
) -> Result<(MlxArray, TreeLayerRows), TextExecutionError> {
    let layer_ref = HybridLayerRef {
        input_norm: &layer.input_normalization_weight,
        post_attn_norm: &layer.post_attention_normalization_weight,
        attention: &layer.attention_weights,
    };
    forward_hybrid_tree_decoder_layer_custom(
        model,
        hidden_states,
        layer_ref,
        inputs,
        context_offset,
        layer_index,
        layer_state,
        mismatch_message,
        |norm_input, full| {
            project_and_rotate_hybrid_full_qkv(
                model,
                norm_input,
                full,
                inputs.row_count,
                0,
                Some(&inputs.positions),
            )
        },
        |norm_attn| forward_hybrid_mlp(model, norm_attn, &layer.mlp_weights),
    )
}
