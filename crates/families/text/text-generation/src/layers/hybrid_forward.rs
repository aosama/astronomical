//! Generic 1-lane hybrid decoder-layer and draft-tree forward pass over
//! [`HybridDecoderLayerWeights`], shared by `qwen35-dense` and `prism-ternary`.
//!
//! Each family provides its own `Projection` wrapper, row-layout descriptors,
//! and sibling projection dispatcher (native vs Hadamard-rotated); every line
//! of layer RMSNorm, linear-attention projection slicing, QK-norm/RoPE/gate
//! dispatch, SDPA, SwiGLU MLP, and tree verification runs once here.

use engine_core::astro_decoder_state_cache::{
    AstroDecoderStateCacheState, ConvolutionState, FullAttentionKeyValueState,
    GatedDeltaRecurrentState,
};
use mlx_bridge::MlxArray;
use model_primitives::fused_norm_rope_gate::FusedQkvGateLayout;
use runtime_integration::MlxRuntime;

use crate::execution_error::{TextExecutionError, invalid_request_decoder_state};
use crate::layers::full_attention_layer::{
    FullAttentionGeometry, apply_qk_norm_rope_with_frequencies, try_fused_qkv_norm_rope_gate,
};
use crate::layers::hybrid_model::{
    HybridKernelState, HybridLayerConfig, HybridLinearProjections, compute_hybrid_gdn_gated_output,
    forward_hybrid_mlp_with, slice_last_axis, split_interleaved_query_and_gate,
};
use crate::layers::hybrid_weights::{
    HybridAttentionWeights, HybridFullAttentionWeights, HybridFusedFullQkv,
    HybridLinearAttentionWeights, HybridMlpWeights, HybridProjectionHandle,
};

/// Row-offset descriptor for a fused Gated DeltaNet input projection.
pub trait HybridLinearLayout: Copy {
    fn qkv_width(self) -> i32;
    fn output_gate_offset(self) -> i32;
    fn output_gate_width(self) -> i32;
    fn update_rate_offset(self) -> i32;
    fn update_rate_width(self) -> i32;
    fn decay_interval_offset(self) -> i32;
    fn decay_interval_width(self) -> i32;
}

/// Row-offset descriptor for a fused full-attention `[q; k; v(; gate)]` matrix.
pub trait HybridFullQkvLayout: Copy {
    fn query_width(self) -> i32;
    fn key_width(self) -> i32;
    fn value_width(self) -> i32;
    fn output_gate_offset(self) -> Option<i32>;
    fn output_gate_width(self) -> i32;
}

/// Family-specific projection dispatch and kernel access for the generic
/// 1-lane hybrid forward pass.
pub trait HybridProjectionModel {
    type Projection: HybridProjectionHandle;
    type LinearLayout: HybridLinearLayout;
    type FullLayout: HybridFullQkvLayout;

    fn runtime(&self) -> &MlxRuntime;
    fn hybrid_config(&self) -> HybridLayerConfig;
    fn hybrid_kernels(&self) -> &HybridKernelState;
    fn project_single(
        &self,
        activations: &MlxArray,
        projection: &Self::Projection,
    ) -> Result<MlxArray, TextExecutionError>;
    fn project_siblings(
        &self,
        activations: &MlxArray,
        projections: &[&Self::Projection],
    ) -> Result<Vec<MlxArray>, TextExecutionError>;
}

type PairedState<'layer, 'state, P, LL, FL> = (
    Option<(
        &'layer HybridLinearAttentionWeights<P, LL>,
        &'state mut ConvolutionState,
        &'state mut GatedDeltaRecurrentState,
    )>,
    Option<(
        &'layer HybridFullAttentionWeights<P, FL>,
        &'state mut FullAttentionKeyValueState,
    )>,
);

pub(super) fn pair_state<'layer, 'state, P, LL, FL>(
    weights: &'layer HybridAttentionWeights<P, LL, FL>,
    state: &'state mut AstroDecoderStateCacheState,
    layer_index: usize,
    mismatch_message: &'static str,
) -> Result<PairedState<'layer, 'state, P, LL, FL>, TextExecutionError> {
    match (weights, state) {
        (
            HybridAttentionWeights::Linear(linear),
            AstroDecoderStateCacheState::Composite {
                convolution,
                recurrent,
            },
        ) => Ok((Some((linear, convolution, recurrent)), None)),
        (
            HybridAttentionWeights::Full(full),
            AstroDecoderStateCacheState::AppendOnlyAttention { attention },
        ) => Ok((None, Some((full, attention)))),
        _ => Err(invalid_request_decoder_state(layer_index, mismatch_message)),
    }
}

/// Projects Gated DeltaNet inputs through either the fused matrix or sibling
/// projections sharing one prepared/rotated activation source.
pub fn project_hybrid_linear_inputs<M: HybridProjectionModel + ?Sized>(
    model: &M,
    norm_input: &MlxArray,
    linear: &HybridLinearAttentionWeights<M::Projection, M::LinearLayout>,
    token_count: i32,
) -> Result<HybridLinearProjections, TextExecutionError> {
    let runtime = model.runtime();
    let config = model.hybrid_config();
    let (mixed_qkv, fused_source, raw_gate, update_logits, decay_inputs) =
        match &linear.fused_input_projections {
            Some(fused) => {
                let layout = fused.layout;
                let combined = model.project_single(norm_input, &fused.combined)?;
                let mixed_qkv = slice_last_axis(runtime, &combined, 0, layout.qkv_width())?;
                let z_offset = layout.output_gate_offset();
                let raw_gate = slice_last_axis(
                    runtime,
                    &combined,
                    z_offset,
                    z_offset + layout.output_gate_width(),
                )?;
                let rate_source = match &fused.combined_rates {
                    Some(rates_proj) => model.project_single(norm_input, rates_proj)?,
                    None => combined.retain()?,
                };
                let b_offset = layout.update_rate_offset();
                let a_offset = layout.decay_interval_offset();
                let update_logits = slice_last_axis(
                    runtime,
                    &rate_source,
                    b_offset,
                    b_offset + layout.update_rate_width(),
                )?;
                let decay_inputs = slice_last_axis(
                    runtime,
                    &rate_source,
                    a_offset,
                    a_offset + layout.decay_interval_width(),
                )?;
                (
                    mixed_qkv,
                    Some((combined, z_offset)),
                    raw_gate,
                    update_logits,
                    decay_inputs,
                )
            }
            None => {
                let mut outputs = model
                    .project_siblings(
                        norm_input,
                        &[
                            &linear.qkv_projection,
                            &linear.output_gate_projection,
                            &linear.update_rate_projection,
                            &linear.decay_interval_projection,
                        ],
                    )?
                    .into_iter();
                let mixed_qkv = outputs.next().expect("qkv output present");
                let raw_gate = outputs.next().expect("gate output present");
                let update_logits = outputs.next().expect("update output present");
                let decay_inputs = outputs.next().expect("decay output present");
                (mixed_qkv, None, raw_gate, update_logits, decay_inputs)
            }
        };
    let output_gate = runtime.reshape(
        &raw_gate,
        &[
            -1,
            token_count,
            config.linear_value_head_count,
            config.linear_head_dim,
        ],
    )?;
    Ok(HybridLinearProjections {
        mixed_qkv,
        fused_source,
        output_gate,
        update_logits,
        decay_inputs,
    })
}

pub fn finish_gdn_projection<M: HybridProjectionModel + ?Sized>(
    model: &M,
    recurrent_output: &MlxArray,
    projected: &HybridLinearProjections,
    linear: &HybridLinearAttentionWeights<M::Projection, M::LinearLayout>,
    token_count: i32,
) -> Result<MlxArray, TextExecutionError> {
    let gated = compute_hybrid_gdn_gated_output(
        model.runtime(),
        model.hybrid_kernels(),
        model.hybrid_config(),
        recurrent_output,
        &projected.output_gate,
        projected.fused_source.as_ref(),
        &linear.normalization_weight,
        token_count,
    )?;
    model.project_single(&gated, &linear.output_projection)
}

/// Projects full-attention QKV (with fused QK-norm/RoPE/gate fast path when
/// supported and no custom RoPE frequencies are supplied) for either
/// interleaved or de-interleaved layouts.
pub fn project_and_rotate_hybrid_full_qkv<M: HybridProjectionModel + ?Sized>(
    model: &M,
    norm_input: &MlxArray,
    full: &HybridFullAttentionWeights<M::Projection, M::FullLayout>,
    token_count: i32,
    rope_offset_tokens: i32,
    token_position_offsets: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    project_and_rotate_hybrid_full_qkv_with_frequencies(
        model,
        norm_input,
        full,
        token_count,
        rope_offset_tokens,
        token_position_offsets,
        None,
    )
}

/// Variant of [`project_and_rotate_hybrid_full_qkv`] supporting optional
/// target-only `linear` / `YaRN` RoPE frequency denominators.
pub fn project_and_rotate_hybrid_full_qkv_with_frequencies<M: HybridProjectionModel + ?Sized>(
    model: &M,
    norm_input: &MlxArray,
    full: &HybridFullAttentionWeights<M::Projection, M::FullLayout>,
    token_count: i32,
    rope_offset_tokens: i32,
    token_position_offsets: Option<&MlxArray>,
    custom_rope_frequencies: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let runtime = model.runtime();
    let geometry = HybridKernelState::full_attention_geometry(model.hybrid_config());
    if let Some(fused) = &full.fused_qkv_projection {
        let combined = model.project_single(norm_input, &fused.combined)?;
        let gate_layout = fused.layout.output_gate_offset().map_or(
            FusedQkvGateLayout::Interleaved,
            FusedQkvGateLayout::DeinterleavedAtOffset,
        );
        if custom_rope_frequencies.is_none()
            && let Some(output) = try_fused_qkv_norm_rope_gate(
                runtime,
                model
                    .hybrid_kernels()
                    .fused_norm_rope_and_gate_kernels
                    .as_ref(),
                &combined,
                gate_layout,
                geometry,
                &full.query_normalization_weight,
                &full.key_normalization_weight,
                token_position_offsets,
                rope_offset_tokens,
                token_count,
            )?
            && let Some(output_gate) = output.output_gate
        {
            return Ok((
                output.rotated_queries,
                output.rotated_keys,
                output.transposed_values,
                output_gate,
            ));
        }
        return split_fused_qkv_composed(
            runtime,
            &combined,
            fused,
            full,
            geometry,
            token_count,
            rope_offset_tokens,
            token_position_offsets,
            custom_rope_frequencies,
        );
    }
    let mut outputs = model
        .project_siblings(
            norm_input,
            &[
                &full.query_projection,
                &full.key_projection,
                &full.value_projection,
            ],
        )?
        .into_iter();
    let q_full = outputs.next().expect("q output present");
    let raw_k = outputs.next().expect("k output present");
    let raw_v = outputs.next().expect("v output present");
    rotate_interleaved_qkv(
        runtime,
        &q_full,
        &raw_k,
        &raw_v,
        full,
        geometry,
        token_count,
        rope_offset_tokens,
        token_position_offsets,
        custom_rope_frequencies,
    )
}

#[allow(clippy::too_many_arguments)]
fn split_fused_qkv_composed<P, L: HybridFullQkvLayout>(
    runtime: &MlxRuntime,
    combined: &MlxArray,
    fused: &HybridFusedFullQkv<P, L>,
    full: &HybridFullAttentionWeights<P, L>,
    geometry: FullAttentionGeometry,
    token_count: i32,
    rope_offset_tokens: i32,
    token_position_offsets: Option<&MlxArray>,
    custom_rope_frequencies: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let layout = fused.layout;
    let q_raw = slice_last_axis(runtime, combined, 0, layout.query_width())?;
    let k_start = layout.query_width();
    let k_end = k_start + layout.key_width();
    let raw_k = slice_last_axis(runtime, combined, k_start, k_end)?;
    let raw_v = slice_last_axis(runtime, combined, k_end, k_end + layout.value_width())?;
    let (queries, output_gate) = if let Some(gate_offset) = layout.output_gate_offset() {
        let q = runtime.reshape(
            &q_raw,
            &[
                -1,
                token_count,
                geometry.query_head_count,
                geometry.head_dim,
            ],
        )?;
        let gate = slice_last_axis(
            runtime,
            combined,
            gate_offset,
            gate_offset + layout.output_gate_width(),
        )?;
        (q, gate)
    } else {
        split_interleaved_query_and_gate(
            runtime,
            &q_raw,
            token_count,
            geometry.query_head_count,
            geometry.head_dim,
        )?
    };
    finish_qk_norm_rope(
        runtime,
        queries,
        &raw_k,
        &raw_v,
        full,
        geometry,
        token_count,
        rope_offset_tokens,
        token_position_offsets,
        custom_rope_frequencies,
        output_gate,
    )
}

#[allow(clippy::too_many_arguments)]
fn rotate_interleaved_qkv<P, L>(
    runtime: &MlxRuntime,
    q_full: &MlxArray,
    raw_k: &MlxArray,
    raw_v: &MlxArray,
    full: &HybridFullAttentionWeights<P, L>,
    geometry: FullAttentionGeometry,
    token_count: i32,
    rope_offset_tokens: i32,
    token_position_offsets: Option<&MlxArray>,
    custom_rope_frequencies: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let (queries, output_gate) = split_interleaved_query_and_gate(
        runtime,
        q_full,
        token_count,
        geometry.query_head_count,
        geometry.head_dim,
    )?;
    finish_qk_norm_rope(
        runtime,
        queries,
        raw_k,
        raw_v,
        full,
        geometry,
        token_count,
        rope_offset_tokens,
        token_position_offsets,
        custom_rope_frequencies,
        output_gate,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_qk_norm_rope<P, L>(
    runtime: &MlxRuntime,
    queries: MlxArray,
    raw_k: &MlxArray,
    raw_v: &MlxArray,
    full: &HybridFullAttentionWeights<P, L>,
    geometry: FullAttentionGeometry,
    token_count: i32,
    rope_offset_tokens: i32,
    token_position_offsets: Option<&MlxArray>,
    custom_rope_frequencies: Option<&MlxArray>,
    output_gate: MlxArray,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let keys = runtime.reshape(
        raw_k,
        &[-1, token_count, geometry.kv_head_count, geometry.head_dim],
    )?;
    let values = runtime.reshape(
        raw_v,
        &[-1, token_count, geometry.kv_head_count, geometry.head_dim],
    )?;
    let (rq, rk, tv) =
        if let (Some(offsets), Some(freqs)) = (token_position_offsets, custom_rope_frequencies) {
            let norm_q = runtime.rms_norm(
                &queries,
                &full.query_normalization_weight,
                geometry.rms_norm_epsilon,
            )?;
            let norm_k = runtime.rms_norm(
                &keys,
                &full.key_normalization_weight,
                geometry.rms_norm_epsilon,
            )?;
            let head_q = runtime.transpose_axes(&norm_q, &[0, 2, 1, 3])?;
            let head_k = runtime.transpose_axes(&norm_k, &[0, 2, 1, 3])?;
            let head_v = runtime.transpose_axes(&values, &[0, 2, 1, 3])?;
            let rq = runtime.rope_with_custom_frequencies_at_positions(
                &head_q,
                offsets,
                geometry.rotary_dim,
                freqs,
                1.0,
            )?;
            let rk = runtime.rope_with_custom_frequencies_at_positions(
                &head_k,
                offsets,
                geometry.rotary_dim,
                freqs,
                1.0,
            )?;
            (rq, rk, head_v)
        } else {
            apply_qk_norm_rope_with_frequencies(
                runtime,
                &queries,
                &keys,
                &values,
                &full.query_normalization_weight,
                &full.key_normalization_weight,
                geometry,
                rope_offset_tokens,
                custom_rope_frequencies,
            )?
        };
    Ok((rq, rk, tv, output_gate))
}

/// Runs one dense SwiGLU MLP block through `model`.
pub fn forward_hybrid_mlp<M: HybridProjectionModel + ?Sized>(
    model: &M,
    norm_attn: &MlxArray,
    mlp: &HybridMlpWeights<M::Projection>,
) -> Result<MlxArray, TextExecutionError> {
    let runtime = model.runtime();
    forward_hybrid_mlp_with(
        runtime,
        model.hybrid_kernels(),
        || {
            if let Some(fused) = &mlp.fused_gate_up_projection {
                let combined = model.project_single(norm_attn, &fused.combined)?;
                let gate = slice_last_axis(runtime, &combined, 0, fused.gate_width)?;
                let up = slice_last_axis(
                    runtime,
                    &combined,
                    fused.gate_width,
                    fused.gate_width + fused.up_width,
                )?;
                Ok((gate, up))
            } else {
                let mut outputs = model
                    .project_siblings(norm_attn, &[&mlp.gate_projection, &mlp.up_projection])?
                    .into_iter();
                let gate = outputs.next().expect("gate output present");
                let up = outputs.next().expect("up output present");
                Ok((gate, up))
            }
        },
        |activated| model.project_single(activated, &mlp.down_projection),
    )
}

pub use super::hybrid_layer_dispatch::{
    HybridLayerRef, forward_hybrid_decoder_layer, forward_hybrid_decoder_layer_custom,
    forward_hybrid_tree_decoder_layer, forward_hybrid_tree_decoder_layer_custom,
};
