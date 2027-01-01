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
use model_primitives::PerformanceAttribution;
use model_primitives::fused_norm_rope_gate::FusedQkvGateLayout;
use runtime_integration::MlxRuntime;

use crate::decoder_state::AstroSsdPromptCacheBoundaryCheckpointCollector;
use crate::execution_error::{TextExecutionError, invalid_request_decoder_state};
use crate::layers::TreeLayerRows;
use crate::layers::full_attention_layer::{
    FullAttentionGeometry, apply_qk_norm_rope_composed, try_fused_qkv_norm_rope_gate,
};
use crate::layers::hybrid_model::{
    GdnLayerParameters, HybridKernelState, HybridLayerConfig, HybridLinearProjections,
    compute_hybrid_gdn_gated_output, forward_hybrid_decoder_layer_with, forward_hybrid_mlp_with,
    run_hybrid_full_attention_sdpa, run_hybrid_linear_attention_core,
    run_hybrid_tree_full_attention_sdpa, slice_last_axis, split_interleaved_query_and_gate,
};
use crate::layers::hybrid_weights::{
    HybridAttentionWeights, HybridDecoderLayerWeights, HybridFullAttentionWeights,
    HybridFusedFullQkv, HybridLinearAttentionWeights, HybridMlpWeights, HybridProjectionHandle,
};
use crate::speculative::hybrid_tree::{HybridTreeInputs, run_hybrid_tree_linear_attention_core};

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

fn pair_state<'layer, 'state, P, LL, FL>(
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

fn finish_gdn_projection<M: HybridProjectionModel + ?Sized>(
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
/// supported) for either interleaved or de-interleaved layouts.
pub fn project_and_rotate_hybrid_full_qkv<M: HybridProjectionModel + ?Sized>(
    model: &M,
    norm_input: &MlxArray,
    full: &HybridFullAttentionWeights<M::Projection, M::FullLayout>,
    token_count: i32,
    rope_offset_tokens: i32,
    token_position_offsets: Option<&MlxArray>,
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
    let runtime = model.runtime();
    let geometry = HybridKernelState::full_attention_geometry(model.hybrid_config());
    if let Some(fused) = &full.fused_qkv_projection {
        let combined = model.project_single(norm_input, &fused.combined)?;
        let gate_layout = fused.layout.output_gate_offset().map_or(
            FusedQkvGateLayout::Interleaved,
            FusedQkvGateLayout::DeinterleavedAtOffset,
        );
        if let Some(output) = try_fused_qkv_norm_rope_gate(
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
        )? && let Some(output_gate) = output.output_gate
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
    let (rq, rk, tv) = apply_qk_norm_rope_composed(
        runtime,
        &queries,
        &keys,
        &values,
        &full.query_normalization_weight,
        &full.key_normalization_weight,
        geometry,
        rope_offset_tokens,
    )?;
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
    let eps = model.hybrid_config().rms_norm_epsilon;
    let (hidden, ()) = forward_hybrid_decoder_layer_with(
        model.runtime(),
        hidden_states,
        &layer.input_normalization_weight,
        &layer.post_attention_normalization_weight,
        eps,
        |norm_input| {
            let (linear_pair, full_pair) = pair_state(
                &layer.attention_weights,
                layer_state,
                layer_index,
                mismatch_message,
            )?;
            let attn_out = if let Some((linear, convolution, recurrent)) = linear_pair {
                let projected =
                    project_hybrid_linear_inputs(model, norm_input, linear, token_count)?;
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
            } else if let Some((full, attention)) = full_pair {
                let (rq, rk, tv, gate) = project_and_rotate_hybrid_full_qkv(
                    model,
                    norm_input,
                    full,
                    token_count,
                    rope_offset_tokens,
                    None,
                )?;
                let gated = run_hybrid_full_attention_sdpa(
                    model.runtime(),
                    model.hybrid_kernels(),
                    model.hybrid_config(),
                    &rq,
                    &rk,
                    &tv,
                    &gate,
                    attention,
                )?;
                model.project_single(&gated, &full.output_projection)?
            } else {
                unreachable!("pair_state always yields linear or full");
            };
            Ok((attn_out, ()))
        },
        |norm_attn| forward_hybrid_mlp(model, norm_attn, &layer.mlp_weights),
    )?;
    Ok(hidden)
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
    let eps = model.hybrid_config().rms_norm_epsilon;
    forward_hybrid_decoder_layer_with(
        model.runtime(),
        hidden_states,
        &layer.input_normalization_weight,
        &layer.post_attention_normalization_weight,
        eps,
        |norm_input| {
            let (linear_pair, full_pair) = pair_state(
                &layer.attention_weights,
                layer_state,
                layer_index,
                mismatch_message,
            )?;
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
            } else if let Some((full, attention)) = full_pair {
                let (rq, rk, tv, gate) = project_and_rotate_hybrid_full_qkv(
                    model,
                    norm_input,
                    full,
                    inputs.row_count,
                    0,
                    Some(&inputs.positions),
                )?;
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
                    attention,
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
        |norm_attn| forward_hybrid_mlp(model, norm_attn, &layer.mlp_weights),
    )
}
