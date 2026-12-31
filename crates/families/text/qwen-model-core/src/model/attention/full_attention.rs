//! Full-attention execution path for Qwen3.5 / Qwen4:
//! `attention(Q, K, V) = softmax((Q @ K-transpose) / sqrt(d)) @ V` with GQA,
//! RoPE, RMS norm on Q/K, append-only `astro_decoder_state_cache` slabs, and
//! Qwen's sigmoid output gate.
//!
//! Tensor layouts:
//! - queries: `[batch, query_heads, query_tokens, head_dim]`
//! - keys / values: `[batch, kv_heads, active_tokens, head_dim]`

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::full_attention_projection::full_attention_split_widths;
use crate::astro_decoder_state_cache::FullAttentionKeyValueState;
use crate::model::base::Qwen3_5ModelBase;
use crate::model::differentiable_attention::{Qwen3_5AttentionKernel, plain_operation_attention};
use crate::model::full_attention_validation::{
    validate_full_attention_arguments, validate_full_attention_output_gate,
    validate_full_attention_qkv_arguments,
};
use crate::model::gated_delta_layers::gated_delta_ane_prefill::PendingAneOverlapPlan;
use crate::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::model_math::fused_norm_rope_and_gate::{
    FusedQkvGateLayout, FusedQkvNormRopeGateOutput, FusedQkvNormRopeRequest,
};
use text_generation::execution_error::TextExecutionError;

/// Applies post-projection scaled dot-product attention and Qwen's output gate
/// over already-fetched `[0..offset]` active K/V views. Multi-token prompts use
/// causal masking; one-token decode attends over the full active prefix.
#[allow(clippy::too_many_arguments)]
pub fn qwen3_5_full_attention_step(
    runtime: &MlxRuntime,
    compiled_elementwise_graphs: &MlxCompiledElementwiseGraphs,
    rotated_queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    output_gate: &MlxArray,
    attention_scale: f32,
    attention_kernel: Qwen3_5AttentionKernel,
) -> Result<MlxArray, MlxRuntimeError> {
    // Fail early with an engine error if the tensors cannot represent the
    // matrix operations below. This is more informative than a native failure.
    let attention_shape = validate_full_attention_arguments(
        rotated_queries,
        active_keys,
        active_values,
        output_gate,
        attention_scale,
    )?;

    // More than one query token means this is prompt processing. The causal
    // mask lets each token attend only to itself and earlier positions.
    let is_causal = attention_shape.query_token_count > 1;
    let attention_output = attended_values(
        runtime,
        attention_kernel,
        is_causal,
        rotated_queries,
        (active_keys, active_values),
        attention_scale,
    )?;

    // MLX returns [batch, heads, tokens, features_per_head]. The rest of this
    // transformer expects token-oriented vectors, so move tokens before heads.
    let attention_output = runtime.transpose_axes(&attention_output, &[0, 2, 1, 3])?;

    // Combine all per-head output vectors into one feature vector per token:
    // [batch, tokens, heads x features_per_head]. Conceptually, reshape changes
    // only how the head and feature dimensions are grouped, not their values.
    let attention_output = runtime.reshape(
        &attention_output,
        &[
            attention_shape.batch_size,
            attention_shape.query_token_count,
            attention_shape.output_dimension,
        ],
    )?;

    // Qwen's Q projection includes a separate output gate. Use the retained
    // shapeless compiled sigmoid*multiply graph for both prefill and decode
    // (#3177), eliminating one launch per full-attention layer on 1-row decode.
    runtime
        .apply_compiled_attention_output_gate(
            compiled_elementwise_graphs,
            &attention_output,
            output_gate,
        )
        .map_err(MlxRuntimeError::from)
}
/// One forward's rotated queries and keys, head-first values, and output gate.
pub struct RotatedAttentionInputs {
    /// [batch, query heads, tokens, features]
    pub rotated_queries: MlxArray,
    /// [batch, key-value heads, tokens, features]
    pub rotated_keys: MlxArray,
    pub transposed_values: MlxArray,
    /// [batch, tokens, query heads x features]
    pub output_gate: MlxArray,
}

/// Precomputed full-attention `[q; k; v; ...]` projection tensor paired with
/// its column layout so fused QK-Norm+RoPE and fallback slicing stay consistent
/// across legacy interleaved, load-time de-interleaved, and ANE-omitted paths.
#[derive(Clone, Copy)]
pub struct PrecomputedFullAttentionQkv<'a> {
    pub combined_qkv: &'a MlxArray,
    pub gate_layout: FusedQkvGateLayout,
}

/// Source of a full-attention layer's output gate: already materialized on GPU,
/// or running concurrently on the Apple Neural Engine (`in_proj_z.mlpackage`, #3687).
pub enum FullAttentionOutputGate<'a> {
    Precomputed(MlxArray),
    AsyncAne {
        plan: PendingAneOverlapPlan,
        block_input: &'a MlxArray,
    },
}

/// Rotated full-attention Q/K/V paired with either a GPU-computed or pending
/// ANE `q_gate` output gate (#3687).
pub struct RotatedFullAttentionWithGate<'a> {
    pub rotated_queries: MlxArray,
    pub rotated_keys: MlxArray,
    pub transposed_values: MlxArray,
    pub output_gate: FullAttentionOutputGate<'a>,
}

/// `softmax(Q·Kᵀ · scale) · V` with the chosen kernels.
fn attended_values(
    runtime: &MlxRuntime,
    attention_kernel: Qwen3_5AttentionKernel,
    is_causal: bool,
    rotated_queries: &MlxArray,
    (active_keys, active_values): (&MlxArray, &MlxArray),
    attention_scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    match attention_kernel {
        Qwen3_5AttentionKernel::Fused => fused_attention(
            runtime,
            is_causal,
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        ),
        Qwen3_5AttentionKernel::PlainOperations => plain_operation_attention(
            runtime,
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        ),
    }
}

/// MLX's fused attention, as serving runs it.
fn fused_attention(
    runtime: &MlxRuntime,
    is_causal: bool,
    rotated_queries: &MlxArray,
    active_keys: &MlxArray,
    active_values: &MlxArray,
    attention_scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    if is_causal {
        // Keep the stock MLX route so each Apple GPU receives the fastest
        // supported fused or matrix-kernel graph for this head geometry.
        return Ok(runtime.causal_scaled_dot_product_attention(
            rotated_queries,
            active_keys,
            active_values,
            attention_scale,
        )?);
    }
    // A generated token supplies one query against every `astro_decoder_state_cache` key. That
    // is O(active_tokens) for this individual decode step. Reusing stored
    // K and V is the important optimization over recomputing the prefix.
    Ok(runtime.scaled_dot_product_attention(
        rotated_queries,
        active_keys,
        active_values,
        attention_scale,
    )?)
}

impl Qwen3_5ModelBase {
    /// Runs one full-attention layer, threading the in-memory KV state through
    /// the single `FullAttentionKeyValueState` owner. The owner grows capacity
    /// in 256-token steps, appends the rotated keys and transposed values, and
    /// returns active views for the attention call.
    ///
    /// `hidden_states` starts as one model vector per new token:
    /// [batch, token_count, hidden_size]. This method transforms that tensor
    /// into Q, K, and V; gives Q and K position information; adds K and V to
    /// the running context; applies attention; and projects the result back to
    /// the normal hidden-size vector expected by the rest of the decoder layer.
    pub fn forward_full_attention(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        kv_state: &mut FullAttentionKeyValueState,
        token_position_offsets: Option<&MlxArray>,
    ) -> Result<MlxArray, TextExecutionError> {
        let inputs = self.rotated_attention_inputs(
            hidden_states,
            token_count,
            rope_offset_tokens,
            full_attention_weights,
            token_position_offsets,
        )?;
        self.forward_full_attention_from_rotated(inputs, full_attention_weights, kv_state)
    }

    /// Runs full attention starting from already-projected, normalized, and
    /// rotated Q/K/V inputs (used when `[q; k; v; index_qk]` ran in one fused
    /// matmul ahead of the sparse/causal branch decision, issue #3092).
    pub fn forward_full_attention_from_rotated(
        &self,
        inputs: RotatedAttentionInputs,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        kv_state: &mut FullAttentionKeyValueState,
    ) -> Result<MlxArray, TextExecutionError> {
        self.forward_full_attention_from_rotated_for_layer(
            None,
            inputs,
            full_attention_weights,
            kv_state,
        )
    }

    /// Variant of [`Self::forward_full_attention_from_rotated`] that identifies
    /// the decoder layer so `Mixer OUT` Thermal Offload Mode (#3661) can run
    /// `o_proj` on the Apple Neural Engine during multi-token prefill.
    pub fn forward_full_attention_from_rotated_for_layer(
        &self,
        layer_index: Option<usize>,
        inputs: RotatedAttentionInputs,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        kv_state: &mut FullAttentionKeyValueState,
    ) -> Result<MlxArray, TextExecutionError> {
        self.forward_full_attention_from_rotated_with_gate(
            layer_index,
            RotatedFullAttentionWithGate {
                rotated_queries: inputs.rotated_queries,
                rotated_keys: inputs.rotated_keys,
                transposed_values: inputs.transposed_values,
                output_gate: FullAttentionOutputGate::Precomputed(inputs.output_gate),
            },
            full_attention_weights,
            kv_state,
        )
    }

    /// Runs full attention starting from rotated Q/K/V with either a
    /// GPU-materialized gate or an in-flight concurrent ANE `q_gate` overlap
    /// plan joined after `CB2` SDPA submission (#3687).
    pub fn forward_full_attention_from_rotated_with_gate(
        &self,
        layer_index: Option<usize>,
        inputs: RotatedFullAttentionWithGate<'_>,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        kv_state: &mut FullAttentionKeyValueState,
    ) -> Result<MlxArray, TextExecutionError> {
        let RotatedFullAttentionWithGate {
            rotated_queries,
            rotated_keys,
            transposed_values,
            output_gate,
        } = inputs;
        let (active_keys, active_values) =
            self.append_rotated_tensors_to_kv_state(kv_state, &rotated_keys, &transposed_values)?;
        self.attended_gated_and_projected(
            layer_index,
            &rotated_queries,
            output_gate,
            (&active_keys, &active_values),
            kv_state,
            full_attention_weights,
        )
    }

    /// Q, K and V for `token_count` new rows, projected, normalized, moved
    /// head-first and rotated to their positions, with Qwen's output gate:
    /// everything attention needs before the KV state is touched.
    pub(crate) fn rotated_attention_inputs(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
        rope_offset_tokens: i32,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_position_offsets: Option<&MlxArray>,
    ) -> Result<RotatedAttentionInputs, TextExecutionError> {
        self.rotated_attention_inputs_with_optional_combined(
            hidden_states,
            None,
            token_count,
            rope_offset_tokens,
            full_attention_weights,
            token_position_offsets,
        )
    }

    /// Like [`Self::rotated_attention_inputs`], optionally reusing a
    /// precomputed `[q; k; v; index_qk]` projection tensor so Qwen 4 layers run
    /// one `QuantizedMatmul` instead of two (issue #3092).
    pub fn rotated_attention_inputs_with_optional_combined(
        &self,
        hidden_states: &MlxArray,
        precomputed_combined_qkv: Option<PrecomputedFullAttentionQkv<'_>>,
        token_count: i32,
        rope_offset_tokens: i32,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_position_offsets: Option<&MlxArray>,
    ) -> Result<RotatedAttentionInputs, TextExecutionError> {
        let with_gate = self.rotated_full_attention_inputs_with_gate(
            hidden_states,
            precomputed_combined_qkv,
            None,
            token_count,
            rope_offset_tokens,
            full_attention_weights,
            token_position_offsets,
        )?;
        let FullAttentionOutputGate::Precomputed(output_gate) = with_gate.output_gate else {
            return Err(TextExecutionError::InvalidInput {
                description: "synchronous rotated attention inputs require a materialized gate",
            });
        };
        Ok(RotatedAttentionInputs {
            rotated_queries: with_gate.rotated_queries,
            rotated_keys: with_gate.rotated_keys,
            transposed_values: with_gate.transposed_values,
            output_gate,
        })
    }

    /// Projects (or reuses), normalizes, and rotates full-attention Q/K/V,
    /// pairing them with either a GPU-computed output gate or an in-flight ANE
    /// `q_gate` overlap plan (#3687).
    #[allow(clippy::too_many_arguments)]
    pub fn rotated_full_attention_inputs_with_gate<'a>(
        &self,
        hidden_states: &'a MlxArray,
        precomputed_combined_qkv: Option<PrecomputedFullAttentionQkv<'_>>,
        async_output_gate: Option<PendingAneOverlapPlan>,
        token_count: i32,
        rope_offset_tokens: i32,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_position_offsets: Option<&MlxArray>,
    ) -> Result<RotatedFullAttentionWithGate<'a>, TextExecutionError> {
        let query_head_count = self.config.query_head_count() as i32;
        let key_value_head_count = self.config.key_value_head_count() as i32;
        let attention_head_dimension = self.config.head_dimension() as i32;
        let rotary_dimension = self.config.rotary_dimension() as i32;
        let owned_combined_qkv = match (
            precomputed_combined_qkv,
            &full_attention_weights.fused_qkv_projection,
        ) {
            (None, Some(fused_qkv)) => Some((
                self.quantized_linear(hidden_states, &fused_qkv.combined)?,
                fused_qkv
                    .output_gate_row_offset()
                    .map_or(FusedQkvGateLayout::Interleaved, |offset| {
                        FusedQkvGateLayout::DeinterleavedAtOffset(offset)
                    }),
            )),
            _ => None,
        };
        let combined_with_layout = precomputed_combined_qkv.or_else(|| {
            owned_combined_qkv
                .as_ref()
                .map(|(combined, gate_layout)| PrecomputedFullAttentionQkv {
                    combined_qkv: combined,
                    gate_layout: *gate_layout,
                })
        });
        let (rotated_queries, rotated_keys, transposed_values, gpu_gate) = if let Some(fused) = self
            .try_fused_qkv_norm_rope_gate_inputs(
                combined_with_layout,
                full_attention_weights,
                token_count,
                query_head_count,
                key_value_head_count,
                attention_head_dimension,
                token_position_offsets,
                rotary_dimension,
                rope_offset_tokens,
            )? {
            (
                fused.rotated_queries,
                fused.rotated_keys,
                fused.transposed_values,
                fused.output_gate,
            )
        } else {
            self.composed_rotated_full_qkv_and_gate(
                hidden_states,
                combined_with_layout,
                full_attention_weights,
                token_count,
                (
                    query_head_count,
                    key_value_head_count,
                    attention_head_dimension,
                ),
                token_position_offsets,
                rotary_dimension,
                rope_offset_tokens,
            )?
        };
        let output_gate = match (async_output_gate, gpu_gate) {
            (Some(plan), _) => FullAttentionOutputGate::AsyncAne {
                plan,
                block_input: hidden_states,
            },
            (None, Some(gate)) => FullAttentionOutputGate::Precomputed(gate),
            (None, None) => {
                return Err(TextExecutionError::InvalidInput {
                    description: "full-attention gate omitted without an async ANE overlap plan",
                });
            }
        };
        Ok(RotatedFullAttentionWithGate {
            rotated_queries,
            rotated_keys,
            transposed_values,
            output_gate,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn composed_rotated_full_qkv_and_gate(
        &self,
        hidden_states: &MlxArray,
        combined_with_layout: Option<PrecomputedFullAttentionQkv<'_>>,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_count: i32,
        (query_head_count, key_value_head_count, attention_head_dimension): (i32, i32, i32),
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Option<MlxArray>), TextExecutionError> {
        let attention_projection_head_dimension = attention_head_dimension * 2;
        let (queries, output_gate, keys, values) = match combined_with_layout {
            Some(precomputed) => {
                let widths = full_attention_split_widths(
                    precomputed.gate_layout,
                    full_attention_weights,
                    query_head_count,
                    key_value_head_count,
                    attention_head_dimension,
                );
                self.split_fused_full_attention_qkv_with_layout(
                    precomputed.combined_qkv,
                    precomputed.gate_layout,
                    widths,
                    token_count,
                    query_head_count,
                    key_value_head_count,
                    attention_head_dimension,
                    attention_projection_head_dimension,
                )?
            }
            None => {
                let (q, gate, k, v) = self.project_full_attention_qkv(
                    hidden_states,
                    full_attention_weights,
                    token_count,
                    query_head_count,
                    key_value_head_count,
                    attention_head_dimension,
                    attention_projection_head_dimension,
                )?;
                (q, Some(gate), k, v)
            }
        };
        let (rq, rk, tv) = self.normalize_and_rotate_attention_qkv(
            (&queries, &keys, &values),
            full_attention_weights,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )?;
        Ok((rq, rk, tv, output_gate))
    }

    /// Zero-copy fused QKV split, QK RMSNorm, head-first transpose, NeoX RoPE,
    /// and optional output-gate pack over a contiguous fused full-attention
    /// buffer; skipped when differentiable plain operations or custom target
    /// RoPE scaling are active.
    #[allow(clippy::too_many_arguments)]
    fn try_fused_qkv_norm_rope_gate_inputs(
        &self,
        precomputed: Option<PrecomputedFullAttentionQkv<'_>>,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_count: i32,
        query_head_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<Option<FusedQkvNormRopeGateOutput>, TextExecutionError> {
        if self.attention_kernel() != Qwen3_5AttentionKernel::Fused
            || self.target_rope_scaling.is_some()
        {
            return Ok(None);
        }
        let (Some(precomputed), Some(kernels)) =
            (precomputed, self.fused_norm_rope_and_gate_kernels.as_ref())
        else {
            return Ok(None);
        };
        if precomputed.combined_qkv.shape().get(1) != Some(&token_count) {
            return Ok(None);
        }
        Ok(kernels.try_fused_qkv_norm_rope_gate(
            &self.runtime,
            &FusedQkvNormRopeRequest {
                combined_qkv: precomputed.combined_qkv,
                query_heads: query_head_count,
                kv_heads: key_value_head_count,
                head_dim: attention_head_dimension,
                query_norm_weight: &full_attention_weights.query_normalization_weight,
                key_norm_weight: &full_attention_weights.key_normalization_weight,
                token_position_offsets,
                rotary_dimension,
                rope_offset_tokens,
                cast_back_to_input_dtype: self.config.qwen4_exp_architecture().is_some(),
                gate_layout: precomputed.gate_layout,
            },
        )?)
    }

    /// Single fused Metal kernel for per-head QK RMSNorm, `[0,2,1,3]` transpose,
    /// and NeoX RoPE (#3177); skip when differentiable plain operations or custom
    /// target RoPE scaling (`linear` / `YaRN`, #3176) are active, and fall back
    /// to composed ops for 3D M-RoPE, FP32-promoted norm weights, or non-standard
    /// layouts.
    pub(in crate::model) fn try_fused_qk_norm_rope(
        &self,
        (queries, keys): (&MlxArray, &MlxArray),
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<Option<(MlxArray, MlxArray)>, TextExecutionError> {
        if self.attention_kernel() != Qwen3_5AttentionKernel::Fused
            || self.target_rope_scaling.is_some()
        {
            return Ok(None);
        }
        let Some(kernels) = self.fused_norm_rope_and_gate_kernels.as_ref() else {
            return Ok(None);
        };
        let cast_back_to_input_dtype = self.config.qwen4_exp_architecture().is_some();
        Ok(kernels.try_qk_norm_rope(
            &self.runtime,
            queries,
            keys,
            &full_attention_weights.query_normalization_weight,
            &full_attention_weights.key_normalization_weight,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
            cast_back_to_input_dtype,
        )?)
    }

    /// Executes the foundational attention formula against the active key/value
    /// prefix, applies Qwen's learned output gate, and projects the blended
    /// outputs back into the decoder's hidden-size space. The attention step is
    /// one scaled dot-product calculation; this helper wraps it with the final
    /// learned projection so the caller gets the hidden-size result ready for
    /// the residual stream.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model) fn run_full_attention_computation_with_gate(
        &self,
        layer_index: Option<usize>,
        rotated_queries: &MlxArray,
        active_keys: &MlxArray,
        active_values: &MlxArray,
        output_gate: FullAttentionOutputGate<'_>,
        score_scale: f32,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let attention_shape = validate_full_attention_qkv_arguments(
            rotated_queries,
            active_keys,
            active_values,
            score_scale,
        )?;
        let is_causal = attention_shape.query_token_count > 1;
        let attended = attended_values(
            &self.runtime,
            self.attention_kernel(),
            is_causal,
            rotated_queries,
            (active_keys, active_values),
            score_scale,
        )?;
        let resolved_gate = self.resolve_full_attention_output_gate(
            output_gate,
            layer_index,
            full_attention_weights,
            &[&attended],
        )?;
        validate_full_attention_output_gate(attention_shape, &resolved_gate)?;
        self.gate_attended_and_project_mixer_out(
            layer_index,
            &attended,
            attention_shape.query_token_count,
            &resolved_gate,
            &full_attention_weights.output_projection,
        )
    }
}
