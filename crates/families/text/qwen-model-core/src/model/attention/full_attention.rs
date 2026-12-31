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

use crate::astro_decoder_state_cache::FullAttentionKeyValueState;
use crate::model::base::Qwen3_5ModelBase;
use crate::model::differentiable_attention::{Qwen3_5AttentionKernel, plain_operation_attention};
use crate::model::full_attention_validation::validate_full_attention_arguments;
use crate::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::model_math::dense_projection::Qwen3_5DenseProjection;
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
        let RotatedAttentionInputs {
            rotated_queries,
            rotated_keys,
            transposed_values,
            output_gate,
        } = inputs;

        // Store only the new K and V tensors in the append-only KV state. The
        // owner returns views over the complete used prefix, including this
        // forward's new positions, and grows storage in fixed steps to avoid
        // repeatedly copying all prior context for each generated token.
        let (active_keys, active_values) =
            self.append_rotated_tensors_to_kv_state(kv_state, &rotated_keys, &transposed_values)?;

        // A non-Flash-Next target (dense or sparse MoE, #3174) that verifies
        // draft trees attends its one-token steps through the row-exact kernel;
        // everything else through MLX's attention against the active prefix.
        // Either way the gated output is projected back into the decoder's
        // hidden-size space.
        self.attended_gated_and_projected(
            layer_index,
            (&rotated_queries, &output_gate),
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
        precomputed_combined_qkv: Option<&MlxArray>,
        token_count: i32,
        rope_offset_tokens: i32,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_position_offsets: Option<&MlxArray>,
    ) -> Result<RotatedAttentionInputs, TextExecutionError> {
        let query_head_count = self.config.query_head_count() as i32;
        let key_value_head_count = self.config.key_value_head_count() as i32;
        let attention_head_dimension = self.config.head_dimension() as i32;
        let attention_projection_head_dimension = attention_head_dimension * 2;
        let rotary_dimension = self.config.rotary_dimension() as i32;
        let owned_combined_qkv = match (
            precomputed_combined_qkv,
            &full_attention_weights.fused_qkv_projection,
        ) {
            (None, Some(fused_qkv)) => {
                Some(self.quantized_linear(hidden_states, &fused_qkv.combined)?)
            }
            _ => None,
        };
        let combined_qkv_ref = precomputed_combined_qkv.or(owned_combined_qkv.as_ref());
        if let Some(fused) = self.try_fused_qkv_norm_rope_gate_inputs(
            combined_qkv_ref,
            full_attention_weights,
            token_count,
            query_head_count,
            key_value_head_count,
            attention_head_dimension,
            attention_projection_head_dimension,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )? {
            return Ok(fused);
        }
        let (queries, output_gate, keys, values) = match combined_qkv_ref {
            Some(combined) => {
                let (query_width, key_width, value_width) =
                    match &full_attention_weights.fused_qkv_projection {
                        Some(fused_qkv) => (
                            fused_qkv.query_width,
                            fused_qkv.key_width,
                            fused_qkv.value_width,
                        ),
                        None => (
                            query_head_count * attention_projection_head_dimension,
                            key_value_head_count * attention_head_dimension,
                            key_value_head_count * attention_head_dimension,
                        ),
                    };
                self.split_fused_full_attention_qkv_widths(
                    combined,
                    (query_width, key_width, value_width),
                    token_count,
                    query_head_count,
                    key_value_head_count,
                    attention_head_dimension,
                    attention_projection_head_dimension,
                )?
            }
            None => self.project_full_attention_qkv(
                hidden_states,
                full_attention_weights,
                token_count,
                query_head_count,
                key_value_head_count,
                attention_head_dimension,
                attention_projection_head_dimension,
            )?,
        };
        self.normalize_and_rotate_attention_inputs(
            (queries, keys, values, output_gate),
            full_attention_weights,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )
    }

    fn normalize_and_rotate_attention_inputs(
        &self,
        (queries, keys, values, output_gate): (MlxArray, MlxArray, MlxArray, MlxArray),
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<RotatedAttentionInputs, TextExecutionError> {
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let fused_qk = self.try_fused_qk_norm_rope(
            (&queries, &keys),
            full_attention_weights,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )?;
        let (rotated_queries, rotated_keys, transposed_values) =
            if let Some((rotated_queries, rotated_keys)) = fused_qk {
                let transposed_values = self.runtime.transpose_axes(&values, &[0, 2, 1, 3])?;
                (rotated_queries, rotated_keys, transposed_values)
            } else {
                let normalized_queries = self.rms_normalize_attention_tensor(
                    &queries,
                    &full_attention_weights.query_normalization_weight,
                    rms_norm_epsilon,
                )?;
                let normalized_keys = self.rms_normalize_attention_tensor(
                    &keys,
                    &full_attention_weights.key_normalization_weight,
                    rms_norm_epsilon,
                )?;
                let (transposed_queries, transposed_keys, transposed_values) = self
                    .transpose_attention_heads_forward(
                        &normalized_queries,
                        &normalized_keys,
                        &values,
                    )?;
                let (rotated_queries, rotated_keys) = self.apply_rotary_positional_embedding(
                    &transposed_queries,
                    &transposed_keys,
                    token_position_offsets,
                    rotary_dimension,
                    rope_offset_tokens,
                )?;
                (rotated_queries, rotated_keys, transposed_values)
            };
        Ok(RotatedAttentionInputs {
            rotated_queries,
            rotated_keys,
            transposed_values,
            output_gate,
        })
    }

    /// Zero-copy fused QKV split, QK RMSNorm, head-first transpose, NeoX RoPE,
    /// and output-gate pack over a contiguous fused `[q_and_gate; k; v; ...]`
    /// tensor; skipped when differentiable plain operations or custom target
    /// RoPE scaling are active.
    #[allow(clippy::too_many_arguments)]
    fn try_fused_qkv_norm_rope_gate_inputs(
        &self,
        combined_qkv: Option<&MlxArray>,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_count: i32,
        query_head_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<Option<RotatedAttentionInputs>, TextExecutionError> {
        if self.attention_kernel() != Qwen3_5AttentionKernel::Fused
            || self.target_rope_scaling.is_some()
        {
            return Ok(None);
        }
        let (Some(combined), Some(kernels)) =
            (combined_qkv, self.fused_norm_rope_and_gate_kernels.as_ref())
        else {
            return Ok(None);
        };
        let expected_query_width = query_head_count * attention_projection_head_dimension;
        let expected_kv_width = key_value_head_count * attention_head_dimension;
        let expected_qkv_total = expected_query_width + 2 * expected_kv_width;
        let widths_match = match full_attention_weights.fused_qkv_projection.as_ref() {
            Some(fused_qkv) => {
                fused_qkv.query_width == expected_query_width
                    && fused_qkv.key_width == expected_kv_width
                    && fused_qkv.value_width == expected_kv_width
            }
            None => combined
                .shape()
                .get(2)
                .copied()
                .is_some_and(|cols| cols >= expected_qkv_total),
        };
        if combined.shape().get(1) != Some(&token_count) || !widths_match {
            return Ok(None);
        }
        Ok(kernels
            .try_fused_qkv_norm_rope_gate(
                &self.runtime,
                combined,
                query_head_count,
                key_value_head_count,
                attention_head_dimension,
                &full_attention_weights.query_normalization_weight,
                &full_attention_weights.key_normalization_weight,
                token_position_offsets,
                rotary_dimension,
                rope_offset_tokens,
                self.config.qwen4_exp_architecture().is_some(),
            )?
            .map(|fused| RotatedAttentionInputs {
                rotated_queries: fused.rotated_queries,
                rotated_keys: fused.rotated_keys,
                transposed_values: fused.transposed_values,
                output_gate: fused.output_gate,
            }))
    }

    /// Single fused Metal kernel for per-head QK RMSNorm, `[0,2,1,3]` transpose,
    /// and NeoX RoPE (#3177); skip when differentiable plain operations or custom
    /// target RoPE scaling (`linear` / `YaRN`, #3176) are active, and fall back
    /// to composed ops for 3D M-RoPE, FP32-promoted norm weights, or non-standard
    /// layouts.
    fn try_fused_qk_norm_rope(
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
    pub(in crate::model) fn run_full_attention_computation(
        &self,
        layer_index: Option<usize>,
        rotated_queries: &MlxArray,
        active_keys: &MlxArray,
        active_values: &MlxArray,
        output_gate: &MlxArray,
        score_scale: f32,
        output_projection_weights: &Qwen3_5DenseProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        let attention_shape = validate_full_attention_arguments(
            rotated_queries,
            active_keys,
            active_values,
            output_gate,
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
        self.gate_attended_and_project_mixer_out(
            layer_index,
            &attended,
            attention_shape.query_token_count,
            output_gate,
            output_projection_weights,
        )
    }

    /// Applies a model-defined RMS normalization to a single attention input
    /// tensor. Qwen normalizes both Q and K before attention but leaves V
    /// untouched; each vector is scaled by its learned weight against a small
    /// epsilon so the subsequent QK dot product stays numerically stable. This
    /// helper holds the exact normalization the model documents for a single
    /// vector; the parent calls it once for queries and once for keys.
    fn rms_normalize_attention_tensor(
        &self,
        input: &MlxArray,
        weight: &MlxArray,
        rms_norm_epsilon: f32,
    ) -> Result<MlxArray, TextExecutionError> {
        if self.config.qwen4_exp_architecture().is_none() {
            return Ok(self.runtime.rms_norm(input, weight, rms_norm_epsilon)?);
        }
        let head_dimension = input.shape().last().copied().unwrap_or(0);
        self.dispatch_grouped_rms_norm_or_composed(
            input,
            weight,
            crate::model_math::flash_next_attachments::GroupedRmsNormSpec {
                group_width: head_dimension,
                epsilon: rms_norm_epsilon,
            },
        )
    }

    /// Permutes the head axis forward for all three attention inputs. Linear
    /// projections produce [batch, tokens, heads, features]; MLX attention needs
    /// [batch, heads, tokens, features]. The same [0, 2, 1, 3] permutation
    /// applies identically to Q, K, and V so their head axes line up for the
    /// scaled dot-product step.
    fn transpose_attention_heads_forward(
        &self,
        queries: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let transposed_queries = self.runtime.transpose_axes(queries, &[0, 2, 1, 3])?;
        let transposed_keys = self.runtime.transpose_axes(keys, &[0, 2, 1, 3])?;
        let transposed_values = self.runtime.transpose_axes(values, &[0, 2, 1, 3])?;
        Ok((transposed_queries, transposed_keys, transposed_values))
    }

    /// Applies rotary positional embedding to the Q and K tensors so their dot
    /// product reflects relative position as well as feature similarity. The
    /// same rotation pattern applies to both; V is deliberately left unrotated.
    /// When per-token start offsets are supplied the model rotates each token by
    /// its own offset, otherwise a single fixed offset marks where this chunk
    /// begins in the running context.
    fn apply_rotary_positional_embedding(
        &self,
        queries: &MlxArray,
        keys: &MlxArray,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let rotated_queries = self.apply_target_rope_single(
            queries,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )?;
        let rotated_keys = self.apply_target_rope_single(
            keys,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )?;
        Ok((rotated_queries, rotated_keys))
    }
}
