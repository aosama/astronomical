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

use super::base::Qwen3_5ModelBase;
use super::differentiable_attention::{Qwen3_5AttentionKernel, plain_operation_attention};
use super::full_attention_validation::validate_full_attention_arguments;
use crate::astro_decoder_state_cache::FullAttentionKeyValueState;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use crate::qwen3_5_core::model_math::tensor_slicing;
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
pub(crate) struct RotatedAttentionInputs {
    /// [batch, query heads, tokens, features]
    pub(crate) rotated_queries: MlxArray,
    /// [batch, key-value heads, tokens, features]
    pub(crate) rotated_keys: MlxArray,
    pub(crate) transposed_values: MlxArray,
    /// [batch, tokens, query heads x features]
    pub(crate) output_gate: MlxArray,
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
    // A generated token supplies one query against every astro decoder state cache key. That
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
    pub(crate) fn forward_full_attention_from_rotated(
        &self,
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
    pub(crate) fn rotated_attention_inputs_with_optional_combined(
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
        let (queries, output_gate, keys, values) = match (
            precomputed_combined_qkv,
            &full_attention_weights.fused_qkv_projection,
        ) {
            (Some(combined), Some(fused_qkv)) => self.split_fused_full_attention_qkv(
                combined,
                fused_qkv,
                token_count,
                query_head_count,
                key_value_head_count,
                attention_head_dimension,
                attention_projection_head_dimension,
            )?,
            _ => self.project_full_attention_qkv(
                hidden_states,
                full_attention_weights,
                token_count,
                query_head_count,
                key_value_head_count,
                attention_head_dimension,
                attention_projection_head_dimension,
            )?,
        };
        let rotary_dimension = self.config.rotary_dimension() as i32;
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let cast_back_to_input_dtype = self.config.qwen4_exp_architecture().is_some();
        // Single fused Metal kernel for per-head QK RMSNorm + [0,2,1,3]
        // transpose + NeoX RoPE (#3177); falls back to composed ops for 3D
        // multimodal M-RoPE, FP32-promoted Qwen3.5 norm weights, or non-standard layouts.
        let fused_qk = match self.fused_norm_rope_and_gate_kernels.as_ref() {
            Some(kernels) => kernels.try_qk_norm_rope(
                &self.runtime,
                &queries,
                &keys,
                &full_attention_weights.query_normalization_weight,
                &full_attention_weights.key_normalization_weight,
                token_position_offsets,
                rotary_dimension,
                rope_offset_tokens,
                cast_back_to_input_dtype,
            )?,
            None => None,
        };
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

    #[allow(clippy::too_many_arguments)]
    fn project_full_attention_qkv(
        &self,
        hidden_states: &MlxArray,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_count: i32,
        query_head_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        if let Some(fused_qkv) = &full_attention_weights.fused_qkv_projection {
            return self.project_fused_full_attention_qkv(
                hidden_states,
                fused_qkv,
                token_count,
                query_head_count,
                key_value_head_count,
                attention_head_dimension,
                attention_projection_head_dimension,
            );
        }
        // Share one signed Hadamard rotation (and fused group sums when
        // register-ordered) across Q, K, and V since all three read the same
        // normalized input tensor.
        let shared_input = self.shared_projection_source(hidden_states);
        let (queries, output_gate) = self.prepare_query_vectors_and_output_gate(
            &shared_input,
            &full_attention_weights.query_projection,
            token_count,
            query_head_count,
            attention_head_dimension,
            attention_projection_head_dimension,
        )?;
        let keys = self.project_key_value_tensors(
            &shared_input,
            &full_attention_weights.key_projection,
            token_count,
            key_value_head_count,
            attention_head_dimension,
        )?;
        let values = self.project_key_value_tensors(
            &shared_input,
            &full_attention_weights.value_projection,
            token_count,
            key_value_head_count,
            attention_head_dimension,
        )?;
        Ok((queries, output_gate, keys, values))
    }

    /// Appends this step's rotated keys and transposed values to the append-only
    /// KV state and returns views over the complete used prefix. Only the new
    /// tensors are stored; the owner grows storage in fixed steps to avoid
    /// copying all prior context for each generated token. The returned views
    /// span [0..offset] and already include this step's new positions.
    pub(crate) fn append_rotated_tensors_to_kv_state(
        &self,
        kv_state: &mut FullAttentionKeyValueState,
        rotated_keys: &MlxArray,
        transposed_values: &MlxArray,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let previous_storage_offset_tokens = kv_state.offset_tokens();
        let (active_keys, active_values) = kv_state.update_and_fetch(
            &self.runtime,
            rotated_keys,
            transposed_values,
            previous_storage_offset_tokens,
        )?;
        Ok((active_keys, active_values))
    }

    /// Executes the foundational attention formula against the active key/value
    /// prefix, applies Qwen's learned output gate, and projects the blended
    /// outputs back into the decoder's hidden-size space. The attention step is
    /// one scaled dot-product calculation; this helper wraps it with the final
    /// learned projection so the caller gets the hidden-size result ready for
    /// the residual stream.
    pub(super) fn run_full_attention_computation(
        &self,
        rotated_queries: &MlxArray,
        active_keys: &MlxArray,
        active_values: &MlxArray,
        output_gate: &MlxArray,
        score_scale: f32,
        output_projection_weights: &Qwen3_5DenseProjection,
    ) -> Result<MlxArray, TextExecutionError> {
        let gated_output = qwen3_5_full_attention_step(
            &self.runtime,
            &self.compiled_elementwise_graphs,
            rotated_queries,
            active_keys,
            active_values,
            output_gate,
            score_scale,
            self.attention_kernel(),
        )?;

        // Final learned projection: mix the concatenated head outputs back into
        // the decoder's hidden-size space.
        self.quantized_linear(&gated_output, output_projection_weights)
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
        self.grouped_rms_norm_or_composed(input, weight, head_dimension, rms_norm_epsilon)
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
        // Rope base is the model's rotary theta, read from configuration the
        // same way it was read at the layer's start.
        let rope_base = f32::from_bits(self.config.rope_theta_bits());
        let (rotated_queries, rotated_keys) =
            if let Some(token_position_offsets) = token_position_offsets {
                (
                    self.runtime.rope_with_token_position_offsets(
                        queries,
                        token_position_offsets,
                        rotary_dimension,
                        rope_base,
                    )?,
                    self.runtime.rope_with_token_position_offsets(
                        keys,
                        token_position_offsets,
                        rotary_dimension,
                        rope_base,
                    )?,
                )
            } else {
                (
                    self.runtime
                        .rope(queries, rotary_dimension, rope_base, rope_offset_tokens)?,
                    self.runtime
                        .rope(keys, rotary_dimension, rope_base, rope_offset_tokens)?,
                )
            };
        Ok((rotated_queries, rotated_keys))
    }

    /// Produces the attention query vectors and the learned output gate from the
    /// hidden-state vectors. Qwen packs two same-sized halves into one query
    /// projection: the query half asks what information the current token should
    /// retrieve, and the gate half controls how much of the attention output
    /// survives. The projection is reshaped onto the head axis, the packed
    /// halves are sliced apart, and the gate is flattened into the
    /// [batch, tokens, heads x features] layout the attention output already
    /// uses so the gate can be applied without further reshaping.
    fn prepare_query_vectors_and_output_gate(
        &self,
        shared_input: &super::register_ordered_projections::SharedProjectionSource<'_>,
        query_projection_weight: &Qwen3_5DenseProjection,
        token_count: i32,
        query_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        // First learned projection: turn each hidden-state vector into the
        // combined query-and-gate features. Quantization changes how the matrix
        // is stored and evaluated, not the mathematical role of this projection.
        let query_projection = shared_input.project(query_projection_weight)?;
        self.split_query_vectors_and_output_gate(
            &query_projection,
            token_count,
            query_head_count,
            attention_head_dimension,
            attention_projection_head_dimension,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_fused_full_attention_qkv(
        &self,
        hidden_states: &MlxArray,
        fused_qkv: &crate::qwen3_5_core::model_math::fused_projections::FusedFullAttentionQkv,
        token_count: i32,
        query_head_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let combined = self.quantized_linear(hidden_states, &fused_qkv.combined)?;
        self.split_fused_full_attention_qkv(
            &combined,
            fused_qkv,
            token_count,
            query_head_count,
            key_value_head_count,
            attention_head_dimension,
            attention_projection_head_dimension,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn split_fused_full_attention_qkv(
        &self,
        combined: &MlxArray,
        fused_qkv: &crate::qwen3_5_core::model_math::fused_projections::FusedFullAttentionQkv,
        token_count: i32,
        query_head_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let query_end = fused_qkv.query_width;
        let key_end = query_end + fused_qkv.key_width;
        let value_end = key_end + fused_qkv.value_width;
        let query_projection =
            tensor_slicing::slice_last_dimension(&self.runtime, combined, 0, query_end)?;
        let raw_keys =
            tensor_slicing::slice_last_dimension(&self.runtime, combined, query_end, key_end)?;
        let raw_values =
            tensor_slicing::slice_last_dimension(&self.runtime, combined, key_end, value_end)?;
        let (queries, output_gate) = self.split_query_vectors_and_output_gate(
            &query_projection,
            token_count,
            query_head_count,
            attention_head_dimension,
            attention_projection_head_dimension,
        )?;
        let head_shape = [
            -1,
            token_count,
            key_value_head_count,
            attention_head_dimension,
        ];
        let keys = self.runtime.reshape(&raw_keys, &head_shape)?;
        let values = self.runtime.reshape(&raw_values, &head_shape)?;
        Ok((queries, output_gate, keys, values))
    }

    fn split_query_vectors_and_output_gate(
        &self,
        query_projection: &MlxArray,
        token_count: i32,
        query_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        // Expose the Q-head axis and the two packed halves:
        // [batch, tokens, query_heads, 2 x features_per_head].
        let query_projection = self.runtime.reshape(
            query_projection,
            &[
                -1,
                token_count,
                query_head_count,
                attention_projection_head_dimension,
            ],
        )?;

        // The first half of each packed vector is Q, the vector that asks what
        // information the current token should retrieve from the context.
        let queries = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &query_projection,
            0,
            attention_head_dimension,
        )?;

        // The second half is the output gate. It is not part of the QK score;
        // it controls the attention output after the value vectors are blended.
        let output_gate = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &query_projection,
            attention_head_dimension,
            attention_projection_head_dimension,
        )?;

        // Later attention output has all head features beside each other, so
        // flatten the gate from [heads, features_per_head] into that same shape.
        let output_gate = self.runtime.reshape(
            &output_gate,
            &[-1, token_count, query_head_count * attention_head_dimension],
        )?;

        Ok((queries, output_gate))
    }

    /// Applies one learned projection to the hidden-state vectors and reshapes
    /// the result onto the grouped-query head axis. The key and value
    /// projections share this exact shape ([batch, tokens, key_value_heads,
    /// features_per_head]) so each key position owns one matching value position
    /// in the KV state; the caller supplies which projection's weights to use.
    fn project_key_value_tensors(
        &self,
        shared_input: &super::register_ordered_projections::SharedProjectionSource<'_>,
        projection_weights: &Qwen3_5DenseProjection,
        token_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let projected_values = shared_input.project(projection_weights)?;
        let projected_values = self.runtime.reshape(
            &projected_values,
            &[
                -1,
                token_count,
                key_value_head_count,
                attention_head_dimension,
            ],
        )?;
        Ok(projected_values)
    }
}
