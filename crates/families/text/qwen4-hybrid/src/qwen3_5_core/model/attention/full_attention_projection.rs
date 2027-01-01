//! Full-attention Q/K/V and output-gate projection helpers for `Qwen3_5ModelBase`.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model::full_attention::FullAttentionOutputGate;
use crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::{
    PendingAneOverlapPlan, join_async_ane_output_gate_flat,
};
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use crate::qwen3_5_core::model_math::fused_norm_rope_and_gate::FusedQkvGateLayout;
use crate::qwen3_5_core::model_math::tensor_slicing;

impl Qwen3_5ModelBase {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_core::model) fn project_full_attention_qkv(
        &self,
        hidden_states: &MlxArray,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_count: i32,
        query_head_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        // Share one `ProjectionInput` (with memoized group sums when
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

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_core::model) fn split_fused_full_attention_qkv_with_layout(
        &self,
        combined: &MlxArray,
        gate_layout: FusedQkvGateLayout,
        (query_width, key_width, value_width): (i32, i32, i32),
        token_count: i32,
        query_head_count: i32,
        key_value_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, Option<MlxArray>, MlxArray, MlxArray), TextExecutionError> {
        let query_end = query_width;
        let key_end = query_end + key_width;
        let value_end = key_end + value_width;
        let query_projection =
            tensor_slicing::slice_last_dimension(&self.runtime, combined, 0, query_end)?;
        let raw_keys =
            tensor_slicing::slice_last_dimension(&self.runtime, combined, query_end, key_end)?;
        let raw_values =
            tensor_slicing::slice_last_dimension(&self.runtime, combined, key_end, value_end)?;
        let (queries, output_gate) = match gate_layout {
            FusedQkvGateLayout::Interleaved => {
                let (queries, gate) = self.split_query_vectors_and_output_gate(
                    &query_projection,
                    token_count,
                    query_head_count,
                    attention_head_dimension,
                    attention_projection_head_dimension,
                )?;
                (queries, Some(gate))
            }
            FusedQkvGateLayout::DeinterleavedAtOffset(gate_offset) => {
                let queries = self.runtime.reshape(
                    &query_projection,
                    &[-1, token_count, query_head_count, attention_head_dimension],
                )?;
                let gate = tensor_slicing::slice_last_dimension(
                    &self.runtime,
                    combined,
                    gate_offset,
                    gate_offset + query_head_count * attention_head_dimension,
                )?;
                (queries, Some(gate))
            }
            FusedQkvGateLayout::OmittedForAsyncAneGate => {
                let queries = self.runtime.reshape(
                    &query_projection,
                    &[-1, token_count, query_head_count, attention_head_dimension],
                )?;
                (queries, None)
            }
        };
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

    /// Resolves a full-attention layer's output gate: returns a GPU-computed
    /// gate directly, or flushes `cb2_roots`, dispatches and joins the
    /// concurrent ANE `q_gate` (`in_proj_z.mlpackage`) projection, and computes
    /// any `< tile_token_count` trailing tokens on GPU (#3687).
    pub fn resolve_full_attention_output_gate(
        &self,
        output_gate: FullAttentionOutputGate<'_>,
        layer_index: Option<usize>,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        cb2_roots: &[&MlxArray],
    ) -> Result<MlxArray, TextExecutionError> {
        match output_gate {
            FullAttentionOutputGate::Precomputed(gate) => Ok(gate),
            FullAttentionOutputGate::AsyncAne { plan, block_input } => self
                .finish_async_full_attention_output_gate(
                    plan,
                    layer_index.unwrap_or(0),
                    block_input,
                    full_attention_weights,
                    cb2_roots,
                ),
        }
    }

    fn finish_async_full_attention_output_gate(
        &self,
        plan: PendingAneOverlapPlan,
        decoder_layer_index: usize,
        block_input: &MlxArray,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        cb2_roots: &[&MlxArray],
    ) -> Result<MlxArray, TextExecutionError> {
        join_async_ane_output_gate_flat(
            &self.runtime,
            plan,
            decoder_layer_index,
            "ANE full-attention q_gate overlap",
            block_input,
            cb2_roots,
            |hidden| {
                self.project_full_attention_output_gate_gpu_fallback(hidden, full_attention_weights)
            },
        )
    }

    fn project_full_attention_output_gate_gpu_fallback(
        &self,
        hidden_states: &MlxArray,
        full_attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(fused_qkv) = &full_attention_weights.fused_qkv_projection
            && let Some(gate_offset) = fused_qkv.output_gate_row_offset()
            && let Some(gate_proj) = fused_qkv.combined.slice_bound_output_rows(
                &self.runtime,
                gate_offset,
                fused_qkv.output_gate_width,
            )?
        {
            return self.quantized_linear(hidden_states, &gate_proj);
        }
        let token_count = hidden_states.shape()[1];
        let query_head_count = self.config.query_head_count() as i32;
        let head_dim = self.config.head_dimension() as i32;
        let query_projection = if let Some(fused_qkv) = &full_attention_weights.fused_qkv_projection
            && let Some(q_proj) = fused_qkv.combined.slice_bound_output_rows(
                &self.runtime,
                0,
                fused_qkv.query_width,
            )? {
            self.quantized_linear(hidden_states, &q_proj)?
        } else {
            self.quantized_linear(hidden_states, &full_attention_weights.query_projection)?
        };
        let (_, output_gate) = self.split_query_vectors_and_output_gate(
            &query_projection,
            token_count,
            query_head_count,
            head_dim,
            head_dim * 2,
        )?;
        Ok(output_gate)
    }

    /// Produces the attention query vectors and the learned output gate from the
    /// hidden-state vectors. Qwen packs two same-sized halves into one query
    /// projection: the query half asks what information the current token should
    /// retrieve, and the gate half controls how much of the attention output
    /// survives.
    fn prepare_query_vectors_and_output_gate(
        &self,
        shared_input: &crate::qwen3_5_core::model::register_ordered_projections::SharedProjectionSource<'_>,
        query_projection_weight: &Qwen3_5DenseProjection,
        token_count: i32,
        query_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let query_projection = shared_input.project(query_projection_weight)?;
        self.split_query_vectors_and_output_gate(
            &query_projection,
            token_count,
            query_head_count,
            attention_head_dimension,
            attention_projection_head_dimension,
        )
    }

    fn split_query_vectors_and_output_gate(
        &self,
        query_projection: &MlxArray,
        token_count: i32,
        query_head_count: i32,
        attention_head_dimension: i32,
        attention_projection_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let query_projection = self.runtime.reshape(
            query_projection,
            &[
                -1,
                token_count,
                query_head_count,
                attention_projection_head_dimension,
            ],
        )?;
        let queries = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &query_projection,
            0,
            attention_head_dimension,
        )?;
        let output_gate = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &query_projection,
            attention_head_dimension,
            attention_projection_head_dimension,
        )?;
        let output_gate = self.runtime.reshape(
            &output_gate,
            &[-1, token_count, query_head_count * attention_head_dimension],
        )?;
        Ok((queries, output_gate))
    }

    pub(in crate::qwen3_5_core::model) fn normalize_and_rotate_attention_qkv(
        &self,
        (queries, keys, values): (&MlxArray, &MlxArray, &MlxArray),
        full_attention_weights: &Qwen3_5FullAttentionWeights,
        token_position_offsets: Option<&MlxArray>,
        rotary_dimension: i32,
        rope_offset_tokens: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let fused_qk = self.try_fused_qk_norm_rope(
            (queries, keys),
            full_attention_weights,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )?;
        if let Some((rotated_queries, rotated_keys)) = fused_qk {
            let transposed_values = self.runtime.transpose_axes(values, &[0, 2, 1, 3])?;
            return Ok((rotated_queries, rotated_keys, transposed_values));
        }
        let normalized_queries = self.rms_normalize_attention_tensor(
            queries,
            &full_attention_weights.query_normalization_weight,
            rms_norm_epsilon,
        )?;
        let normalized_keys = self.rms_normalize_attention_tensor(
            keys,
            &full_attention_weights.key_normalization_weight,
            rms_norm_epsilon,
        )?;
        let transposed_queries = self
            .runtime
            .transpose_axes(&normalized_queries, &[0, 2, 1, 3])?;
        let transposed_keys = self
            .runtime
            .transpose_axes(&normalized_keys, &[0, 2, 1, 3])?;
        let transposed_values = self.runtime.transpose_axes(values, &[0, 2, 1, 3])?;
        let rotated_queries = self.apply_target_rope_single(
            &transposed_queries,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )?;
        let rotated_keys = self.apply_target_rope_single(
            &transposed_keys,
            token_position_offsets,
            rotary_dimension,
            rope_offset_tokens,
        )?;
        Ok((rotated_queries, rotated_keys, transposed_values))
    }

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
            crate::qwen3_5_core::model_math::flash_next_attachments::GroupedRmsNormSpec {
                group_width: head_dimension,
                epsilon: rms_norm_epsilon,
            },
        )
    }

    /// Applies one learned projection to the hidden-state vectors and reshapes
    /// the result onto the grouped-query head axis.
    fn project_key_value_tensors(
        &self,
        shared_input: &crate::qwen3_5_core::model::register_ordered_projections::SharedProjectionSource<'_>,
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

pub(in crate::qwen3_5_core::model) fn full_attention_split_widths(
    gate_layout: FusedQkvGateLayout,
    full_attention_weights: &Qwen3_5FullAttentionWeights,
    query_head_count: i32,
    key_value_head_count: i32,
    attention_head_dimension: i32,
) -> (i32, i32, i32) {
    let kv_width = key_value_head_count * attention_head_dimension;
    match gate_layout {
        FusedQkvGateLayout::Interleaved => (
            query_head_count * attention_head_dimension * 2,
            kv_width,
            kv_width,
        ),
        FusedQkvGateLayout::DeinterleavedAtOffset(_)
        | FusedQkvGateLayout::OmittedForAsyncAneGate => {
            match &full_attention_weights.fused_qkv_projection {
                Some(fused_qkv) if fused_qkv.is_gate_deinterleaved() => (
                    fused_qkv.query_width,
                    fused_qkv.key_width,
                    fused_qkv.value_width,
                ),
                _ => (
                    query_head_count * attention_head_dimension,
                    kv_width,
                    kv_width,
                ),
            }
        }
    }
}
