//! Full-attention Q/K/V and output-gate projection helpers for `Qwen3_5ModelBase`.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::qwen3_5_core::model_math::dense_projection::Qwen3_5DenseProjection;
use crate::qwen3_5_core::model_math::fused_projections::FusedFullAttentionQkv;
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

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_core::model) fn split_fused_full_attention_qkv(
        &self,
        combined: &MlxArray,
        fused_qkv: &FusedFullAttentionQkv,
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
