//! Apple Neural Engine `Attention-IN` Thermal Offload helper (`2,048 -> 9,216`
//! `[q; k; v]`) for Qwen4 sparse full-attention layers, keeping the compact
//! `640`-row `index_qk_proj` on GPU for exact QSA top-K block selection (#3662).

use mlx_bridge::MlxArray;
use qwen_model_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use text_generation::execution_error::TextExecutionError;

use crate::state::layer_weights::SparseAttentionIndexerWeights;

/// Precomputed ANE `[q; k; v]` + GPU `index_qk_proj` outputs for a sparse
/// full-attention layer.
pub(super) struct SparseAnePrecomputedQkv {
    pub(super) combined_qkv: Option<MlxArray>,
    pub(super) indexer_qk: Option<MlxArray>,
}

impl crate::state::model_base_ext::Qwen4ModelRef<'_> {
    /// Attempts to offload `[q; k; v]` onto ANE while computing `index_qk_proj`
    /// on GPU via zero-copy row slicing of the fused weight matrix (or the
    /// standalone indexer weight on unfused checkpoints).
    pub(super) fn try_project_full_attention_in_on_ane(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
    ) -> Result<Option<SparseAnePrecomputedQkv>, TextExecutionError> {
        let Some((layer_index, engine, token_count, tile_count, offloaded_tokens)) =
            self.eligible_full_attention_in_plan(layer_index, block_input)
        else {
            return Ok(None);
        };
        let qkv_width = full_attention_qkv_width(self, attention_weights);
        let shape = block_input.shape();
        let ane_input = if offloaded_tokens == token_count {
            block_input.retain()?
        } else {
            self.runtime.slice(
                block_input,
                &[0, 0, 0],
                &[1, offloaded_tokens, shape[2]],
                &[1, 1, 1],
            )?
        };
        let ane_qkv = match engine.project_full_attention_in(
            qwen_model_core::model::attention::attention_in_engine::FullAttentionInRequest {
                runtime: &self.runtime,
                layer_index,
                hidden_states: &ane_input,
                tile_count,
                expected_output_channels: qkv_width as usize,
                result_dtype: block_input.dtype(),
            },
        ) {
            Ok(projected) => projected,
            Err(error) => {
                qwen_model_core::model::gated_delta_layers::gated_delta_ane_prefill::handle_ane_prefill_error(
                    "ANE Attention-IN (Full-Attn)",
                    layer_index,
                    engine.is_fail_closed(),
                    &error,
                )?;
                return Ok(None);
            }
        };
        let combined_qkv = if offloaded_tokens == token_count {
            ane_qkv
        } else {
            let tail_input = self.runtime.slice(
                block_input,
                &[0, offloaded_tokens, 0],
                &[1, token_count, shape[2]],
                &[1, 1, 1],
            )?;
            let tail_qkv =
                self.project_full_qkv_only_on_gpu(&tail_input, attention_weights, qkv_width)?;
            self.runtime.concatenate_axis(&[&ane_qkv, &tail_qkv], 1)?
        };
        let indexer_qk = self.project_indexer_qk_only_on_gpu(
            block_input,
            attention_weights,
            indexer,
            qkv_width,
        )?;
        Ok(Some(SparseAnePrecomputedQkv {
            combined_qkv: Some(combined_qkv),
            indexer_qk,
        }))
    }

    fn eligible_full_attention_in_plan(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
    ) -> Option<(
        usize,
        &dyn qwen_model_core::model::attention::attention_in_engine::AttentionInEngine,
        i32,
        usize,
        i32,
    )> {
        let layer_index = layer_index?;
        let engine = self.optional_accelerators.attention_in_engine.as_deref()?;
        let shape = block_input.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return None;
        }
        let token_count = shape[1];
        if !engine.handles_full_attention_in(layer_index, token_count) {
            return None;
        }
        let tile_width = i32::try_from(engine.tile_token_count()).ok()?;
        if tile_width <= 0 || token_count < tile_width {
            return None;
        }
        let tile_count = (token_count / tile_width) as usize;
        let offloaded_tokens = (tile_count as i32) * tile_width;
        Some((
            layer_index,
            engine,
            token_count,
            tile_count,
            offloaded_tokens,
        ))
    }

    fn project_full_qkv_only_on_gpu(
        &self,
        hidden_states: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        qkv_width: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(fused_qkv) = &attention_weights.fused_qkv_projection
            && let Some(qkv_only) =
                fused_qkv
                    .combined
                    .slice_bound_output_rows(&self.runtime, 0, qkv_width)?
        {
            return self.quantized_linear(hidden_states, &qkv_only);
        }
        let queries = self.quantized_linear(hidden_states, &attention_weights.query_projection)?;
        let keys = self.quantized_linear(hidden_states, &attention_weights.key_projection)?;
        let values = self.quantized_linear(hidden_states, &attention_weights.value_projection)?;
        Ok(self
            .runtime
            .concatenate_axis(&[&queries, &keys, &values], 2)?)
    }

    fn project_indexer_qk_only_on_gpu(
        &self,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
        qkv_width: i32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if let Some(fused_qkv) = &attention_weights.fused_qkv_projection
            && fused_qkv.indexer_qk_width > 0
            && let Some(indexer_slice) = fused_qkv.combined.slice_bound_output_rows(
                &self.runtime,
                qkv_width,
                fused_qkv.indexer_qk_width,
            )?
        {
            return Ok(Some(self.quantized_linear(block_input, &indexer_slice)?));
        }
        let Some(indexer) = indexer else {
            return Ok(None);
        };
        Ok(Some(self.quantized_linear(
            block_input,
            &indexer.query_key_projection,
        )?))
    }
}

fn full_attention_qkv_width(
    model: &crate::state::model_base_ext::Qwen4ModelRef<'_>,
    attention_weights: &Qwen3_5FullAttentionWeights,
) -> i32 {
    if let Some(fused_qkv) = &attention_weights.fused_qkv_projection {
        return fused_qkv.query_width + fused_qkv.key_width + fused_qkv.value_width;
    }
    let query_heads = model.config.query_head_count() as i32;
    let kv_heads = model.config.key_value_head_count() as i32;
    let head_dim = model.config.head_dimension() as i32;
    query_heads * (head_dim * 2) + 2 * kv_heads * head_dim
}
