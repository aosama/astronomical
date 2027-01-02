//! Apple Neural Engine full-attention input offload helpers for Qwen4 sparse
//! full-attention layers:
//! - **Thermal Offload (`attn_in.mlpackage`, #3662):** runs `[q; k; v]`
//!   (`2,048 -> 9,216`) synchronously on ANE while keeping `index_qk_proj`
//!   (`640` rows) on GPU.
//! - **Concurrent Overlap (`in_proj_z.mlpackage`, #3687):** prepares and
//!   flushes `CB1` for `q_gate` (`2,048 -> 4,096`) on ANE while GPU projects
//!   only the zero-copy `[0..5,760]` prefix (`[q_queries; k; v; index_qk]`) and
//!   runs QK-Norm/RoPE (`GATE_COL_OFFSET = -1`) + indexer + SDPA (`CB2`).

use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    InFlightAneOverlapJob, PrePreparedAneInputTiles,
};
use crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::PendingAneOverlapPlan;
use crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::{
    dispatch_prepared_ane_overlap, handle_ane_prefill_result,
};
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5FullAttentionWeights;
use crate::qwen3_5_core::model_math::fused_norm_rope_and_gate::FusedQkvGateLayout;
use crate::qwen3_5_core::model_math::fused_projections::FusedFullAttentionQkv;
use crate::qwen3_5_core::model_math::tensor_slicing;
use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen4_exp::state::layer_weights::SparseAttentionIndexerWeights;

/// Precomputed QKV + indexer projection outputs paired with optional concurrent
/// ANE `q_gate` overlap state for one sparse full-attention layer.
pub(super) struct SparseProjectedQkv {
    pub(super) combined_qkv: Option<(MlxArray, FusedQkvGateLayout)>,
    pub(super) indexer_qk: Option<MlxArray>,
    pub(super) async_output_gate: Option<PendingAneOverlapPlan>,
}

impl SparseProjectedQkv {
    pub(super) fn precomputed_qkv(
        &self,
    ) -> Option<crate::qwen3_5_core::model::full_attention::PrecomputedFullAttentionQkv<'_>> {
        self.combined_qkv.as_ref().map(|(combined, layout)| {
            crate::qwen3_5_core::model::full_attention::PrecomputedFullAttentionQkv {
                combined_qkv: combined,
                gate_layout: *layout,
            }
        })
    }
}

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_> {
    /// Launches concurrent ANE `q_gate` (`in_proj_z.mlpackage`) overlap on a
    /// full-attention layer when `AttentionInEngine` holds a slot for
    /// `layer_index`, projecting only the zero-copy `[q_queries; k; v; index_qk]`
    /// prefix (`5,760` rows) on GPU when `fused_qkv_projection` is de-interleaved
    /// (#3687).
    pub(super) fn try_prepare_async_full_attention_gate_and_prefix(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        pre_prepared_ane_tiles: Option<
            &crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles,
        >,
    ) -> Result<Option<SparseProjectedQkv>, TextExecutionError> {
        let Some(layer_index) = layer_index else {
            return Ok(None);
        };
        let shape = block_input.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return Ok(None);
        }
        let token_count = shape[1];
        let Some(async_gate) = self.try_prepare_async_output_gate_with_tiles(
            block_input,
            token_count,
            layer_index,
            pre_prepared_ane_tiles,
        )?
        else {
            return Ok(None);
        };
        if let Some(fused_qkv) = &attention_weights.fused_qkv_projection
            && fused_qkv.is_gate_deinterleaved()
            && let Some(prefix_proj) = fused_qkv.combined.slice_bound_output_rows(
                &self.runtime,
                0,
                fused_qkv.qkv_and_indexer_prefix_width(),
            )?
        {
            let combined_prefix = self.quantized_linear(block_input, &prefix_proj)?;
            let indexer_qk = if fused_qkv.indexer_qk_width > 0 {
                let offset = fused_qkv.indexer_qk_row_offset();
                Some(tensor_slicing::slice_last_dimension(
                    &self.runtime,
                    &combined_prefix,
                    offset,
                    offset + fused_qkv.indexer_qk_width,
                )?)
            } else {
                None
            };
            return Ok(Some(SparseProjectedQkv {
                combined_qkv: Some((combined_prefix, FusedQkvGateLayout::OmittedForAsyncAneGate)),
                indexer_qk,
                async_output_gate: Some(async_gate),
            }));
        }
        // Unfused checkpoints (or legacy interleaved fusion) still exercise
        // ANE `q_gate` overlap for parity while projecting GPU Q/K/V normally.
        let mut fallback =
            self.project_standard_fused_qkv_and_indexer(block_input, attention_weights)?;
        fallback.async_output_gate = Some(async_gate);
        Ok(Some(fallback))
    }

    /// Standard GPU fused `[q; k; v; index_qk; (q_gate)]` projection when no
    /// ANE `Attention-IN` or async `q_gate` offload is active.
    pub(super) fn project_standard_fused_qkv_and_indexer(
        &self,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
    ) -> Result<SparseProjectedQkv, TextExecutionError> {
        let Some(fused_qkv) = &attention_weights.fused_qkv_projection else {
            return Ok(SparseProjectedQkv {
                combined_qkv: None,
                indexer_qk: None,
                async_output_gate: None,
            });
        };
        if fused_qkv.indexer_qk_width <= 0 {
            return Ok(SparseProjectedQkv {
                combined_qkv: None,
                indexer_qk: None,
                async_output_gate: None,
            });
        }
        let combined = self.quantized_linear(block_input, &fused_qkv.combined)?;
        let indexer_start = fused_qkv.indexer_qk_row_offset();
        let indexer_qk = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &combined,
            indexer_start,
            indexer_start + fused_qkv.indexer_qk_width,
        )?;
        let gate_layout = fused_qkv
            .output_gate_row_offset()
            .map_or(FusedQkvGateLayout::Interleaved, |offset| {
                FusedQkvGateLayout::DeinterleavedAtOffset(offset)
            });
        Ok(SparseProjectedQkv {
            combined_qkv: Some((combined, gate_layout)),
            indexer_qk: Some(indexer_qk),
            async_output_gate: None,
        })
    }

    /// Tries all Apple Neural Engine projection paths for a sparse full-attention
    /// layer in priority order: pre-dispatched lookahead `Attention-IN`,
    /// intra-span async `Attention-IN`, synchronous `Attention-IN`, and async
    /// `q_gate` overlap.
    pub(super) fn try_project_sparse_attention_qkv_on_ane(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
        pre_prepared_ane_tiles: Option<&PrePreparedAneInputTiles>,
        pre_dispatched_ane_attention_in: Option<InFlightAneOverlapJob>,
    ) -> Result<Option<SparseProjectedQkv>, TextExecutionError> {
        if let Some(in_flight) = pre_dispatched_ane_attention_in
            && let Some(projected) = self.finish_in_flight_full_attention_in(
                layer_index.unwrap_or(0),
                in_flight,
                block_input,
                attention_weights,
                indexer,
            )?
        {
            return Ok(Some(projected));
        }
        if let Some(projected) = self.try_overlap_async_full_attention_in(
            layer_index,
            block_input,
            attention_weights,
            indexer,
            pre_prepared_ane_tiles,
        )? {
            return Ok(Some(projected));
        }
        if let Some(projected) = self.try_project_full_attention_in_on_ane(
            layer_index,
            block_input,
            attention_weights,
            indexer,
        )? {
            return Ok(Some(projected));
        }
        self.try_prepare_async_full_attention_gate_and_prefix(
            layer_index,
            block_input,
            attention_weights,
            pre_prepared_ane_tiles,
        )
    }

    /// Launches Intra-Span Roofline Token-Split full `Attention-IN` (`[q; k; v]`,
    /// `9,216` rows) on a sparse full-attention layer concurrently with GPU
    /// `index_qk_proj` (`640` rows) and trailing-token `[q; k; v]`.
    pub(super) fn try_overlap_async_full_attention_in(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
        pre_prepared_ane_tiles: Option<
            &crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles,
        >,
    ) -> Result<Option<SparseProjectedQkv>, TextExecutionError> {
        let Some(layer_index) = layer_index else {
            return Ok(None);
        };
        let Some(engine) = self.optional_accelerators.attention_in_engine.as_deref() else {
            return Ok(None);
        };
        let shape = block_input.shape();
        if shape.len() != 3 || shape[0] != 1 {
            return Ok(None);
        }
        let token_count = shape[1];
        if !engine.handles_async_full_attention_in(layer_index, token_count) {
            return Ok(None);
        }
        let ane_tiles = engine.roofline_split_ane_tile_count(layer_index, token_count);
        if ane_tiles == 0 {
            return Ok(None);
        }
        let offloaded_tokens = ((ane_tiles * engine.tile_token_count()) as i32).min(token_count);
        let ane_input =
            crate::qwen3_5_core::model::attention::attention_in_engine::slice_leading_tokens(
                &self.runtime,
                block_input,
                offloaded_tokens,
            )?;
        let qkv_width = full_attention_interleaved_qkv_width(self, attention_weights);
        let is_fail_closed = engine.is_fail_closed();
        let Some(prepared) = prepare_async_full_attention_in_tiles(
            engine,
            &self.runtime,
            layer_index,
            &ane_input,
            ane_tiles,
            qkv_width as usize,
            pre_prepared_ane_tiles,
        )?
        else {
            return Ok(None);
        };
        let (indexer_qk, gpu_tail_qkv) = self.enqueue_full_attention_gpu_companion(
            block_input,
            offloaded_tokens,
            token_count,
            qkv_width,
            attention_weights,
            indexer,
        )?;
        let Some(pending) = dispatch_prepared_ane_overlap(
            &self.runtime,
            "ANE async Attention-IN dispatch (Full-Attn)",
            layer_index,
            is_fail_closed,
            prepared,
        )?
        else {
            return Ok(None);
        };
        self.join_in_flight_full_attention_in(
            layer_index,
            InFlightAneOverlapJob {
                pending,
                offloaded_tokens,
                token_count,
                is_fail_closed,
            },
            block_input,
            indexer_qk,
            gpu_tail_qkv,
        )
    }

    pub(super) fn finish_in_flight_full_attention_in(
        &self,
        layer_index: usize,
        in_flight: crate::qwen3_5_core::model::attention::mixer_out_engine::InFlightAneOverlapJob,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
    ) -> Result<Option<SparseProjectedQkv>, TextExecutionError> {
        let qkv_width = full_attention_interleaved_qkv_width(self, attention_weights);
        let (indexer_qk, gpu_tail_qkv) = self.enqueue_full_attention_gpu_companion(
            block_input,
            in_flight.offloaded_tokens,
            in_flight.token_count,
            qkv_width,
            attention_weights,
            indexer,
        )?;
        self.join_in_flight_full_attention_in(
            layer_index,
            in_flight,
            block_input,
            indexer_qk,
            gpu_tail_qkv,
        )
    }

    fn enqueue_full_attention_gpu_companion(
        &self,
        block_input: &MlxArray,
        offloaded_tokens: i32,
        token_count: i32,
        qkv_width: i32,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
    ) -> Result<(Option<MlxArray>, Option<MlxArray>), TextExecutionError> {
        let shape = block_input.shape();
        let indexer_qk =
            self.project_indexer_qk_only_on_gpu(block_input, attention_weights, indexer)?;
        let gpu_tail_qkv = if offloaded_tokens < token_count {
            let tail_input = self.runtime.slice(
                block_input,
                &[0, offloaded_tokens, 0],
                &[1, token_count, shape[2]],
                &[1, 1, 1],
            )?;
            Some(self.project_interleaved_qkv_tail_on_gpu(
                &tail_input,
                attention_weights,
                qkv_width,
            )?)
        } else {
            None
        };
        match (&gpu_tail_qkv, &indexer_qk) {
            (Some(tail), Some(idx)) => self.runtime.async_eval_arrays(&[tail, idx])?,
            (Some(tail), None) => self.runtime.async_eval_arrays(&[tail])?,
            (None, Some(idx)) => self.runtime.async_eval_arrays(&[idx])?,
            (None, None) => {}
        }
        Ok((indexer_qk, gpu_tail_qkv))
    }

    fn join_in_flight_full_attention_in(
        &self,
        layer_index: usize,
        in_flight: crate::qwen3_5_core::model::attention::mixer_out_engine::InFlightAneOverlapJob,
        block_input: &MlxArray,
        indexer_qk: Option<MlxArray>,
        gpu_tail_qkv: Option<MlxArray>,
    ) -> Result<Option<SparseProjectedQkv>, TextExecutionError> {
        let ane_qkv = match in_flight
            .pending
            .join_output(&self.runtime, block_input.dtype())
        {
            Ok(projected) => projected,
            Err(error) => {
                crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::handle_ane_prefill_error(
                    "ANE async Attention-IN join (Full-Attn)",
                    layer_index,
                    in_flight.is_fail_closed,
                    &error,
                )?;
                return Ok(None);
            }
        };
        let combined_qkv = match gpu_tail_qkv {
            Some(tail_qkv) => self.runtime.concatenate_axis(&[&ane_qkv, &tail_qkv], 1)?,
            None => ane_qkv,
        };
        Ok(Some(SparseProjectedQkv {
            combined_qkv: Some((combined_qkv, FusedQkvGateLayout::Interleaved)),
            indexer_qk,
            async_output_gate: None,
        }))
    }

    /// Attempts to offload `[q; k; v]` onto ANE while computing `index_qk_proj`
    /// on GPU via zero-copy row slicing of the fused weight matrix (or the
    /// standalone indexer weight on unfused checkpoints).
    pub(super) fn try_project_full_attention_in_on_ane(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
    ) -> Result<Option<SparseProjectedQkv>, TextExecutionError> {
        let Some((layer_index, engine, token_count, tile_count, offloaded_tokens)) =
            self.eligible_full_attention_in_plan(layer_index, block_input)
        else {
            return Ok(None);
        };
        let qkv_width = full_attention_interleaved_qkv_width(self, attention_weights);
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
            crate::qwen3_5_core::model::attention::attention_in_engine::FullAttentionInRequest {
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
                crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::handle_ane_prefill_error(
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
            let tail_qkv = self.project_interleaved_qkv_tail_on_gpu(
                &tail_input,
                attention_weights,
                qkv_width,
            )?;
            self.runtime.concatenate_axis(&[&ane_qkv, &tail_qkv], 1)?
        };
        let indexer_qk =
            self.project_indexer_qk_only_on_gpu(block_input, attention_weights, indexer)?;
        Ok(Some(SparseProjectedQkv {
            combined_qkv: Some((combined_qkv, FusedQkvGateLayout::Interleaved)),
            indexer_qk,
            async_output_gate: None,
        }))
    }

    fn eligible_full_attention_in_plan(
        &self,
        layer_index: Option<usize>,
        block_input: &MlxArray,
    ) -> Option<(
        usize,
        &dyn crate::qwen3_5_core::model::attention::attention_in_engine::AttentionInEngine,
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

    fn project_interleaved_qkv_tail_on_gpu(
        &self,
        hidden_states: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        qkv_width: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(fused_qkv) = &attention_weights.fused_qkv_projection {
            if let Some(gate_offset) = fused_qkv.output_gate_row_offset() {
                return self.project_and_reinterleave_qkv_tail(
                    hidden_states,
                    fused_qkv,
                    gate_offset,
                );
            }
            if let Some(qkv_only) =
                fused_qkv
                    .combined
                    .slice_bound_output_rows(&self.runtime, 0, qkv_width)?
            {
                return self.quantized_linear(hidden_states, &qkv_only);
            }
        }
        let queries = self.quantized_linear(hidden_states, &attention_weights.query_projection)?;
        let keys = self.quantized_linear(hidden_states, &attention_weights.key_projection)?;
        let values = self.quantized_linear(hidden_states, &attention_weights.value_projection)?;
        Ok(self
            .runtime
            .concatenate_axis(&[&queries, &keys, &values], 2)?)
    }

    fn project_and_reinterleave_qkv_tail(
        &self,
        hidden_states: &MlxArray,
        fused_qkv: &FusedFullAttentionQkv,
        gate_offset: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let combined = self.quantized_linear(hidden_states, &fused_qkv.combined)?;
        let tail_tokens = hidden_states.shape()[1];
        let query_heads = self.config.query_head_count() as i32;
        let head_dim = self.config.head_dimension() as i32;
        let q_only = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &combined,
            0,
            fused_qkv.query_width,
        )?;
        let q_gate = tensor_slicing::slice_last_dimension(
            &self.runtime,
            &combined,
            gate_offset,
            gate_offset + fused_qkv.output_gate_width,
        )?;
        let kv_start = fused_qkv.query_width;
        let kv_end = kv_start + fused_qkv.key_width + fused_qkv.value_width;
        let kv_slice =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, kv_start, kv_end)?;
        let q_4d = self
            .runtime
            .reshape(&q_only, &[1, tail_tokens, query_heads, head_dim])?;
        let gate_4d = self
            .runtime
            .reshape(&q_gate, &[1, tail_tokens, query_heads, head_dim])?;
        let interleaved_q = self.runtime.reshape(
            &self.runtime.concatenate_axis(&[&q_4d, &gate_4d], 3)?,
            &[1, tail_tokens, query_heads * head_dim * 2],
        )?;
        Ok(self
            .runtime
            .concatenate_axis(&[&interleaved_q, &kv_slice], 2)?)
    }

    fn project_indexer_qk_only_on_gpu(
        &self,
        block_input: &MlxArray,
        attention_weights: &Qwen3_5FullAttentionWeights,
        indexer: Option<&SparseAttentionIndexerWeights>,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if let Some(fused_qkv) = &attention_weights.fused_qkv_projection
            && fused_qkv.indexer_qk_width > 0
            && let Some(indexer_slice) = fused_qkv.combined.slice_bound_output_rows(
                &self.runtime,
                fused_qkv.indexer_qk_row_offset(),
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

fn full_attention_interleaved_qkv_width(
    model: &crate::qwen4_exp::state::model_base_ext::Qwen4ModelRef<'_>,
    attention_weights: &Qwen3_5FullAttentionWeights,
) -> i32 {
    if let Some(fused_qkv) = &attention_weights.fused_qkv_projection {
        return fused_qkv.query_width
            + fused_qkv.output_gate_width
            + fused_qkv.key_width
            + fused_qkv.value_width;
    }
    let query_heads = model.config.query_head_count() as i32;
    let kv_heads = model.config.key_value_head_count() as i32;
    let head_dim = model.config.head_dimension() as i32;
    query_heads * (head_dim * 2) + 2 * kv_heads * head_dim
}

fn prepare_async_full_attention_in_tiles(
    engine: &dyn crate::qwen3_5_core::model::attention::attention_in_engine::AttentionInEngine,
    runtime: &runtime_integration::MlxRuntime,
    layer_index: usize,
    ane_input: &MlxArray,
    ane_tiles: usize,
    expected_output_channels: usize,
    pre_prepared_tiles: Option<
        &crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles,
    >,
) -> Result<
    Option<Box<dyn crate::qwen3_5_core::model::attention::attention_in_engine::PreparedLinearOutputGateTiles>>,
    TextExecutionError,
>{
    handle_ane_prefill_result(
        "ANE async Attention-IN prepare (Full-Attn)",
        layer_index,
        engine.is_fail_closed(),
        engine.prepare_async_full_attention_in(
            crate::qwen3_5_core::model::attention::attention_in_engine::FullAttentionInOverlapRequest {
                runtime,
                layer_index,
                hidden_states: ane_input,
                tile_count: ane_tiles,
                expected_output_channels,
                pre_prepared_tiles,
                should_flush_cb1: true,
            },
        ),
    )
}
