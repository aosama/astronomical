//! Measures the MLX working buffers one expert layer's prompt step needs.
//!
//! The memory ledger sets MLX working buffers aside for one layer step, beside
//! the weights that step reads (issue #2221). Rather than assume an amount,
//! or wait for the first request to reveal it, the engine runs one
//! linear-attention and one full-attention layer at load over a chunk of the
//! size it will serve and reads MLX's peak. The dense path measures the same
//! way (`dense_layer_mlx_working_buffer_probe`).
//!
//! The probe's input is the embedding of a token sequence that walks the
//! vocabulary. An expert layer's cost depends on how many different experts
//! the chunk routes to: a constant input sends every token to the same few
//! experts and reads a page far smaller than a real prompt's.

use crate::Qwen4ExpModelBaseExt as _;
use crate::qwen3_5_core::model::probe_token_ids::vocabulary_walking_token_ids;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::layer_probe_shape::LayerProbeShape;
use crate::qwen3_5_text::model::paged_execution_mode::Qwen3_5MoEPagedExecutionMode;
use crate::qwen4_exp::growing_sequence::GrowingSequence;
use crate::qwen4_exp::request_state::{IndexerLayerState, Qwen4ExpRequestState};
use crate::{AstroDecoderStateCacheState, PerformanceAttribution};
use mlx_bridge::MlxDtype;
use text_generation::RequestDecoderStateStack;
use text_generation::execution_error::TextExecutionError;

/// One measured expert-layer prompt step.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProbedPromptLayerMlxWorkingBuffers {
    /// Tokens of the chunk the layer step ran over.
    pub span_token_count: u32,
    /// The step's peak beyond what was held before it, the state it wrote
    /// and the expert weights it read.
    pub mlx_working_buffer_bytes: u64,
    /// The same for one token through one layer, which is what a reply step
    /// is made of. Without it the ledger would know nothing about the reply
    /// phase when the first reply begins, and would keep nothing for it.
    pub reply_token_mlx_working_buffer_bytes: u64,
}

impl Qwen3_5Model {
    /// Measures a sparse model's prompt-layer MLX working buffers and remembers
    /// it. A dense model measures its own way and is left alone.
    ///
    /// A probe the limit cannot hold does not fail the load (#1902): the
    /// MLX working buffers stay unmeasured and the first real layer step
    /// measures it instead.
    pub fn probe_expert_layer_mlx_working_buffers(&self, probe_shape: LayerProbeShape) {
        if self.expert_pager.is_none() {
            return;
        }
        match self.measure_expert_layer_mlx_working_buffers(probe_shape) {
            Ok(probed_mlx_working_buffers) => {
                tracing::info!(
                    span_token_count = probed_mlx_working_buffers.span_token_count,
                    mlx_working_buffer_bytes = probed_mlx_working_buffers.mlx_working_buffer_bytes,
                    reply_token_mlx_working_buffer_bytes =
                        probed_mlx_working_buffers.reply_token_mlx_working_buffer_bytes,
                    "measured one expert layer's prompt MLX working buffers at load"
                );
                self.probed_prompt_layer_mlx_working_buffers
                    .set(Some(probed_mlx_working_buffers));
            }
            Err(probe_error) => tracing::warn!(
                error = %probe_error,
                "could not measure an expert layer's prompt MLX working buffers at load"
            ),
        }
    }

    /// The largest MLX working buffers either layer kind's prompt step needs at
    /// the probe shape.
    fn measure_expert_layer_mlx_working_buffers(
        &self,
        probe_shape: LayerProbeShape,
    ) -> Result<ProbedPromptLayerMlxWorkingBuffers, TextExecutionError> {
        let reply_token_shape = LayerProbeShape {
            prefill_chunk_token_count: 1,
            ..probe_shape
        };
        let mut mlx_working_buffer_bytes = 0_u64;
        let mut reply_token_mlx_working_buffer_bytes = 0_u64;
        for probe_layer_index in self.probe_layer_indexes() {
            mlx_working_buffer_bytes = mlx_working_buffer_bytes
                .max(self.measure_one_expert_layer_step(probe_layer_index, probe_shape, 0)?);
            if let Some(sparse_past_tokens) =
                self.qwen4_sparse_probe_past_token_count(probe_layer_index, probe_shape)
            {
                mlx_working_buffer_bytes =
                    mlx_working_buffer_bytes.max(self.measure_one_expert_layer_step(
                        probe_layer_index,
                        probe_shape,
                        sparse_past_tokens,
                    )?);
            }
            reply_token_mlx_working_buffer_bytes = reply_token_mlx_working_buffer_bytes.max(
                self.measure_one_expert_layer_step(probe_layer_index, reply_token_shape, 0)?,
            );
        }
        self.runtime
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()?;
        Ok(ProbedPromptLayerMlxWorkingBuffers {
            span_token_count: u32::try_from(probe_shape.prefill_chunk_token_count)
                .unwrap_or(u32::MAX),
            mlx_working_buffer_bytes,
            reply_token_mlx_working_buffer_bytes,
        })
    }

    /// Past-budget offset (`indexer_token_budget + indexer_compress_ratio`) for
    /// probing Qwen 4 full-attention sparse prefill `mlx_working_buffers` so
    /// `mlx_buffer_cache` bounds cover sparse indexer and top-K scratch (#3102).
    fn qwen4_sparse_probe_past_token_count(
        &self,
        layer_index: usize,
        probe_shape: LayerProbeShape,
    ) -> Option<i32> {
        let architecture = self.config.qwen4_exp_architecture()?;
        qwen4_sparse_probe_past_tokens_for_layer(
            self.config.decoder_layer_is_full_attention(layer_index),
            probe_shape.prefill_chunk_token_count,
            architecture.indexer_token_budget,
            architecture.indexer_compress_ratio,
        )
    }

    fn measure_one_expert_layer_step(
        &self,
        layer_index: usize,
        probe_shape: LayerProbeShape,
        past_token_count: i32,
    ) -> Result<u64, TextExecutionError> {
        let token_count = i32::try_from(probe_shape.prefill_chunk_token_count).map_err(|_| {
            TextExecutionError::InvalidInput {
                description: "the MLX working-buffer probe token count exceeds the MLX range",
            }
        })?;
        let layer_weights = self
            .weights
            .decoder_layer_weights
            .get(layer_index)
            .ok_or(TextExecutionError::MissingDecoderLayerWeights { layer_index })?;
        let mut request_decoder_state = self.prepare_probe_decoder_state(
            layer_index,
            probe_shape.full_attention_kv_state_growth_tokens,
            past_token_count,
        )?;
        self.runtime
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache()?;
        let active_bytes_before = self.runtime.memory_snapshot()?.active_memory_bytes() as u64;
        let context_bytes_before = request_decoder_state.payload_byte_count();
        let expert_storage_read_bytes_before_step = self
            .request_expert_storage_read_tally
            .expert_storage_read_byte_count();
        self.runtime.reset_peak_memory()?;
        // The input is made after the baseline: a real step holds its
        // hidden states too.
        // For Flash-Next this also starts the residual lanes and gives the
        // n-gram layer its tokens: they are part of a real step's buffers.
        let probe_input = self.build_probe_layer_input(token_count, &mut request_decoder_state)?;
        let (layer_model_state, qwen4_exp_state) =
            crate::qwen4_exp::request_state::layer_and_qwen4_exp_state(
                &mut request_decoder_state,
                layer_index,
            )?;
        let probe_output = self.forward_decoder_layer(
            &probe_input,
            token_count,
            past_token_count,
            layer_index,
            layer_weights,
            layer_model_state,
            None,
            None,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            qwen4_exp_state,
            &mut PerformanceAttribution::disabled(),
        )?;
        self.runtime.evaluate_arrays(&[&probe_output])?;
        let peak_bytes = self.runtime.memory_snapshot()?.peak_memory_bytes() as u64;
        // The expert weights the step read are what the ledger's slots hold,
        // and the newly written state is context; neither is MLX working buffers.
        let new_context_bytes = request_decoder_state
            .payload_byte_count()
            .saturating_sub(context_bytes_before);
        let streamed_expert_bytes = self
            .request_expert_storage_read_tally
            .expert_storage_read_byte_count()
            .saturating_sub(expert_storage_read_bytes_before_step);
        Ok(peak_bytes
            .saturating_sub(active_bytes_before)
            .saturating_sub(new_context_bytes)
            .saturating_sub(streamed_expert_bytes))
    }

    fn prepare_probe_decoder_state(
        &self,
        layer_index: usize,
        full_attention_kv_state_growth_tokens: i32,
        past_token_count: i32,
    ) -> Result<RequestDecoderStateStack, TextExecutionError> {
        let mut request_decoder_state =
            RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout_with_full_attention_kv_state_growth_tokens(
                &self.astro_decoder_state_cache_layout,
                full_attention_kv_state_growth_tokens,
            )?;
        if past_token_count > 0 {
            self.seed_qwen4_sparse_probe_past_state(
                &mut request_decoder_state,
                layer_index,
                past_token_count,
            )?;
        }
        Ok(request_decoder_state)
    }

    fn build_probe_layer_input(
        &self,
        token_count: i32,
        request_decoder_state: &mut RequestDecoderStateStack,
    ) -> Result<mlx_bridge::MlxArray, TextExecutionError> {
        let probe_token_ids_i32 =
            vocabulary_walking_token_ids(token_count, self.config.vocabulary_size());
        let probe_token_ids_u32: Vec<u32> = probe_token_ids_i32
            .iter()
            .map(|&token_id| token_id as u32)
            .collect();
        let token_indices = self
            .runtime
            .array_from_i32(&probe_token_ids_i32, &[1, token_count])?;
        self.flash_next().embed_forward_tokens_with_host_ids(
            &token_indices,
            Some(&probe_token_ids_u32),
            request_decoder_state,
        )
    }

    fn seed_qwen4_sparse_probe_past_state(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        layer_index: usize,
        past_token_count: i32,
    ) -> Result<(), TextExecutionError> {
        let Some(architecture) = self.config.qwen4_exp_architecture() else {
            return Ok(());
        };
        self.seed_probe_attention_kv_state(request_decoder_state, layer_index, past_token_count)?;
        self.seed_probe_qwen4_indexer_state(
            request_decoder_state,
            layer_index,
            past_token_count,
            &architecture,
        )?;
        self.evaluate_seeded_probe_state(request_decoder_state, layer_index)
    }

    fn seed_probe_attention_kv_state(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        layer_index: usize,
        past_token_count: i32,
    ) -> Result<(), TextExecutionError> {
        let key_value_head_count = self.config.key_value_head_count() as i32;
        let head_dimension = self.config.head_dimension() as i32;
        let zero_keys = self.runtime.zeros(
            &[1, key_value_head_count, past_token_count, head_dimension],
            MlxDtype::BFloat16,
        )?;
        let zero_values = self.runtime.zeros(
            &[1, key_value_head_count, past_token_count, head_dimension],
            MlxDtype::BFloat16,
        )?;
        // Quantized `astro_decoder_state_cache` slabs expect packed `UInt8`
        // trailing widths matching the active KV format, so raw BF16 zeros
        // must be encoded before seeding `AppendOnlyAttention`.
        let (stored_keys, stored_values) =
            self.encode_kv_tensors_for_storage(&zero_keys, &zero_values)?;
        if let Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) =
            request_decoder_state.layer_mut(layer_index)
        {
            let _ = attention.update_and_fetch(&self.runtime, &stored_keys, &stored_values, 0)?;
        }
        Ok(())
    }

    fn seed_probe_qwen4_indexer_state(
        &self,
        request_decoder_state: &mut RequestDecoderStateStack,
        layer_index: usize,
        past_token_count: i32,
        architecture: &crate::qwen3_5_core::configuration::Qwen4ExpArchitecture,
    ) -> Result<(), TextExecutionError> {
        let compress_ratio = architecture.indexer_compress_ratio as i32;
        let indexer_head_dimension = architecture.indexer_head_dimension as i32;
        let past_blocks = past_token_count / compress_ratio.max(1);
        let block_keys_tensor = self.runtime.zeros(
            &[1, 1, past_blocks, indexer_head_dimension],
            MlxDtype::BFloat16,
        )?;
        let tail_keys = self.runtime.zeros(
            &[1, compress_ratio, indexer_head_dimension],
            MlxDtype::BFloat16,
        )?;
        let mut block_keys = GrowingSequence::empty(
            &self.runtime,
            &[1, 1, 0, indexer_head_dimension],
            MlxDtype::BFloat16,
            2,
        )?;
        block_keys.append(&self.runtime, &block_keys_tensor)?;
        self.flash_next()
            .install_empty_qwen4_exp_state_if_needed(request_decoder_state)?;
        if let Some(qwen4_state) = request_decoder_state.family_state_mut::<Qwen4ExpRequestState>()
            && let Some(indexer_layer_slot) = qwen4_state.indexer_by_layer.get_mut(layer_index)
        {
            *indexer_layer_slot = Some(IndexerLayerState {
                block_keys,
                tail_keys,
                tail_token_count: 0,
                total_token_count: past_token_count,
                last_drafted_tail_window: None,
            });
        }
        Ok(())
    }

    fn evaluate_seeded_probe_state(
        &self,
        request_decoder_state: &RequestDecoderStateStack,
        layer_index: usize,
    ) -> Result<(), TextExecutionError> {
        let mut seeded_arrays = Vec::new();
        if let Some(AstroDecoderStateCacheState::AppendOnlyAttention { attention }) =
            request_decoder_state.layer(layer_index)
        {
            seeded_arrays.extend(attention.keys_state());
            seeded_arrays.extend(attention.values_state());
        }
        request_decoder_state.append_family_state_evaluation_arrays(&mut seeded_arrays);
        self.runtime.evaluate_arrays(&seeded_arrays)?;
        Ok(())
    }
}

pub(in crate::qwen3_5_text::model) fn qwen4_sparse_probe_past_tokens_for_layer(
    is_full_attention_layer: bool,
    prefill_chunk_token_count: usize,
    indexer_token_budget: u32,
    indexer_compress_ratio: u32,
) -> Option<i32> {
    if !is_full_attention_layer
        || prefill_chunk_token_count <= 1
        || indexer_token_budget == 0
        || indexer_compress_ratio == 0
    {
        return None;
    }
    let past_tokens = indexer_token_budget.checked_add(indexer_compress_ratio)?;
    i32::try_from(past_tokens).ok()
}

#[cfg(test)]
mod tests {
    use super::qwen4_sparse_probe_past_tokens_for_layer;

    #[test]
    fn should_compute_past_budget_sparse_probe_offset_only_for_full_attention_prefill() {
        // Negative cases: linear attention, single-token reply probe, zero geometry.
        assert_eq!(
            qwen4_sparse_probe_past_tokens_for_layer(false, 2_048, 2_048, 4),
            None
        );
        assert_eq!(
            qwen4_sparse_probe_past_tokens_for_layer(true, 1, 2_048, 4),
            None
        );
        assert_eq!(
            qwen4_sparse_probe_past_tokens_for_layer(true, 2_048, 0, 4),
            None
        );
        assert_eq!(
            qwen4_sparse_probe_past_tokens_for_layer(true, 2_048, 2_048, 0),
            None
        );
        // Boundary and positive cases.
        assert_eq!(
            qwen4_sparse_probe_past_tokens_for_layer(true, 2, 2_048, 4),
            Some(2_052)
        );
        assert_eq!(
            qwen4_sparse_probe_past_tokens_for_layer(true, 2_048, 2_048, 4),
            Some(2_052)
        );
    }
}
