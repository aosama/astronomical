//! Asynchronous and synchronous full `Attention-IN` (`[qkv; b; a; z]`,
//! `12,352` channels) ANE prefill overlap helpers for Gated DeltaNet layers.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use super::gated_delta::ProjectedLinearAttentionInputs;
use super::gated_delta_ane_prefill::{
    handle_ane_prefill_error, slice_ane_tiled_prefix, slice_trailing_tokens,
};
use crate::qwen3_5_core::model::attention::attention_in_engine::{
    AttentionInEngine, FullAttentionInOverlapRequest, FullAttentionInRequest,
    PreparedLinearOutputGateTiles, slice_leading_tokens,
};
use crate::qwen3_5_core::model::attention::mixer_out_engine::{
    InFlightAneOverlapJob, PendingAneOverlapOutput, PrePreparedAneInputTiles,
};
use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model_math::decoder_layer_weights::{
    Qwen3_5AttentionWeights, Qwen3_5LinearAttentionWeights,
};
use crate::qwen3_5_core::model_math::tensor_slicing;

pub(in crate::qwen3_5_core::model) struct ActiveAttentionInTiledPrefix<'a> {
    pub(in crate::qwen3_5_core::model) engine: &'a dyn AttentionInEngine,
    pub(in crate::qwen3_5_core::model) tile_count: usize,
    pub(in crate::qwen3_5_core::model) offloaded_tokens: i32,
    pub(in crate::qwen3_5_core::model) ane_input: MlxArray,
}

/// Returns the active engine and leading tiled prefix when the attached
/// `AttentionInEngine` satisfies `predicate` and `hidden_states` has at least
/// one full ANE tile.
pub(in crate::qwen3_5_core::model) fn active_attention_in_tiled_prefix<'a>(
    model: &'a Qwen3_5ModelBase,
    hidden_states: &MlxArray,
    predicate: impl FnOnce(&dyn AttentionInEngine) -> bool,
) -> Result<Option<ActiveAttentionInTiledPrefix<'a>>, TextExecutionError> {
    let Some(engine) = model
        .optional_accelerators
        .attention_in_engine
        .as_deref()
        .filter(|engine| predicate(*engine))
    else {
        return Ok(None);
    };
    let Some((tile_count, offloaded_tokens, ane_input)) =
        slice_ane_tiled_prefix(&model.runtime, hidden_states, engine.tile_token_count())?
    else {
        return Ok(None);
    };
    Ok(Some(ActiveAttentionInTiledPrefix {
        engine,
        tile_count,
        offloaded_tokens,
        ane_input,
    }))
}

/// Dispatches a prepared async ANE overlap batch after GPU companion enqueue,
/// applying fail-closed vs live-serving fallback handling.
pub(crate) fn dispatch_prepared_ane_overlap(
    runtime: &runtime_integration::MlxRuntime,
    stage_label: &str,
    layer_index: usize,
    is_fail_closed: bool,
    prepared: Box<dyn PreparedLinearOutputGateTiles>,
) -> Result<Option<Box<dyn PendingAneOverlapOutput>>, TextExecutionError> {
    handle_ane_prefill_result(
        stage_label,
        layer_index,
        is_fail_closed,
        prepared.dispatch_after_gpu_enqueue(runtime),
    )
}

/// Maps a fallible ANE prefill result into `Ok(Some(value))` on success, or
/// propagates/logs via [`handle_ane_prefill_error`] and returns `Ok(None)` so
/// live serving falls back cleanly to GPU.
pub fn handle_ane_prefill_result<T>(
    stage_label: &str,
    layer_index: usize,
    is_fail_closed: bool,
    result: Result<T, String>,
) -> Result<Option<T>, TextExecutionError> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) => {
            handle_ane_prefill_error(stage_label, layer_index, is_fail_closed, &error)?;
            Ok(None)
        }
    }
}

impl Qwen3_5ModelBase {
    /// Expected `Attention-IN` output channels for `attention_weights`
    /// (`12,352` on GDN layers, `9,216` on Full-Attention layers).
    #[must_use]
    pub fn expected_attention_in_output_channels(
        &self,
        attention_weights: &Qwen3_5AttentionWeights,
    ) -> usize {
        match attention_weights {
            Qwen3_5AttentionWeights::Linear(linear) => {
                let (qkv, b, a, z) = self.linear_attention_projection_widths(linear);
                usize::try_from(qkv + b + a + z).unwrap_or(0)
            }
            Qwen3_5AttentionWeights::Full(full) => {
                if let Some(fused_qkv) = &full.fused_qkv_projection {
                    usize::try_from(
                        fused_qkv.query_width
                            + fused_qkv.output_gate_width
                            + fused_qkv.key_width
                            + fused_qkv.value_width,
                    )
                    .unwrap_or(0)
                } else {
                    let q_heads = self.config.query_head_count() as usize;
                    let kv_heads = self.config.key_value_head_count() as usize;
                    let head_dim = self.config.head_dimension() as usize;
                    q_heads * (head_dim * 2) + 2 * kv_heads * head_dim
                }
            }
        }
    }

    /// Launches Intra-Span Roofline Token-Split `Attention-IN` on a GDN layer:
    /// flushes `CB1` non-blocking, enqueues the trailing `[offloaded_tokens..T]`
    /// GPU QMM asynchronously, dispatches ANE tiles, and joins `[1, T, 12,352]`.
    pub(super) fn try_overlap_async_full_linear_attention_in(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        token_count: i32,
        decoder_layer_index: usize,
        pre_prepared_tiles: Option<&PrePreparedAneInputTiles>,
    ) -> Result<Option<ProjectedLinearAttentionInputs>, TextExecutionError> {
        let Some(engine) = self.optional_accelerators.attention_in_engine.as_deref() else {
            return Ok(None);
        };
        if !engine.handles_async_full_attention_in(decoder_layer_index, token_count) {
            return Ok(None);
        }
        let ane_tiles = engine.roofline_split_ane_tile_count(decoder_layer_index, token_count);
        if ane_tiles == 0 {
            return Ok(None);
        }
        let offloaded_tokens = ((ane_tiles * engine.tile_token_count()) as i32).min(token_count);
        let ane_input = slice_leading_tokens(&self.runtime, hidden_states, offloaded_tokens)?;
        let widths = self.linear_attention_projection_widths(linear_attention_weights);
        let expected_total = (widths.0 + widths.1 + widths.2 + widths.3) as usize;
        let is_fail_closed = engine.is_fail_closed();
        let Some(prepared) = handle_ane_prefill_result(
            "ANE async Attention-IN prepare (GDN)",
            decoder_layer_index,
            is_fail_closed,
            engine.prepare_async_full_attention_in(FullAttentionInOverlapRequest {
                runtime: &self.runtime,
                layer_index: decoder_layer_index,
                hidden_states: &ane_input,
                tile_count: ane_tiles,
                expected_output_channels: expected_total,
                pre_prepared_tiles,
                should_flush_cb1: true,
            }),
        )?
        else {
            return Ok(None);
        };
        let pre_enqueued_gpu_tail = self.enqueue_trailing_linear_attention_in_gpu(
            hidden_states,
            linear_attention_weights,
            offloaded_tokens,
            token_count,
        )?;
        let Some(pending) = dispatch_prepared_ane_overlap(
            &self.runtime,
            "ANE async Attention-IN dispatch (GDN)",
            decoder_layer_index,
            is_fail_closed,
            prepared,
        )?
        else {
            return Ok(None);
        };
        self.finish_in_flight_linear_attention_in_with_tail(
            InFlightAneOverlapJob {
                pending,
                offloaded_tokens,
                token_count,
                is_fail_closed,
            },
            pre_enqueued_gpu_tail,
            hidden_states,
            linear_attention_weights,
            decoder_layer_index,
        )
    }

    pub(super) fn finish_in_flight_linear_attention_in(
        &self,
        in_flight: InFlightAneOverlapJob,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        decoder_layer_index: usize,
    ) -> Result<Option<ProjectedLinearAttentionInputs>, TextExecutionError> {
        let gpu_tail = self.enqueue_trailing_linear_attention_in_gpu(
            hidden_states,
            linear_attention_weights,
            in_flight.offloaded_tokens,
            in_flight.token_count,
        )?;
        self.finish_in_flight_linear_attention_in_with_tail(
            in_flight,
            gpu_tail,
            hidden_states,
            linear_attention_weights,
            decoder_layer_index,
        )
    }

    fn enqueue_trailing_linear_attention_in_gpu(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        offloaded_tokens: i32,
        token_count: i32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if offloaded_tokens >= token_count {
            return Ok(None);
        }
        let tail_hidden =
            slice_trailing_tokens(&self.runtime, hidden_states, offloaded_tokens, token_count)?;
        let tail_combined = self.project_linear_attention_all_four_in_qkv_b_a_z_order(
            &tail_hidden,
            linear_attention_weights,
        )?;
        self.runtime.async_eval_arrays(&[&tail_combined])?;
        Ok(Some(tail_combined))
    }

    fn finish_in_flight_linear_attention_in_with_tail(
        &self,
        in_flight: InFlightAneOverlapJob,
        gpu_tail: Option<MlxArray>,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        decoder_layer_index: usize,
    ) -> Result<Option<ProjectedLinearAttentionInputs>, TextExecutionError> {
        let Some(ane_combined) = handle_ane_prefill_result(
            "ANE async Attention-IN join (GDN)",
            decoder_layer_index,
            in_flight.is_fail_closed,
            in_flight
                .pending
                .join_output(&self.runtime, hidden_states.dtype()),
        )?
        else {
            return Ok(None);
        };
        let combined = match gpu_tail {
            Some(tail_combined) => self
                .runtime
                .concatenate_axis(&[&ane_combined, &tail_combined], 1)?,
            None => ane_combined,
        };
        let widths = self.linear_attention_projection_widths(linear_attention_weights);
        Ok(Some(
            self.split_qkv_b_a_z_combined_tensor(combined, widths)?,
        ))
    }

    /// Offloads the full GDN `Attention-IN` (`[qkv; b; a; z]`) projection onto
    /// ANE in Thermal Offload Mode when active for `(decoder_layer_index, token_count)`.
    pub(in crate::qwen3_5_core::model) fn try_project_full_linear_attention_in_on_ane(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        token_count: i32,
        decoder_layer_index: usize,
    ) -> Result<Option<ProjectedLinearAttentionInputs>, TextExecutionError> {
        let Some(active) = active_attention_in_tiled_prefix(self, hidden_states, |engine| {
            engine.handles_full_attention_in(decoder_layer_index, token_count)
        })?
        else {
            return Ok(None);
        };
        let (qkv_width, update_width, decay_width, gate_width) =
            self.linear_attention_projection_widths(linear_attention_weights);
        let expected_total = (qkv_width + update_width + decay_width + gate_width) as usize;
        let Some(ane_combined) = handle_ane_prefill_result(
            "ANE Attention-IN (GDN)",
            decoder_layer_index,
            active.engine.is_fail_closed(),
            active
                .engine
                .project_full_attention_in(FullAttentionInRequest {
                    runtime: &self.runtime,
                    layer_index: decoder_layer_index,
                    hidden_states: &active.ane_input,
                    tile_count: active.tile_count,
                    expected_output_channels: expected_total,
                    result_dtype: hidden_states.dtype(),
                }),
        )?
        else {
            return Ok(None);
        };
        let combined = if active.offloaded_tokens == token_count {
            ane_combined
        } else {
            let tail_hidden = slice_trailing_tokens(
                &self.runtime,
                hidden_states,
                active.offloaded_tokens,
                token_count,
            )?;
            let tail_combined = self.project_linear_attention_all_four_in_qkv_b_a_z_order(
                &tail_hidden,
                linear_attention_weights,
            )?;
            self.runtime
                .concatenate_axis(&[&ane_combined, &tail_combined], 1)?
        };
        Ok(Some(self.split_qkv_b_a_z_combined_tensor(
            combined,
            (qkv_width, update_width, decay_width, gate_width),
        )?))
    }

    fn split_qkv_b_a_z_combined_tensor(
        &self,
        combined: MlxArray,
        (qkv_width, update_width, decay_width, gate_width): (i32, i32, i32, i32),
    ) -> Result<ProjectedLinearAttentionInputs, TextExecutionError> {
        let rt = &self.runtime;
        let update_end = qkv_width + update_width;
        let decay_end = update_end + decay_width;
        Ok(ProjectedLinearAttentionInputs {
            mixed_queries_keys_values: tensor_slicing::slice_last_dimension(
                rt, &combined, 0, qkv_width,
            )?,
            output_gate: tensor_slicing::slice_last_dimension(
                rt,
                &combined,
                decay_end,
                decay_end + gate_width,
            )?,
            update_logits: tensor_slicing::slice_last_dimension(
                rt, &combined, qkv_width, update_end,
            )?,
            decay_inputs: tensor_slicing::slice_last_dimension(
                rt, &combined, update_end, decay_end,
            )?,
            fused_combined_source: Some((combined, decay_end)),
        })
    }

    fn linear_attention_projection_widths(
        &self,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
    ) -> (i32, i32, i32, i32) {
        if let Some(fused) = &linear_attention_weights.fused_input_projections {
            return (
                fused.qkv_width,
                fused.update_rate_width,
                fused.decay_interval_width,
                fused.output_gate_width,
            );
        }
        let linear_key_dim =
            (self.config.linear_key_head_count() * self.config.linear_key_head_dimension()) as i32;
        let linear_value_dim = self.config.linear_value_dimension() as i32;
        let rate_width = self.config.linear_value_head_count() as i32;
        (
            2 * linear_key_dim + linear_value_dim,
            rate_width,
            rate_width,
            linear_value_dim,
        )
    }

    fn project_linear_attention_all_four_in_qkv_b_a_z_order(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(fused) = &linear_attention_weights.fused_input_projections
            && fused.is_all_four_combined()
        {
            return self.quantized_linear(hidden_states, &fused.combined);
        }
        let shared = self.shared_projection_source(hidden_states);
        let qkv = shared.project(&linear_attention_weights.input_queries_keys_values_projection)?;
        let rate_b = shared.project(&linear_attention_weights.update_rate_projection)?;
        let rate_a = shared.project(&linear_attention_weights.decay_interval_projection)?;
        let gate_z = shared.project(&linear_attention_weights.output_gate_projection)?;
        Ok(self
            .runtime
            .concatenate_axis(&[&qkv, &rate_b, &rate_a, &gate_z], 2)?)
    }
}
