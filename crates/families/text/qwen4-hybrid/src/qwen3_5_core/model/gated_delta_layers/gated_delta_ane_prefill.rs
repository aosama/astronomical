//! Apple Neural Engine `Attention-IN` Thermal Offload (`2,048 -> 12,352`) and
//! concurrent `in_proj_z` overlap (`2,048 -> 4,096`) helpers for Gated DeltaNet
//! linear-attention layers (issue #3662).

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model::attention::attention_in_engine::{
    AneOverlapTileRequest, FullAttentionInRequest, PreparedLinearOutputGateTiles,
};
use crate::qwen3_5_core::model::base::Qwen3_5ModelBase;
use crate::qwen3_5_core::model::gated_delta_layers::gated_delta::ProjectedLinearAttentionInputs;
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5LinearAttentionWeights;
use crate::qwen3_5_core::model_math::tensor_slicing;

/// Prepared `CB1` handle shared by concurrent ANE overlap paths (`Shared Expert`
/// and GDN `in_proj_z`, issue #3662).
pub struct PendingAneOverlapPlan {
    pub prepared: Box<dyn PreparedLinearOutputGateTiles>,
    pub offloaded_tokens: i32,
    pub token_count: i32,
    pub is_fail_closed: bool,
}

impl PendingAneOverlapPlan {
    /// Converts a `CB1` prepare result into an optional plan, returning an
    /// error when fail-closed or logging and falling back to GPU otherwise.
    pub fn from_prepare_result(
        stage_label: &str,
        layer_index: usize,
        offloaded_tokens: i32,
        token_count: i32,
        is_fail_closed: bool,
        prepare_result: Result<Box<dyn PreparedLinearOutputGateTiles>, String>,
    ) -> Result<Option<Self>, TextExecutionError> {
        match prepare_result {
            Ok(prepared) => Ok(Some(Self {
                prepared,
                offloaded_tokens,
                token_count,
                is_fail_closed,
            })),
            Err(error) => {
                handle_ane_prefill_error(stage_label, layer_index, is_fail_closed, &error)?;
                Ok(None)
            }
        }
    }
}

/// Enforces fail-closed error propagation for parity contracts while logging
/// and allowing clean GPU fallback during live serving.
pub fn handle_ane_prefill_error(
    stage_label: &str,
    layer_index: usize,
    is_fail_closed: bool,
    error: &str,
) -> Result<(), TextExecutionError> {
    if is_fail_closed {
        return Err(TextExecutionError::TextModelForward {
            description: format!(
                "fail-closed {stage_label} failed at layer {layer_index}: {error}"
            ),
        });
    }
    tracing::warn!(
        layer_index,
        stage = stage_label,
        error,
        "ANE prefill stage failed; falling back to GPU"
    );
    Ok(())
}

/// Shared input bundle for linear-attention projection helpers.
pub(in crate::qwen3_5_core::model) struct LinearAttentionProjectionInputs<'a> {
    pub(in crate::qwen3_5_core::model) hidden_states: &'a MlxArray,
    pub(in crate::qwen3_5_core::model) weights: &'a Qwen3_5LinearAttentionWeights,
    pub(in crate::qwen3_5_core::model) token_count: i32,
    pub(in crate::qwen3_5_core::model) decoder_layer_index: usize,
}

/// GPU-projected `[qkv; b; a]` outputs when `in_proj_z` is running on ANE.
pub(in crate::qwen3_5_core::model) struct LinearQkvAndRates {
    pub(in crate::qwen3_5_core::model) mixed_queries_keys_values: MlxArray,
    pub(in crate::qwen3_5_core::model) fused_qkv_backing: Option<MlxArray>,
    pub(in crate::qwen3_5_core::model) update_logits: MlxArray,
    pub(in crate::qwen3_5_core::model) decay_inputs: MlxArray,
}

/// Projected GDN inputs paired with an optional pending ANE `in_proj_z` plan
/// (when `output_gate` is being computed concurrently on the Neural Engine).
pub(in crate::qwen3_5_core::model) struct LinearAttentionFrontHalf {
    pub(in crate::qwen3_5_core::model) mixed_queries_keys_values: MlxArray,
    pub(in crate::qwen3_5_core::model) fused_combined_source: Option<(MlxArray, i32)>,
    pub(in crate::qwen3_5_core::model) precomputed_output_gate: Option<MlxArray>,
    pub(in crate::qwen3_5_core::model) async_output_gate: Option<PendingAneOverlapPlan>,
    pub(in crate::qwen3_5_core::model) update_logits: MlxArray,
    pub(in crate::qwen3_5_core::model) decay_inputs: MlxArray,
}

impl Qwen3_5ModelBase {
    /// Projects linear-attention inputs, launching concurrent ANE `in_proj_z`
    /// overlap when active or falling back to synchronous full-projection paths.
    pub(in crate::qwen3_5_core::model) fn prepare_linear_attention_front_half(
        &self,
        inputs: LinearAttentionProjectionInputs<'_>,
        performance_attribution: &mut crate::qwen3_5_core::performance_attribution::PerformanceAttribution,
    ) -> Result<LinearAttentionFrontHalf, TextExecutionError> {
        if let Some(async_gate) = self.try_prepare_async_output_gate(
            inputs.hidden_states,
            inputs.token_count,
            inputs.decoder_layer_index,
        )? {
            let gpu_inputs =
                self.project_linear_qkv_and_rates_only(inputs.hidden_states, inputs.weights)?;
            return Ok(LinearAttentionFrontHalf {
                mixed_queries_keys_values: gpu_inputs.mixed_queries_keys_values,
                fused_combined_source: gpu_inputs
                    .fused_qkv_backing
                    .map(|combined| (combined, 0_i32)),
                precomputed_output_gate: None,
                async_output_gate: Some(async_gate),
                update_logits: gpu_inputs.update_logits,
                decay_inputs: gpu_inputs.decay_inputs,
            });
        }
        let projected = self.project_linear_attention_inputs_with_fused_source(
            inputs.hidden_states,
            inputs.weights,
            inputs.token_count,
            inputs.decoder_layer_index,
            performance_attribution,
        )?;
        Ok(LinearAttentionFrontHalf {
            mixed_queries_keys_values: projected.mixed_queries_keys_values,
            fused_combined_source: projected.fused_combined_source,
            precomputed_output_gate: Some(projected.output_gate),
            async_output_gate: None,
            update_logits: projected.update_logits,
            decay_inputs: projected.decay_inputs,
        })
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
        let Some(engine) = self.optional_accelerators.attention_in_engine.as_deref() else {
            return Ok(None);
        };
        if !engine.handles_full_attention_in(decoder_layer_index, token_count) {
            return Ok(None);
        }
        let Some((tile_count, offloaded_tokens, ane_input)) =
            slice_ane_tiled_prefix(&self.runtime, hidden_states, engine.tile_token_count())?
        else {
            return Ok(None);
        };
        let (qkv_width, update_width, decay_width, gate_width) =
            self.linear_attention_projection_widths(linear_attention_weights);
        let expected_total = (qkv_width + update_width + decay_width + gate_width) as usize;
        let ane_combined = match engine.project_full_attention_in(FullAttentionInRequest {
            runtime: &self.runtime,
            layer_index: decoder_layer_index,
            hidden_states: &ane_input,
            tile_count,
            expected_output_channels: expected_total,
            result_dtype: hidden_states.dtype(),
        }) {
            Ok(projected) => projected,
            Err(error) => {
                handle_ane_prefill_error(
                    "ANE Attention-IN (GDN)",
                    decoder_layer_index,
                    engine.is_fail_closed(),
                    &error,
                )?;
                return Ok(None);
            }
        };
        let combined = if offloaded_tokens == token_count {
            ane_combined
        } else {
            let tail_hidden =
                slice_trailing_tokens(&self.runtime, hidden_states, offloaded_tokens, token_count)?;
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

    /// Prepares and flushes `CB1` for concurrent ANE output-gate overlap
    /// (`in_proj_z` on GDN layers, `q_gate` on full-attention layers) when
    /// active for `(decoder_layer_index, token_count)` (#3662, #3687).
    pub fn try_prepare_async_output_gate(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
        decoder_layer_index: usize,
    ) -> Result<Option<PendingAneOverlapPlan>, TextExecutionError> {
        let Some(engine) = self.optional_accelerators.attention_in_engine.as_deref() else {
            return Ok(None);
        };
        if !engine.handles_async_linear_output_gate(decoder_layer_index, token_count) {
            return Ok(None);
        }
        let Some((tile_count, offloaded_tokens, ane_input)) =
            slice_ane_tiled_prefix(&self.runtime, hidden_states, engine.tile_token_count())?
        else {
            return Ok(None);
        };
        PendingAneOverlapPlan::from_prepare_result(
            "ANE output-gate CB1 prepare",
            decoder_layer_index,
            offloaded_tokens,
            token_count,
            engine.is_fail_closed(),
            engine.prepare_linear_gate_cb1(AneOverlapTileRequest {
                runtime: &self.runtime,
                layer_index: decoder_layer_index,
                hidden_states: &ane_input,
                tile_count,
            }),
        )
    }

    /// Projects only `[qkv; b; a]` on the GPU (skipping `in_proj_z` while ANE
    /// computes it concurrently), using a zero-copy row slice of the fused
    /// `[qkv; b; a; z]` matrix whenever present.
    pub(in crate::qwen3_5_core::model) fn project_linear_qkv_and_rates_only(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
    ) -> Result<LinearQkvAndRates, TextExecutionError> {
        if let Some(fused) = &linear_attention_weights.fused_input_projections {
            if let Some(projected) =
                self.try_project_fused_all_four_qkv_and_rates(hidden_states, fused)?
            {
                return Ok(projected);
            }
            if let Some(projected) =
                self.try_project_split_fused_qkv_and_rates(hidden_states, fused)?
            {
                return Ok(projected);
            }
        }
        let shared_input = self.shared_projection_source(hidden_states);
        Ok(LinearQkvAndRates {
            mixed_queries_keys_values: shared_input
                .project(&linear_attention_weights.input_queries_keys_values_projection)?,
            fused_qkv_backing: None,
            update_logits: shared_input
                .project(&linear_attention_weights.update_rate_projection)?,
            decay_inputs: shared_input
                .project(&linear_attention_weights.decay_interval_projection)?,
        })
    }

    fn try_project_fused_all_four_qkv_and_rates(
        &self,
        hidden_states: &MlxArray,
        fused: &crate::qwen3_5_core::model_math::fused_projections::FusedLinearAttentionInputs,
    ) -> Result<Option<LinearQkvAndRates>, TextExecutionError> {
        if !fused.is_all_four_combined() {
            return Ok(None);
        }
        let Some(qkv_and_rates_proj) = fused.combined.slice_bound_output_rows(
            &self.runtime,
            0,
            fused.qkv_and_rates_width(),
        )?
        else {
            return Ok(None);
        };
        let combined = self.quantized_linear(hidden_states, &qkv_and_rates_proj)?;
        let qkv_end = fused.qkv_width;
        let update_end = qkv_end + fused.update_rate_width;
        let decay_end = update_end + fused.decay_interval_width;
        let mixed_queries_keys_values =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, 0, qkv_end)?;
        let update_logits =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, qkv_end, update_end)?;
        let decay_inputs =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, update_end, decay_end)?;
        Ok(Some(LinearQkvAndRates {
            mixed_queries_keys_values,
            fused_qkv_backing: Some(combined),
            update_logits,
            decay_inputs,
        }))
    }

    fn try_project_split_fused_qkv_and_rates(
        &self,
        hidden_states: &MlxArray,
        fused: &crate::qwen3_5_core::model_math::fused_projections::FusedLinearAttentionInputs,
    ) -> Result<Option<LinearQkvAndRates>, TextExecutionError> {
        let Some(combined_rates) = &fused.combined_rates else {
            return Ok(None);
        };
        let Some(qkv_proj) =
            fused
                .combined
                .slice_bound_output_rows(&self.runtime, 0, fused.qkv_width)?
        else {
            return Ok(None);
        };
        let mixed_queries_keys_values = self.quantized_linear(hidden_states, &qkv_proj)?;
        let rates = self.quantized_linear(hidden_states, combined_rates)?;
        let update_end = fused.update_rate_width;
        let decay_end = update_end + fused.decay_interval_width;
        let rt = &self.runtime;
        Ok(Some(LinearQkvAndRates {
            mixed_queries_keys_values,
            fused_qkv_backing: None,
            update_logits: tensor_slicing::slice_last_dimension(rt, &rates, 0, update_end)?,
            decay_inputs: tensor_slicing::slice_last_dimension(rt, &rates, update_end, decay_end)?,
        }))
    }

    /// Flushes `CB2` (`recurrent_output`, `next_recurrent_state`), dispatches
    /// ANE `in_proj_z` as soon as `CB1` finishes, joins the output, appends any
    /// remainder tail on GPU, and reshapes to `[1, T, H_V, D]`.
    pub(in crate::qwen3_5_core::model) fn finish_async_linear_output_gate(
        &self,
        plan: PendingAneOverlapPlan,
        decoder_layer_index: usize,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        cb2_roots: &[&MlxArray],
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = plan.token_count;
        let flat_gate = join_async_ane_output_gate_flat(
            &self.runtime,
            plan,
            decoder_layer_index,
            "ANE in_proj_z overlap",
            hidden_states,
            cb2_roots,
            |hidden| self.project_linear_output_gate_gpu_fallback(hidden, linear_attention_weights),
        )?;
        let linear_value_head_count = self.config.linear_value_head_count() as i32;
        let linear_head_dimension = self.config.linear_key_head_dimension() as i32;
        Ok(self.runtime.reshape(
            &flat_gate,
            &[
                -1,
                token_count,
                linear_value_head_count,
                linear_head_dimension,
            ],
        )?)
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

    fn project_linear_output_gate_gpu_fallback(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(fused) = &linear_attention_weights.fused_input_projections
            && let Some(gate_proj) = fused.combined.slice_bound_output_rows(
                &self.runtime,
                fused.output_gate_row_offset(),
                fused.output_gate_width,
            )?
        {
            return self.quantized_linear(hidden_states, &gate_proj);
        }
        self.quantized_linear(
            hidden_states,
            &linear_attention_weights.output_gate_projection,
        )
    }

    pub(super) fn project_fused_linear_attention_inputs(
        &self,
        hidden_states: &MlxArray,
        fused: &crate::qwen3_5_core::model_math::fused_projections::FusedLinearAttentionInputs,
    ) -> Result<super::gated_delta::ProjectedLinearAttentionInputs, TextExecutionError> {
        let combined = self.quantized_linear(hidden_states, &fused.combined)?;
        let qkv_end = fused.qkv_width;
        let gate_start = fused.output_gate_row_offset();
        let gate_end = gate_start + fused.output_gate_width;
        let mixed_queries_keys_values =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, 0, qkv_end)?;
        let output_gate =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, gate_start, gate_end)?;
        let (update_logits, decay_inputs) = if let Some(combined_rates) = &fused.combined_rates {
            let rates = self.quantized_linear(hidden_states, combined_rates)?;
            let update_end = fused.update_rate_width;
            let decay_end = update_end + fused.decay_interval_width;
            (
                tensor_slicing::slice_last_dimension(&self.runtime, &rates, 0, update_end)?,
                tensor_slicing::slice_last_dimension(&self.runtime, &rates, update_end, decay_end)?,
            )
        } else {
            let update_start = fused.update_rate_row_offset();
            let update_end = update_start + fused.update_rate_width;
            let decay_start = fused.decay_interval_row_offset();
            let decay_end = decay_start + fused.decay_interval_width;
            (
                tensor_slicing::slice_last_dimension(
                    &self.runtime,
                    &combined,
                    update_start,
                    update_end,
                )?,
                tensor_slicing::slice_last_dimension(
                    &self.runtime,
                    &combined,
                    decay_start,
                    decay_end,
                )?,
            )
        };
        Ok(super::gated_delta::ProjectedLinearAttentionInputs {
            mixed_queries_keys_values,
            fused_combined_source: Some((combined, gate_start)),
            output_gate,
            update_logits,
            decay_inputs,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_linear_attention_epilogue(
        &self,
        recurrent_output: &MlxArray,
        next_recurrent_state: MlxArray,
        boundary_convolution_states: Vec<MlxArray>,
        boundary_recurrent_states: Vec<MlxArray>,
        resolved_gate: super::gated_delta::ResolvedLinearOutputGate<'_>,
        token_count: i32,
        decoder_layer_index: usize,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        recurrent_state: &mut crate::qwen3_5_core::astro_decoder_state_cache::GatedDeltaRecurrentState,
        boundary_checkpoint_collector: Option<
            &mut text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector,
        >,
        performance_attribution: &mut crate::qwen3_5_core::performance_attribution::PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        crate::qwen3_5_core::model_math::gated_delta_step::evaluate_linear_attention_section(
            &self.runtime,
            performance_attribution,
            crate::qwen3_5_core::performance_attribution::PerformanceOperation::PrefillLinearAttentionRecurrenceGraphicsProcessorCompletionWait,
            &[recurrent_output, &next_recurrent_state],
            token_count,
        )?;
        if let Some(boundary_checkpoint_collector) = boundary_checkpoint_collector {
            boundary_checkpoint_collector.record_linear_attention_layer(
                decoder_layer_index,
                boundary_convolution_states,
                boundary_recurrent_states,
            )?;
        }
        recurrent_state.set_next(next_recurrent_state);
        let projected_output = self.gated_linear_attention_output_with_fused_source(
            recurrent_output,
            &resolved_gate.output_gate,
            resolved_gate.fused_gate_source,
            resolved_gate.is_contiguous_output_gate,
            token_count,
            Some(decoder_layer_index),
            linear_attention_weights,
        )?;
        crate::qwen3_5_core::model_math::gated_delta_step::evaluate_linear_attention_section(
            &self.runtime,
            performance_attribution,
            crate::qwen3_5_core::performance_attribution::PerformanceOperation::PrefillLinearAttentionEpilogueGraphicsProcessorCompletionWait,
            &[&projected_output],
            token_count,
        )?;
        Ok(projected_output)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_linear_attention_output_gate<'a>(
        &self,
        async_output_gate: Option<PendingAneOverlapPlan>,
        precomputed_output_gate: Option<MlxArray>,
        fused_combined_source: Option<&'a (MlxArray, i32)>,
        decoder_layer_index: usize,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        gpu_recurrence_outputs: &[&MlxArray],
    ) -> Result<super::gated_delta::ResolvedLinearOutputGate<'a>, TextExecutionError> {
        match async_output_gate {
            Some(gate_plan) => Ok(super::gated_delta::ResolvedLinearOutputGate {
                output_gate: self.finish_async_linear_output_gate(
                    gate_plan,
                    decoder_layer_index,
                    hidden_states,
                    linear_attention_weights,
                    gpu_recurrence_outputs,
                )?,
                fused_gate_source: None,
                is_contiguous_output_gate: true,
            }),
            None => Ok(super::gated_delta::ResolvedLinearOutputGate {
                output_gate: precomputed_output_gate
                    .expect("synchronous output_gate computed above"),
                fused_gate_source: fused_combined_source
                    .map(|(combined, offset)| (combined, *offset)),
                is_contiguous_output_gate: false,
            }),
        }
    }
}

/// Computes `(tile_count, offloaded_tokens, leading_prefix_tensor)` for one
/// `[1, tokens, channels]` activation given an ANE `tile_token_count`.
pub fn slice_ane_tiled_prefix(
    runtime: &runtime_integration::MlxRuntime,
    hidden_states: &MlxArray,
    tile_token_count: usize,
) -> Result<Option<(usize, i32, MlxArray)>, TextExecutionError> {
    let shape = hidden_states.shape();
    let tile_width = i32::try_from(tile_token_count).unwrap_or(0);
    if shape.len() != 3 || shape[0] != 1 || tile_width <= 0 || shape[1] < tile_width {
        return Ok(None);
    }
    let tile_count = (shape[1] / tile_width) as usize;
    let offloaded_tokens = (tile_count as i32) * tile_width;
    let ane_input = slice_leading_tokens(runtime, hidden_states, offloaded_tokens)?;
    Ok(Some((tile_count, offloaded_tokens, ane_input)))
}

pub(crate) fn slice_leading_tokens(
    runtime: &runtime_integration::MlxRuntime,
    hidden_states: &MlxArray,
    leading_tokens: i32,
) -> Result<MlxArray, TextExecutionError> {
    let shape = hidden_states.shape();
    if leading_tokens == shape[1] {
        return Ok(hidden_states.retain()?);
    }
    Ok(runtime.slice(
        hidden_states,
        &[0, 0, 0],
        &[shape[0], leading_tokens, shape[2]],
        &[1, 1, 1],
    )?)
}

pub fn slice_trailing_tokens(
    runtime: &runtime_integration::MlxRuntime,
    hidden_states: &MlxArray,
    start_token: i32,
    total_tokens: i32,
) -> Result<MlxArray, TextExecutionError> {
    let shape = hidden_states.shape();
    Ok(runtime.slice(
        hidden_states,
        &[0, start_token, 0],
        &[shape[0], total_tokens, shape[2]],
        &[1, 1, 1],
    )?)
}

/// Shared `CB2` flush + ANE output-gate dispatch/join + trailing-token GPU
/// fallback used by both GDN `in_proj_z` (#3662) and full-attention `q_gate`
/// (#3687) concurrent overlap paths.
pub(in crate::qwen3_5_core::model) fn join_async_ane_output_gate_flat<GpuFallbackFn>(
    runtime: &runtime_integration::MlxRuntime,
    plan: PendingAneOverlapPlan,
    decoder_layer_index: usize,
    stage_label: &str,
    hidden_states: &MlxArray,
    cb2_roots: &[&MlxArray],
    gpu_fallback: GpuFallbackFn,
) -> Result<MlxArray, TextExecutionError>
where
    GpuFallbackFn: FnOnce(&MlxArray) -> Result<MlxArray, TextExecutionError>,
{
    runtime.async_eval_arrays(cb2_roots)?;
    let ane_gate = match plan
        .prepared
        .dispatch_after_gpu_enqueue(runtime)
        .and_then(|pending| pending.join_output(runtime, hidden_states.dtype()))
    {
        Ok(output_gate) => Some(output_gate),
        Err(error) => {
            handle_ane_prefill_error(
                stage_label,
                decoder_layer_index,
                plan.is_fail_closed,
                &error,
            )?;
            None
        }
    };
    match ane_gate {
        Some(ane_gate) if plan.offloaded_tokens == plan.token_count => Ok(ane_gate),
        Some(ane_gate) => {
            let tail_hidden = slice_trailing_tokens(
                runtime,
                hidden_states,
                plan.offloaded_tokens,
                plan.token_count,
            )?;
            let tail_gate = gpu_fallback(&tail_hidden)?;
            Ok(runtime.concatenate_axis(&[&ane_gate, &tail_gate], 1)?)
        }
        None => gpu_fallback(hidden_states),
    }
}
