use mlx_bridge::MlxArray;

use super::base::Qwen3_5ModelBase;
use crate::astro_decoder_state_cache::{ConvolutionState, GatedDeltaRecurrentState};
use crate::performance_attribution::{PerformanceAttribution, PerformanceOperation};
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5LinearAttentionWeights;
use crate::qwen3_5_core::model_math::gated_delta_boundary_checkpoints;
use crate::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::qwen3_5_core::model_math::gated_delta_sequence;
pub(super) use crate::qwen3_5_core::model_math::gated_delta_step::normalize_linear_attention_convolution_weight;
use crate::qwen3_5_core::model_math::gated_delta_step::{
    evaluate_linear_attention_section, gated_delta_error,
};
use crate::qwen3_5_core::model_math::gdn_decode_prework_kernel::{
    is_gdn_decode_prework_eligible, qwen3_5_gdn_decode_prework,
};
use crate::qwen3_5_core::model_math::tensor_slicing;
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;
use text_generation::execution_error::TextExecutionError;

#[cfg(test)]
mod tests;

/// Projected linear-attention inputs plus an optional contiguous fused
/// `[qkv; z; b; a]` backing tensor and gate column offset so downstream Metal
/// kernels read without materializing strided slice copies.
pub(super) struct ProjectedLinearAttentionInputs {
    pub(super) mixed_queries_keys_values: MlxArray,
    pub(super) fused_combined_source: Option<(MlxArray, i32)>,
    pub(super) output_gate: MlxArray,
    pub(super) update_logits: MlxArray,
    pub(super) decay_inputs: MlxArray,
}

impl ProjectedLinearAttentionInputs {
    pub(super) fn fused_combined_array(&self) -> Option<&MlxArray> {
        self.fused_combined_source
            .as_ref()
            .map(|(combined, _)| combined)
    }

    pub(super) fn fused_gate_source(&self) -> Option<(&MlxArray, i32)> {
        self.fused_combined_source
            .as_ref()
            .map(|(combined, gate_column_offset)| (combined, *gate_column_offset))
    }
}

impl Qwen3_5ModelBase {
    #[allow(clippy::too_many_arguments)]
    pub fn forward_linear_attention(
        &self,
        hidden_states: &MlxArray,
        token_count: i32,
        decoder_layer_index: usize,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        convolution_state: &mut ConvolutionState,
        recurrent_state: &mut GatedDeltaRecurrentState,
        boundary_checkpoint_collector: Option<&mut AstroSsdPromptCacheBoundaryCheckpointCollector>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let projected = self.project_linear_attention_inputs_with_fused_source(
            hidden_states,
            linear_attention_weights,
            token_count,
            decoder_layer_index,
            performance_attribution,
        )?;
        let completed_prefill_chunk_tokens = boundary_checkpoint_collector
            .as_ref()
            .map(|collector| collector.completed_prefill_chunk_tokens().to_vec());
        let (queries, keys, values, boundary_convolution_states) = self.run_convolution_phase(
            convolution_state,
            &projected.mixed_queries_keys_values,
            projected.fused_combined_array(),
            token_count,
            linear_attention_weights,
            completed_prefill_chunk_tokens.as_deref(),
            performance_attribution,
        )?;
        let (update_rates, decays) = self.compute_linear_attention_rates_and_decays(
            &projected.update_logits,
            &projected.decay_inputs,
            linear_attention_weights,
        )?;
        evaluate_linear_attention_section(
            &self.runtime,
            performance_attribution,
            PerformanceOperation::PrefillLinearAttentionNormalizationGraphicsProcessorCompletionWait,
            &[&queries, &keys, &values, &decays, &update_rates],
            token_count,
        )?;
        let current_recurrent_state = recurrent_state.current_or_zero(&self.runtime)?;
        // Each dispatch entry owns its capability routing: a retained kernel
        // takes the fused Metal route; a demoted kernel falls back to the
        // ops-based public MLX route inside the dispatch, and the checkpoint
        // fallback preserves the `astro_ssd_prompt_cache` boundary snapshot positions.
        let (recurrent_output, next_recurrent_state, boundary_recurrent_states) = self
            .run_recurrence_phase(
                boundary_checkpoint_collector.as_deref(),
                &GatedDeltaInputs {
                    queries: &queries,
                    keys: &keys,
                    values: &values,
                    decays: &decays,
                    update_rates: &update_rates,
                    recurrent_state: &current_recurrent_state,
                },
                completed_prefill_chunk_tokens.as_deref(),
            )?;
        evaluate_linear_attention_section(
            &self.runtime,
            performance_attribution,
            PerformanceOperation::PrefillLinearAttentionRecurrenceGraphicsProcessorCompletionWait,
            &[&recurrent_output, &next_recurrent_state],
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
            &recurrent_output,
            &projected.output_gate,
            projected.fused_gate_source(),
            token_count,
            linear_attention_weights,
        )?;
        evaluate_linear_attention_section(
            &self.runtime,
            performance_attribution,
            PerformanceOperation::PrefillLinearAttentionEpilogueGraphicsProcessorCompletionWait,
            &[&projected_output],
            token_count,
        )?;
        Ok(projected_output)
    }

    /// The layer's epilogue: the per-head norm, the output gate, and the
    /// output projection. Serving, the draft tree and a training's
    /// empty-state forward all end the layer here.
    pub(super) fn gated_linear_attention_output(
        &self,
        recurrent_output: &MlxArray,
        output_gate: &MlxArray,
        token_count: i32,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        self.gated_linear_attention_output_with_fused_source(
            recurrent_output,
            output_gate,
            None,
            token_count,
            linear_attention_weights,
        )
    }

    pub(super) fn gated_linear_attention_output_with_fused_source(
        &self,
        recurrent_output: &MlxArray,
        output_gate: &MlxArray,
        fused_gate_source: Option<(&MlxArray, i32)>,
        token_count: i32,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
    ) -> Result<MlxArray, TextExecutionError> {
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        let gates_with_sigmoid = self.uses_sigmoid_linear_attention_output_gate();
        if self.attention_kernel() == super::differentiable_attention::Qwen3_5AttentionKernel::Fused
            && let Some(kernels) = self.fused_norm_rope_and_gate_kernels.as_ref()
        {
            let fused_gated = match fused_gate_source {
                Some((combined, gate_column_offset)) => kernels
                    .try_rms_norm_gated_output_from_fused(
                        &self.runtime,
                        recurrent_output,
                        combined,
                        gate_column_offset,
                        &linear_attention_weights.normalization_weight,
                        gates_with_sigmoid,
                    )?,
                None => kernels.try_rms_norm_gated_output(
                    &self.runtime,
                    recurrent_output,
                    output_gate,
                    &linear_attention_weights.normalization_weight,
                    gates_with_sigmoid,
                )?,
            };
            if let Some(fused_gated) = fused_gated {
                return self
                    .quantized_linear(&fused_gated, &linear_attention_weights.output_projection);
            }
        }
        let linear_value_dimension = self.config.linear_value_dimension() as i32;
        let normalized_output = self.runtime.rms_norm(
            recurrent_output,
            &linear_attention_weights.normalization_weight,
            rms_norm_epsilon,
        )?;
        let gated_output = self.gate_linear_attention_output(&normalized_output, output_gate)?;
        let gated_output = self
            .runtime
            .reshape(&gated_output, &[-1, token_count, linear_value_dimension])?;
        self.quantized_linear(&gated_output, &linear_attention_weights.output_projection)
    }

    fn uses_sigmoid_linear_attention_output_gate(&self) -> bool {
        self.config
            .qwen4_exp_architecture()
            .is_some_and(|architecture| {
                architecture.linear_attention_output_gate
                    == crate::qwen3_5_core::configuration::LinearAttentionOutputGate::Sigmoid
            })
    }

    /// `normalized * activation(gate)` in float32, cast back: SiLU for Qwen
    /// 3.5, sigmoid where Flash-Next's configuration names it.
    fn gate_linear_attention_output(
        &self,
        normalized_output: &MlxArray,
        output_gate: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        if !self.uses_sigmoid_linear_attention_output_gate() {
            return Ok(self.runtime.apply_compiled_precise_swiglu(
                &self.compiled_elementwise_graphs,
                normalized_output,
                output_gate,
            )?);
        }
        self.precise_sigmoid_gate_or_composed(normalized_output, output_gate)
    }

    /// Runs the four input projections under one evaluation section and
    /// reshapes the output gate to per-head layout.
    pub(super) fn project_linear_attention_inputs(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        token_count: i32,
        decoder_layer_index: usize,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let projected = self.project_linear_attention_inputs_with_fused_source(
            hidden_states,
            linear_attention_weights,
            token_count,
            decoder_layer_index,
            performance_attribution,
        )?;
        Ok((
            projected.mixed_queries_keys_values,
            projected.output_gate,
            projected.update_logits,
            projected.decay_inputs,
        ))
    }

    /// Computes DeltaNet update rates and compiled per-step decay factors for
    /// any token count (prefill, decode, or draft-tree verification).
    pub(super) fn compute_linear_attention_rates_and_decays(
        &self,
        update_logits: &MlxArray,
        decay_inputs: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let update_rates = self.runtime.sigmoid(update_logits)?;
        // The compiled decay graph is shapeless and serves every token count:
        // the historical one-token hand-composed branch paid seven kernel
        // launches per layer per decode step for the same formula.
        let decays = self.runtime.apply_compiled_gated_delta_decay(
            &self.compiled_elementwise_graphs,
            &linear_attention_weights.decay_rate_logarithm,
            decay_inputs,
            &linear_attention_weights.decay_interval_bias,
        )?;
        Ok((update_rates, decays))
    }

    pub(super) fn project_linear_attention_inputs_with_fused_source(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        token_count: i32,
        decoder_layer_index: usize,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<ProjectedLinearAttentionInputs, TextExecutionError> {
        let linear_value_head_count = self.config.linear_value_head_count() as i32;
        let linear_head_dimension = self.config.linear_key_head_dimension() as i32;
        let mut projected = if let Some(fused) = &linear_attention_weights.fused_input_projections {
            self.project_fused_linear_attention_inputs(hidden_states, fused)?
        } else {
            let (mixed_queries_keys_values, output_gate, update_logits, decay_inputs) = self
                .project_separate_linear_attention_inputs(
                    hidden_states,
                    linear_attention_weights,
                    token_count,
                    decoder_layer_index,
                )?;
            ProjectedLinearAttentionInputs {
                mixed_queries_keys_values,
                fused_combined_source: None,
                output_gate,
                update_logits,
                decay_inputs,
            }
        };
        projected.output_gate = self.runtime.reshape(
            &projected.output_gate,
            &[
                -1,
                token_count,
                linear_value_head_count,
                linear_head_dimension,
            ],
        )?;
        evaluate_linear_attention_section(
            &self.runtime,
            performance_attribution,
            PerformanceOperation::PrefillLinearAttentionProjectionsGraphicsProcessorCompletionWait,
            &[
                &projected.mixed_queries_keys_values,
                &projected.output_gate,
                &projected.update_logits,
                &projected.decay_inputs,
            ],
            token_count,
        )?;
        Ok(projected)
    }

    fn project_fused_linear_attention_inputs(
        &self,
        hidden_states: &MlxArray,
        fused: &crate::qwen3_5_core::model_math::fused_projections::FusedLinearAttentionInputs,
    ) -> Result<ProjectedLinearAttentionInputs, TextExecutionError> {
        let combined = self.quantized_linear(hidden_states, &fused.combined)?;
        let qkv_end = fused.qkv_width;
        let gate_end = qkv_end + fused.output_gate_width;
        let update_end = gate_end + fused.update_rate_width;
        let decay_end = update_end + fused.decay_interval_width;
        let mixed_queries_keys_values =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, 0, qkv_end)?;
        let output_gate =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, qkv_end, gate_end)?;
        let update_logits =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, gate_end, update_end)?;
        let decay_inputs =
            tensor_slicing::slice_last_dimension(&self.runtime, &combined, update_end, decay_end)?;
        Ok(ProjectedLinearAttentionInputs {
            mixed_queries_keys_values,
            fused_combined_source: Some((combined, qkv_end)),
            output_gate,
            update_logits,
            decay_inputs,
        })
    }

    fn project_separate_linear_attention_inputs(
        &self,
        hidden_states: &MlxArray,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        token_count: i32,
        decoder_layer_index: usize,
    ) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let shared_input = self.shared_projection_source(hidden_states);
        let mixed_queries_keys_values =
            shared_input.project(&linear_attention_weights.input_queries_keys_values_projection)?;
        let update_logits =
            shared_input.project(&linear_attention_weights.update_rate_projection)?;
        let decay_inputs =
            shared_input.project(&linear_attention_weights.decay_interval_projection)?;
        let output_gate = self.project_output_gate(
            &shared_input,
            linear_attention_weights,
            token_count,
            decoder_layer_index,
            &[&mixed_queries_keys_values, &update_logits, &decay_inputs],
        )?;
        Ok((
            mixed_queries_keys_values,
            output_gate,
            update_logits,
            decay_inputs,
        ))
    }

    /// The output gate on another engine when one takes this chunk. A failure there
    /// costs speed, never the request, so it falls back to the GPU.
    fn project_output_gate(
        &self,
        shared_input: &super::register_ordered_projections::SharedProjectionSource<'_>,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        token_count: i32,
        decoder_layer_index: usize,
        gpu_work: &[&MlxArray],
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(output_gate_engine) = self.optional_accelerators.output_gate_engine.as_ref()
            && output_gate_engine.handles(token_count)
        {
            match output_gate_engine.project_beside_gpu_work(
                &self.runtime,
                shared_input.activations(),
                decoder_layer_index,
                gpu_work,
            ) {
                Ok(output_gate) => return Ok(output_gate),
                Err(engine_error) => tracing::warn!(
                    decoder_layer_index,
                    error = engine_error.as_str(),
                    "the output gate engine failed; remaining prefill stays on the GPU"
                ),
            }
        }
        shared_input.project(&linear_attention_weights.output_gate_projection)
    }

    /// Runs the convolution phase: the checkpoint path updates the rolling
    /// buffer with boundary snapshots; launch-bound decode steps take the
    /// fused prework kernel; everything else takes the composed fallback
    /// that must stay bit-identical to the fused kernel.
    #[allow(clippy::too_many_arguments)]
    fn run_convolution_phase(
        &self,
        convolution_state: &mut ConvolutionState,
        mixed_queries_keys_values: &MlxArray,
        fused_combined_qkv_source: Option<&MlxArray>,
        token_count: i32,
        linear_attention_weights: &Qwen3_5LinearAttentionWeights,
        completed_prefill_chunk_tokens: Option<&[i32]>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
        let linear_key_head_count = self.config.linear_key_head_count() as i32;
        let linear_value_head_count = self.config.linear_value_head_count() as i32;
        let linear_head_dimension = self.config.linear_key_head_dimension() as i32;
        let convolution_kernel_dimension =
            i32::try_from(self.config.linear_convolution_kernel_dimension()).map_err(|_| {
                TextExecutionError::InvalidInput {
                    description: "linear convolution kernel width exceeds the MLX shape range",
                }
            })?;
        let convolution_weight = normalize_linear_attention_convolution_weight(
            &self.runtime,
            &linear_attention_weights.convolution_weight,
            mixed_queries_keys_values.shape()[2],
            convolution_kernel_dimension,
        )?;
        // Only pass the contiguous fused `[qkv; z; b; a]` tensor directly when
        // its trailing stride satisfies the kernel's 4-channel vector alignment
        // (unquantized odd-head models may not pad trailing columns to 4).
        let prework_qkv_source =
            crate::qwen3_5_core::model_math::gdn_decode_prework_kernel::select_prework_qkv_source(
                mixed_queries_keys_values,
                fused_combined_qkv_source,
            );
        let prework_kernel = (convolution_kernel_dimension
            == crate::qwen3_5_core::model_math::gdn_decode_prework_kernel::KEPT_STATE_ROW_COUNT
                + 1)
        .then_some(self.gdn_decode_prework_kernel.as_ref())
        .flatten();
        match completed_prefill_chunk_tokens {
            Some(completed_prefill_chunk_tokens) => self.run_checkpointed_convolution_phase(
                prework_kernel,
                convolution_state,
                mixed_queries_keys_values,
                prework_qkv_source,
                token_count,
                &convolution_weight,
                completed_prefill_chunk_tokens,
                linear_key_head_count,
                linear_value_head_count,
                linear_head_dimension,
                performance_attribution,
            ),
            None => self.run_uncheckpointed_convolution_phase(
                prework_kernel,
                convolution_state,
                mixed_queries_keys_values,
                prework_qkv_source,
                token_count,
                &convolution_weight,
                linear_key_head_count,
                linear_value_head_count,
                linear_head_dimension,
                performance_attribution,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_checkpointed_convolution_phase(
        &self,
        prework_kernel: Option<&mlx_bridge::MlxMetalKernel>,
        convolution_state: &mut ConvolutionState,
        mixed_queries_keys_values: &MlxArray,
        prework_qkv_source: &MlxArray,
        token_count: i32,
        convolution_weight: &MlxArray,
        completed_prefill_chunk_tokens: &[i32],
        linear_key_head_count: i32,
        linear_value_head_count: i32,
        linear_head_dimension: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
        let prework_convolution_state = if is_gdn_decode_prework_eligible(
            prework_kernel,
            token_count,
            mixed_queries_keys_values.dtype(),
            linear_head_dimension,
        ) {
            Some(
                convolution_state
                    .current_or_zero(&self.runtime, mixed_queries_keys_values.dtype())?,
            )
        } else {
            None
        };
        let checkpoint_update = convolution_state.update_with_boundary_checkpoints(
            &self.runtime,
            mixed_queries_keys_values,
            token_count,
            completed_prefill_chunk_tokens,
        )?;
        let (queries, keys, values) =
            if let Some(convolution_state_array) = prework_convolution_state {
                self.apply_fused_prework_convolution(
                    convolution_state,
                    prework_qkv_source,
                    &convolution_state_array,
                    convolution_weight,
                    linear_key_head_count,
                    linear_value_head_count,
                    linear_head_dimension,
                )?
            } else {
                self.convolution_to_normalized_heads(
                    &checkpoint_update.convolution_input,
                    token_count,
                    convolution_weight,
                    performance_attribution,
                )?
            };
        Ok((
            queries,
            keys,
            values,
            checkpoint_update.boundary_convolution_states,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_uncheckpointed_convolution_phase(
        &self,
        prework_kernel: Option<&mlx_bridge::MlxMetalKernel>,
        convolution_state: &mut ConvolutionState,
        mixed_queries_keys_values: &MlxArray,
        prework_qkv_source: &MlxArray,
        token_count: i32,
        convolution_weight: &MlxArray,
        linear_key_head_count: i32,
        linear_value_head_count: i32,
        linear_head_dimension: i32,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
        let (queries, keys, values) = if is_gdn_decode_prework_eligible(
            prework_kernel,
            token_count,
            mixed_queries_keys_values.dtype(),
            linear_head_dimension,
        ) {
            let convolution_state_array = convolution_state
                .current_or_zero(&self.runtime, mixed_queries_keys_values.dtype())?;
            self.apply_fused_prework_convolution(
                convolution_state,
                prework_qkv_source,
                &convolution_state_array,
                convolution_weight,
                linear_key_head_count,
                linear_value_head_count,
                linear_head_dimension,
            )?
        } else {
            let convolution_input =
                convolution_state.update(&self.runtime, mixed_queries_keys_values, token_count)?;
            self.convolution_to_normalized_heads(
                &convolution_input,
                token_count,
                convolution_weight,
                performance_attribution,
            )?
        };
        Ok((queries, keys, values, Vec::new()))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_fused_prework_convolution(
        &self,
        convolution_state: &mut ConvolutionState,
        mixed_queries_keys_values: &MlxArray,
        convolution_state_array: &MlxArray,
        convolution_weight: &MlxArray,
        linear_key_head_count: i32,
        linear_value_head_count: i32,
        linear_head_dimension: i32,
    ) -> Result<(MlxArray, MlxArray, MlxArray), TextExecutionError> {
        let fused = qwen3_5_gdn_decode_prework(
            &self.runtime,
            self.gdn_decode_prework_kernel
                .as_ref()
                .expect("prework eligibility just proved the kernel is retained"),
            linear_key_head_count,
            linear_value_head_count,
            linear_head_dimension,
            mixed_queries_keys_values,
            convolution_state_array,
            convolution_weight,
            &self.inverse_linear_head_dimension_scale,
            &self.inverse_square_root_linear_head_dimension_scale,
        )?;
        convolution_state.replace_state(fused.next_convolution_state)?;
        Ok((fused.queries, fused.keys, fused.values))
    }

    /// Runs the gated-delta recurrence: the checkpoint path snapshots
    /// recurrent states at their intervals; the plain path runs the
    /// sequence with capability-routed kernels.
    fn run_recurrence_phase(
        &self,
        boundary_checkpoint_collector: Option<&AstroSsdPromptCacheBoundaryCheckpointCollector>,
        inputs: &GatedDeltaInputs<'_>,
        completed_prefill_chunk_tokens: Option<&[i32]>,
    ) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
        match completed_prefill_chunk_tokens {
            Some(completed_prefill_chunk_tokens) => {
                let checkpoint_interval_token_count = boundary_checkpoint_collector
                    .map(|collector| collector.checkpoint_interval_token_count())
                    .ok_or_else(|| {
                        gated_delta_error("gated-delta checkpoint collector disappeared")
                    })?;
                let checkpoint_result = gated_delta_boundary_checkpoints::qwen3_5_gated_delta_sequence_with_boundary_checkpoints(
                    &self.runtime,
                    self.gated_delta_checkpoint_kernel.as_ref(),
                    inputs,
                    completed_prefill_chunk_tokens,
                    checkpoint_interval_token_count,
                )?;
                Ok((
                    checkpoint_result.sequence_outputs,
                    checkpoint_result.next_recurrent_state,
                    checkpoint_result.recurrent_boundary_states,
                ))
            }
            None => self.run_uncheckpointed_recurrence(inputs),
        }
    }

    fn run_uncheckpointed_recurrence(
        &self,
        inputs: &GatedDeltaInputs<'_>,
    ) -> Result<(MlxArray, MlxArray, Vec<MlxArray>), TextExecutionError> {
        let chunkwise_result = match self
            .optional_accelerators
            .gated_delta_chunkwise_nax_kernels
            .as_ref()
        {
            Some(chunkwise_kernels) => chunkwise_kernels.run_if_supported(
                &self.runtime,
                self.gated_delta_kernel.as_ref(),
                inputs,
            )?,
            None => None,
        };
        let (recurrent_output, next_recurrent_state) = match chunkwise_result {
            Some(output_pair) => output_pair,
            None => gated_delta_sequence::qwen3_5_gated_delta_sequence(
                &self.runtime,
                self.gated_delta_kernel.as_ref(),
                inputs,
            )?,
        };
        Ok((recurrent_output, next_recurrent_state, Vec::new()))
    }
}
