//! A paged expert layer's last step: the routed experts' router-weighted
//! sum joined with the gated shared expert.
//!
//! A prompt chunk whose assignments were sorted does both in one Metal pass
//! with the fused kernel, bit for bit equal to reducing first and combining
//! after (issue #2585): the kernel reads only the routed rows, so it serves
//! experts held in the `astro_expert_cache` and experts streamed from the
//! SSD alike. One reply token, unsorted assignments and dtypes the kernel
//! is not proven for reduce first and then combine, as before.

use mlx_bridge::MlxArray;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::model_math::sorted_expert_shared_combination::{
    SortedExpertSharedCombinationInputs, fused_sorted_expert_shared_combination_if_proven,
};
use crate::qwen3_5_text::model::Qwen3_5Model;

use crate::qwen3_5_text::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use crate::qwen3_5_text::model::output_combination;
use crate::qwen3_5_text::model::paged_execution::RoutedExpertAssignmentOutputs;
use crate::qwen3_5_text::model::routing::{
    qwen3_5_moe_sorted_expert_weighted_sum, qwen3_5_moe_unsorted_expert_weighted_sum,
};

/// The shared expert's down-projection output and its gate logits.
struct SharedExpertOutputs {
    output: MlxArray,
    gate_logits: MlxArray,
}

use crate::qwen3_5_core::model::attention::shared_expert_engine::{
    AneOverlapTileRequest, PrePreparedAneInputTiles,
};
use crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::PendingAneOverlapPlan;

impl Qwen3_5Model {
    /// Prepares channel-major fp16 tiles for `hidden_states` and flushes `CB1`
    /// when concurrent ANE `Shared Expert` overlap is active for `hidden_states`,
    /// or adopts the zero-bubble pre-MoE batch (`QueuedPreMoeAneDispatch`) so
    /// `CB1` is evaluated only AFTER `CB2` (`Routed MoE`) is queued in Metal.
    pub(in crate::qwen3_5_text::model) fn try_prepare_shared_expert_overlap(
        &self,
        layer_index: usize,
        hidden_states: &MlxArray,
        pre_prepared_tiles: Option<&PrePreparedAneInputTiles>,
    ) -> Result<Option<PendingAneOverlapPlan>, TextExecutionError> {
        let matches_queued = self
            .optional_accelerators
            .queued_pre_moe_ane_dispatch
            .borrow()
            .as_ref()
            .and_then(|batch| {
                (batch.layer_index() == layer_index)
                    .then(|| batch.shared_expert_metadata())
                    .flatten()
            });
        if let Some((offloaded_tokens, token_count, is_fail_closed)) = matches_queued
            && let Some(batch) = self
                .optional_accelerators
                .queued_pre_moe_ane_dispatch
                .borrow_mut()
                .take()
        {
            return Ok(Some(PendingAneOverlapPlan {
                stage: crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::PendingAneOverlapStage::QueuedPreMoeBatch(batch),
                offloaded_tokens,
                token_count,
                is_fail_closed,
            }));
        }
        self.try_prepare_shared_expert_overlap_with_flush_choice(
            layer_index,
            hidden_states,
            pre_prepared_tiles,
            true,
        )
    }

    pub(in crate::qwen3_5_text::model) fn try_prepare_shared_expert_overlap_with_flush_choice(
        &self,
        layer_index: usize,
        hidden_states: &MlxArray,
        pre_prepared_tiles: Option<&PrePreparedAneInputTiles>,
        should_flush_cb1: bool,
    ) -> Result<Option<PendingAneOverlapPlan>, TextExecutionError> {
        let Some(engine) = self
            .optional_accelerators
            .shared_expert_overlap_engine
            .as_deref()
        else {
            return Ok(None);
        };
        let shape = hidden_states.shape();
        if shape.len() != 3 || shape[0] != 1 || !engine.handles(shape[1]) {
            return Ok(None);
        }
        let token_count = shape[1];
        let Some((tile_count, offloaded_tokens, ane_input)) =
            crate::qwen3_5_core::model::attention::attention_in_engine::slice_or_pad_ane_tiles(
                hidden_states,
                engine.tile_token_count(),
            )?
        else {
            return Ok(None);
        };
        PendingAneOverlapPlan::from_prepare_result(
            "ANE Shared Expert CB1 prepare",
            layer_index,
            offloaded_tokens,
            token_count,
            engine.is_fail_closed(),
            engine.prepare_tiles(
                AneOverlapTileRequest {
                    runtime: &self.runtime,
                    layer_index,
                    hidden_states: &ane_input,
                    tile_count,
                    pre_prepared_tiles,
                },
                should_flush_cb1,
            ),
        )
    }

    /// Flushes `CB2` (GPU routed MoE weighted sum), dispatches ANE Shared Expert
    /// on the background thread as soon as `CB1` finishes (when not already
    /// pre-dispatched), joins the gated shared expert output, appends any
    /// remainder tail on GPU, and fuses the routed + shared sum in one Metal
    /// pass whenever all tokens were offloaded.
    pub(in crate::qwen3_5_text::model) fn finish_moe_with_shared_expert_overlap(
        &self,
        layer_index: usize,
        plan: PendingAneOverlapPlan,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        (routed_assignment_outputs, selected_scores): (&RoutedExpertAssignmentOutputs, &MlxArray),
        should_use_compiled_elementwise_graphs: bool,
    ) -> Result<MlxArray, TextExecutionError> {
        let sparse_expert_output =
            self.reduced_routed_assignment_outputs(routed_assignment_outputs, selected_scores)?;
        self.runtime.async_eval_arrays(&[&sparse_expert_output])?;
        let resolved = match plan.into_pending_output(&self.runtime) {
            Ok(resolved) => resolved,
            Err(failure) => {
                return self.handle_shared_expert_overlap_failure(
                    layer_index,
                    failure.is_fail_closed,
                    &failure.error,
                    hidden_states,
                    mixture_of_experts_weights,
                    &sparse_expert_output,
                    should_use_compiled_elementwise_graphs,
                );
            }
        };

        if resolved.offloaded_tokens == resolved.token_count {
            return match resolved.pending.join_output_adding_residual(
                &self.runtime,
                &sparse_expert_output,
                hidden_states.dtype(),
            ) {
                Ok(combined_output) => Ok(combined_output),
                Err(error) => self.handle_shared_expert_overlap_failure(
                    layer_index,
                    resolved.is_fail_closed,
                    &error,
                    hidden_states,
                    mixture_of_experts_weights,
                    &sparse_expert_output,
                    should_use_compiled_elementwise_graphs,
                ),
            };
        }

        let ane_shared = match resolved
            .pending
            .join_output(&self.runtime, hidden_states.dtype())
        {
            Ok(gated_shared) => gated_shared,
            Err(error) => {
                return self.handle_shared_expert_overlap_failure(
                    layer_index,
                    resolved.is_fail_closed,
                    &error,
                    hidden_states,
                    mixture_of_experts_weights,
                    &sparse_expert_output,
                    should_use_compiled_elementwise_graphs,
                );
            }
        };
        self.combine_ane_and_trailing_shared_expert(
            &ane_shared,
            hidden_states,
            mixture_of_experts_weights,
            &sparse_expert_output,
            resolved.offloaded_tokens,
            resolved.token_count,
        )
    }

    fn combine_ane_and_trailing_shared_expert(
        &self,
        ane_shared: &MlxArray,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        sparse_expert_output: &MlxArray,
        offloaded_tokens: i32,
        token_count: i32,
    ) -> Result<MlxArray, TextExecutionError> {
        let tail_hidden =
            crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::slice_trailing_tokens(
                &self.runtime,
                hidden_states,
                offloaded_tokens,
                token_count,
            )?;
        let tail_shared = self.shared_expert_outputs(&tail_hidden, mixture_of_experts_weights)?;
        let tail_gated = self.runtime.multiply(
            &self.runtime.sigmoid(&tail_shared.gate_logits)?,
            &tail_shared.output,
        )?;
        let gated_shared = self
            .runtime
            .concatenate_axis(&[ane_shared, &tail_gated], 1)?;
        Ok(self.runtime.add(sparse_expert_output, &gated_shared)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_shared_expert_overlap_failure(
        &self,
        layer_index: usize,
        is_fail_closed: bool,
        error: &str,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        sparse_expert_output: &MlxArray,
        should_use_compiled_elementwise_graphs: bool,
    ) -> Result<MlxArray, TextExecutionError> {
        crate::qwen3_5_core::model::gated_delta_layers::gated_delta_ane_prefill::handle_ane_prefill_error(
            "ANE Shared Expert overlap",
            layer_index,
            is_fail_closed,
            error,
        )?;
        self.combine_paged_sparse_and_shared_outputs(
            hidden_states,
            mixture_of_experts_weights,
            sparse_expert_output,
            should_use_compiled_elementwise_graphs,
        )
    }

    /// Joins `(routed rows, router scores)` with the shared expert.
    pub(in crate::qwen3_5_text::model) fn combine_routed_assignments_and_shared_outputs(
        &self,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        (routed_assignment_outputs, selected_scores): (&RoutedExpertAssignmentOutputs, &MlxArray),
        should_use_compiled_elementwise_graphs: bool,
    ) -> Result<MlxArray, TextExecutionError> {
        let shared_expert =
            self.shared_expert_outputs(hidden_states, mixture_of_experts_weights)?;
        if should_use_compiled_elementwise_graphs
            && let Some(fused_output) = self.fused_routed_and_shared_combination(
                routed_assignment_outputs,
                selected_scores,
                &shared_expert,
            )?
        {
            return Ok(fused_output);
        }
        let sparse_expert_output =
            self.reduced_routed_assignment_outputs(routed_assignment_outputs, selected_scores)?;
        self.combine_reduced_and_shared_outputs(
            &sparse_expert_output,
            &shared_expert,
            should_use_compiled_elementwise_graphs,
        )
    }

    /// Joins an already reduced routed sum with the shared expert: the
    /// reply token's mixed route and the prediction head reduce their own.
    pub(in crate::qwen3_5_text::model) fn combine_paged_sparse_and_shared_outputs(
        &self,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        sparse_expert_output: &MlxArray,
        should_use_compiled_elementwise_graphs: bool,
    ) -> Result<MlxArray, TextExecutionError> {
        let shared_expert =
            self.shared_expert_outputs(hidden_states, mixture_of_experts_weights)?;
        self.combine_reduced_and_shared_outputs(
            sparse_expert_output,
            &shared_expert,
            should_use_compiled_elementwise_graphs,
        )
    }

    /// The router-score weighted sum of the routed rows, through the sorted
    /// kernel when the assignments were sorted.
    pub(in crate::qwen3_5_text::model) fn reduced_routed_assignment_outputs(
        &self,
        routed_assignment_outputs: &RoutedExpertAssignmentOutputs,
        selected_scores: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        match routed_assignment_outputs {
            RoutedExpertAssignmentOutputs::Sorted {
                sorted_outputs,
                inverse_order,
            } => Ok(qwen3_5_moe_sorted_expert_weighted_sum(
                &self.runtime,
                self.sorted_expert_weighted_sum_kernel()?,
                sorted_outputs,
                inverse_order,
                selected_scores,
            )?),
            RoutedExpertAssignmentOutputs::Unsorted { assignment_outputs } => {
                Ok(qwen3_5_moe_unsorted_expert_weighted_sum(
                    &self.runtime,
                    assignment_outputs,
                    selected_scores,
                )?)
            }
        }
    }

    /// The fused one-pass combination, or `None` when it does not apply:
    /// the kernel was not kept at load, the assignments were not sorted, or
    /// the dtypes are not the ones its bit-for-bit contract is proven for.
    fn fused_routed_and_shared_combination(
        &self,
        routed_assignment_outputs: &RoutedExpertAssignmentOutputs,
        selected_scores: &MlxArray,
        shared_expert: &SharedExpertOutputs,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let (
            Some(combination_kernel),
            RoutedExpertAssignmentOutputs::Sorted {
                sorted_outputs,
                inverse_order,
            },
        ) = (
            self.optional_accelerators
                .sorted_expert_shared_combination_kernel
                .as_ref(),
            routed_assignment_outputs,
        )
        else {
            return Ok(None);
        };
        let combination_inputs = SortedExpertSharedCombinationInputs {
            sorted_expert_outputs: sorted_outputs,
            inverse_order,
            selected_scores,
            shared_expert_output: &shared_expert.output,
            shared_expert_gate_logits: &shared_expert.gate_logits,
        };
        Ok(fused_sorted_expert_shared_combination_if_proven(
            &self.runtime,
            combination_kernel,
            &combination_inputs,
        )?)
    }

    fn shared_expert_outputs(
        &self,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
    ) -> Result<SharedExpertOutputs, TextExecutionError> {
        let shared_gate = self.quantized_linear(
            hidden_states,
            &mixture_of_experts_weights.shared_expert_gate_projection,
        )?;
        let shared_up = self.quantized_linear(
            hidden_states,
            &mixture_of_experts_weights.shared_expert_up_projection,
        )?;
        let shared_activated =
            self.runtime
                .apply_compiled_swiglu(&self.compiled_swiglu, &shared_gate, &shared_up)?;
        Ok(SharedExpertOutputs {
            output: self.quantized_linear(
                &shared_activated,
                &mixture_of_experts_weights.shared_expert_down_projection,
            )?,
            gate_logits: self.quantized_linear(
                hidden_states,
                &mixture_of_experts_weights.shared_expert_output_gate_projection,
            )?,
        })
    }

    fn combine_reduced_and_shared_outputs(
        &self,
        sparse_expert_output: &MlxArray,
        shared_expert: &SharedExpertOutputs,
        should_use_compiled_elementwise_graphs: bool,
    ) -> Result<MlxArray, TextExecutionError> {
        if should_use_compiled_elementwise_graphs {
            return Ok(self
                .runtime
                .apply_compiled_sparse_shared_expert_combination(
                    &self.compiled_elementwise_graphs,
                    sparse_expert_output,
                    &shared_expert.output,
                    &shared_expert.gate_logits,
                )?);
        }
        Ok(output_combination::combine_sparse_and_shared_experts(
            &self.runtime,
            sparse_expert_output,
            &shared_expert.output,
            &shared_expert.gate_logits,
        )?)
    }
}
