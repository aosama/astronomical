//! MLX gathered execution against one Rust-streamed expert layer.

use mlx_bridge::MlxArray;

use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::sparse_experts::{StackedExpertProjection, gather_expert_projection};
use crate::qwen3_5_text::{PerformanceAttribution, PerformanceCounter, PerformanceOperation};
use engine_core::expert_paging::QuantizedExpertPageManifest;
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use crate::qwen3_5_text::model::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;
use crate::qwen3_5_text::model::paged_execution_guards::{
    QuantizedProjectionSlices, StreamedProjectionInputs,
    is_page_slot_source_eligible_for_fused_moe, is_paged_row_count_eligible_for_fused_moe,
};
use crate::qwen3_5_text::model::routed_layer_input::RoutedLayerInput;
use crate::qwen3_5_text::sparse_experts;

/// Per-assignment routed expert rows before any weighted reduction.
pub(in crate::qwen3_5_text::model) enum RoutedExpertAssignmentOutputs {
    /// Sorted gather rows plus the inverse permutation the sorted reduction needs.
    Sorted {
        sorted_outputs: MlxArray,
        inverse_order: MlxArray,
    },
    /// Original-order assignment rows.
    Unsorted { assignment_outputs: MlxArray },
}

/// Where a page's slot of each routed expert comes from.
pub(in crate::qwen3_5_text::model) enum PageSlots<'route> {
    /// Remapped on the GPU from the routed expert ids, through the page's
    /// manifest as it stood when the graph was built. `is_persistent_table`
    /// distinguishes persistent `astro_expert_cache` tables (whose 1-expert
    /// views amortize across forwards via `OnceCell`) from ephemeral
    /// operation-local streamed subsets.
    RemappedOnDevice {
        selected_indices: &'route MlxArray,
        sorted_unique_expert_ids: &'route [usize],
        page_manifest: &'route QuantizedExpertPageManifest,
        is_persistent_table: bool,
    },
    /// Named by a lookup inside the graph (`in_graph_table_serving`), which
    /// may seat experts in the page while the graph is evaluated.
    LookedUp(&'route MlxArray),
}

impl Qwen3_5Model {
    pub(in crate::qwen3_5_text::model) fn forward_moe_paged_with_performance_attribution(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        page_manifest: &QuantizedExpertPageManifest,
        sorted_unique_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        self.forward_moe_remapped_page_with_performance_attribution(
            routed_layer_input,
            paged_expert_weights,
            page_manifest,
            sorted_unique_expert_ids,
            false,
            performance_attribution,
        )
    }

    pub(in crate::qwen3_5_text::model) fn forward_moe_persistent_table_with_performance_attribution(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        page_manifest: &QuantizedExpertPageManifest,
        sorted_unique_expert_ids: &[usize],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        self.forward_moe_remapped_page_with_performance_attribution(
            routed_layer_input,
            paged_expert_weights,
            page_manifest,
            sorted_unique_expert_ids,
            true,
            performance_attribution,
        )
    }

    fn forward_moe_remapped_page_with_performance_attribution(
        &self,
        routed_layer_input: &RoutedLayerInput<'_>,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        page_manifest: &QuantizedExpertPageManifest,
        sorted_unique_expert_ids: &[usize],
        is_persistent_table: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        self.forward_moe_from_page_slots(
            routed_layer_input.layer_index,
            PageSlots::RemappedOnDevice {
                selected_indices: routed_layer_input.selected_indices,
                sorted_unique_expert_ids,
                page_manifest,
                is_persistent_table,
            },
            routed_layer_input.selected_scores,
            paged_expert_weights,
            routed_layer_input.hidden_states,
            routed_layer_input.mixture_of_experts_weights,
            routed_layer_input.should_use_compiled_elementwise_graphs,
            routed_layer_input.pre_prepared_ane_tiles,
            performance_attribution,
        )
    }

    /// One layer's sparse expert output multiplied from a page, with the
    /// shared (non-expert) outputs folded in, measured as one step.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn forward_moe_from_page_slots(
        &self,
        layer_index: usize,
        page_slots: PageSlots<'_>,
        selected_scores: &MlxArray,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        should_use_compiled_elementwise_graphs: bool,
        pre_prepared_ane_tiles: Option<
            &crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles,
        >,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let paged_output = performance_attribution.measure_operation(
            PerformanceOperation::PagedMoeGraphConstruction,
            |measured_attribution| {
                self.build_paged_sparse_output(
                    layer_index,
                    hidden_states,
                    mixture_of_experts_weights,
                    paged_expert_weights,
                    page_slots,
                    selected_scores,
                    should_use_compiled_elementwise_graphs,
                    pre_prepared_ane_tiles,
                    measured_attribution,
                )
            },
        )?;
        performance_attribution.record_counter(
            PerformanceCounter::RustStreamedExpertProjectionGraphCount,
            3,
        );
        Ok(paged_output)
    }

    /// Builds the paged sparse expert output for one decode forward: finds
    /// the routed experts' page slots, streams the weights through the
    /// gathered projection, and folds the shared (non-expert) outputs in.
    ///
    /// Extracted from the `PagedMoeGraphConstruction` measurement so the
    /// measured region reads as one named step instead of an inline closure.
    #[allow(clippy::too_many_arguments)]
    fn build_paged_sparse_output(
        &self,
        layer_index: usize,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        page_slots: PageSlots<'_>,
        selected_scores: &MlxArray,
        should_use_compiled_elementwise_graphs: bool,
        pre_prepared_ane_tiles: Option<
            &crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles,
        >,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let allow_ane_shared_expert_overlap =
            is_page_slot_source_eligible_for_ane_overlap(&page_slots);
        let is_persistent_table_lookup = is_page_slot_source_eligible_for_fused_moe(&page_slots);
        let page_slot_indices = self.resolved_page_slots(page_slots)?;
        // Ephemeral per-token streamed subsets (`RemappedOnDevice`) are
        // discarded immediately after this layer, so forcing a blocking
        // `evaluate_arrays` to build 1-expert offset-0 views adds one sync
        // per layer (+48 waits/token on Flash-Next) that outweighs the fused
        // kernel's GPU savings. Keep fused MoE decode on persistent
        // `astro_expert_cache` tables (`LookedUp`), where views are reused
        // across tokens via `OnceCell` with zero per-token waits.
        if is_persistent_table_lookup
            && let Some(fused_output) = self.try_forward_paged_moe_fused(
                hidden_states,
                mixture_of_experts_weights,
                paged_expert_weights,
                &page_slot_indices,
                selected_scores,
            )?
        {
            return Ok(fused_output);
        }
        self.execute_streamed_routed_and_shared_experts(
            layer_index,
            allow_ane_shared_expert_overlap,
            hidden_states,
            mixture_of_experts_weights,
            paged_expert_weights,
            &page_slot_indices,
            selected_scores,
            should_use_compiled_elementwise_graphs,
            pre_prepared_ane_tiles,
            performance_attribution,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_streamed_routed_and_shared_experts(
        &self,
        layer_index: usize,
        allow_ane_shared_expert_overlap: bool,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        page_slot_indices: &MlxArray,
        selected_scores: &MlxArray,
        should_use_compiled_elementwise_graphs: bool,
        pre_prepared_ane_tiles: Option<
            &crate::qwen3_5_core::model::attention::mixer_out_engine::PrePreparedAneInputTiles,
        >,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        // Concurrent ANE Shared Expert overlap (#3662): flush CB1 (`hidden_states`
        // channel-major fp16 tiles) BEFORE building GPU routed MoE (`CB2`),
        // keeping Metal at 100% occupancy while ANE runs the shared expert in
        // parallel. Never runs on `PageSlots::LookedUp` (decode/verify host-step).
        let pending_shared_expert = if allow_ane_shared_expert_overlap {
            self.try_prepare_shared_expert_overlap(
                layer_index,
                hidden_states,
                pre_prepared_ane_tiles,
            )?
        } else {
            None
        };
        let routed_assignment_outputs = self.streamed_expert_assignment_outputs(
            hidden_states,
            paged_expert_weights,
            page_slot_indices,
            performance_attribution,
        )?;
        if let Some(shared_expert_plan) = pending_shared_expert {
            return self.finish_moe_with_shared_expert_overlap(
                layer_index,
                shared_expert_plan,
                hidden_states,
                mixture_of_experts_weights,
                (&routed_assignment_outputs, selected_scores),
                should_use_compiled_elementwise_graphs,
            );
        }
        self.combine_routed_assignments_and_shared_outputs(
            hidden_states,
            mixture_of_experts_weights,
            (&routed_assignment_outputs, selected_scores),
            should_use_compiled_elementwise_graphs,
        )
    }

    /// Runs the fused 1..16-row MoE decode/verify kernels on a paged expert
    /// table. Guarded on row count before calling `retained_single_expert_views`
    /// so streamed prefill chunks (`token_count > 16`) never trigger a blocking
    /// `evaluate_arrays` sync for views that `forward_from_precomputed_slots`
    /// would discard (#3042).
    fn try_forward_paged_moe_fused(
        &self,
        hidden_states: &MlxArray,
        mixture_of_experts_weights: &Qwen3_5MoEFeedForwardWeights,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        page_slot_indices: &MlxArray,
        selected_scores: &MlxArray,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let token_count = hidden_states.shape().get(1).copied().unwrap_or(0);
        if !is_paged_row_count_eligible_for_fused_moe(token_count) {
            return Ok(None);
        }
        let Some(fused_kernels) = self.optional_accelerators.fused_moe_decode_kernels.as_ref()
        else {
            return Ok(None);
        };
        let Some(single_expert_views) =
            paged_expert_weights.retained_single_expert_views(&self.runtime)?
        else {
            return Ok(None);
        };
        Ok(fused_kernels.forward_qwen_from_precomputed_slots(
            &self.runtime,
            hidden_states,
            mixture_of_experts_weights,
            single_expert_views,
            page_slot_indices,
            selected_scores,
            self.config.experts_per_token() as i32,
        )?)
    }

    /// The page slot of every routed assignment, as a lazy array.
    fn resolved_page_slots(
        &self,
        page_slots: PageSlots<'_>,
    ) -> Result<MlxArray, TextExecutionError> {
        match page_slots {
            PageSlots::LookedUp(table_slots) => Ok(table_slots.retain()?),
            PageSlots::RemappedOnDevice {
                selected_indices,
                sorted_unique_expert_ids,
                page_manifest,
                ..
            } => Ok(engine_core::expert_paging::remap_expert_page_slots(
                &self.runtime,
                selected_indices,
                sorted_unique_expert_ids,
                page_manifest,
                "remap Qwen3.5-MoE expert page slots",
            )?),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn forward_moe_with_streamed_weights(
        &self,
        hidden_states: &MlxArray,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        selected_expert_indices: &MlxArray,
        selected_scores: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let selected_outputs = self.streamed_expert_assignment_outputs(
            hidden_states,
            paged_expert_weights,
            selected_expert_indices,
            performance_attribution,
        )?;
        self.reduced_routed_assignment_outputs(&selected_outputs, selected_scores)
    }

    /// Runs the routed expert chain through one page and returns one row per
    /// assignment, before any weighted reduction.
    ///
    /// Issue #373: mixed serving gathers the covered assignments from the warm
    /// table and the missing assignments from the streamed page, then restores
    /// the original assignment order so ONE weighted reduction consumes the
    /// same values in the same order as the single-page path. Returning rows
    /// instead of a reduced output is what makes that possible.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::qwen3_5_text::model) fn streamed_expert_assignment_outputs(
        &self,
        hidden_states: &MlxArray,
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        selected_expert_indices: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<RoutedExpertAssignmentOutputs, TextExecutionError> {
        let expanded_states = self.runtime.expand_dims(hidden_states, -2)?;
        let expanded_states = self.runtime.expand_dims(&expanded_states, -3)?;
        let sorted_assignments =
            self.sorted_assignments_when_worthwhile(&expanded_states, selected_expert_indices)?;
        let (expert_inputs, expert_indices, indices_are_sorted) = match sorted_assignments.as_ref()
        {
            Some((sorted_states, sorted_indices, _, _)) => (sorted_states, sorted_indices, true),
            None => (&expanded_states, selected_expert_indices, false),
        };
        if let Some(selected_outputs) = self.tiled_routed_expert_outputs(
            hidden_states,
            paged_expert_weights,
            sorted_assignments.as_ref(),
            selected_expert_indices,
        )? {
            return self.routed_assignment_outputs_from(
                selected_outputs,
                sorted_assignments,
                indices_are_sorted,
            );
        }
        let (selected_gate, selected_up) = self.selected_gate_and_up(
            (
                hidden_states,
                selected_expert_indices,
                sorted_assignments.as_ref(),
            ),
            (expert_inputs, expert_indices, indices_are_sorted),
            paged_expert_weights,
            performance_attribution,
        )?;
        let selected_activated = self.runtime.apply_compiled_swiglu(
            &self.compiled_swiglu,
            &selected_gate,
            &selected_up,
        )?;
        let selected_outputs = self.streamed_expert_linear(
            &selected_activated,
            &paged_expert_weights.down_projection,
            expert_indices,
            indices_are_sorted,
            performance_attribution,
        )?;
        self.routed_assignment_outputs_from(
            selected_outputs,
            sorted_assignments,
            indices_are_sorted,
        )
    }

    /// `(gate, up)` through the sorted-expert matmul from the token rows when
    /// the chunk takes it, through MLX's gathered multiply otherwise.
    fn selected_gate_and_up(
        &self,
        (hidden_states, selected_expert_indices, sorted_assignments): (
            &MlxArray,
            &MlxArray,
            Option<
                &crate::qwen3_5_text::model::streamed_expert_assignment_steps::SortedAssignments,
            >,
        ),
        gathered_inputs: (&MlxArray, &MlxArray, bool),
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        match self.token_row_gate_and_up(
            hidden_states,
            paged_expert_weights,
            sorted_assignments,
            selected_expert_indices,
        )? {
            Some(gate_and_up) => Ok(gate_and_up),
            None => self.gathered_gate_and_up(
                gathered_inputs,
                paged_expert_weights,
                performance_attribution,
            ),
        }
    }

    /// `(gate, up)` through MLX's gathered multiply, on the sorted copy of the
    /// rows when the chunk was sorted.
    fn gathered_gate_and_up(
        &self,
        (expert_inputs, expert_indices, indices_are_sorted): (&MlxArray, &MlxArray, bool),
        paged_expert_weights: &Qwen3_5PagedExpertWeights,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let selected_up = self.streamed_expert_linear(
            expert_inputs,
            &paged_expert_weights.up_projection,
            expert_indices,
            indices_are_sorted,
            performance_attribution,
        )?;
        let selected_gate = self.streamed_expert_linear(
            expert_inputs,
            &paged_expert_weights.gate_projection,
            expert_indices,
            indices_are_sorted,
            performance_attribution,
        )?;
        Ok((selected_gate, selected_up))
    }

    fn streamed_expert_linear(
        &self,
        activations: &MlxArray,
        affine_weights: &crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights,
        selected_expert_indices: &MlxArray,
        are_expert_indices_sorted: bool,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
        // Streamed pages and resident layers intentionally converge here on the
        // same canonical operation. Paging decides which arrays are alive; this
        // adapter only describes their matrix layout and assignment ordering.
        // The layer's full expert count, not this page's, so the quantized
        // gather picks the same kernel whichever page it multiplies.
        let assignment_order = sparse_experts::expert_assignment_order(
            are_expert_indices_sorted,
            selected_expert_indices.element_count(),
            self.config.expert_count() as usize,
        );
        let projection_inputs = StreamedProjectionInputs {
            projection_activations: activations,
            selected_expert_indices,
            assignment_order,
        };
        match affine_weights {
            Qwen3_5AffineWeights::Unquantized { weight } => self.project_through_unquantized(
                &projection_inputs,
                weight,
                performance_attribution,
            ),
            Qwen3_5AffineWeights::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_group_size,
                quantization_bits,
            } => {
                let quantized_slices = QuantizedProjectionSlices {
                    packed_weight,
                    quantization_scales,
                    quantization_biases,
                    quantization_group_size: *quantization_group_size,
                    quantization_bits: *quantization_bits,
                };
                self.project_through_quantized(
                    &projection_inputs,
                    &quantized_slices,
                    performance_attribution,
                )
            }
        }
    }

    fn project_through_unquantized(
        &self,
        projection_inputs: &StreamedProjectionInputs<'_>,
        weight: &MlxArray,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        // The transpose is a lazy view from checkpoint linear layout to
        // the `[expert, input, output]` layout expected by gather_mm.
        let transposed_weights = self.runtime.transpose_axes(weight, &[0, 2, 1])?;
        Ok(gather_expert_projection(
            &self.runtime,
            projection_inputs.projection_activations,
            StackedExpertProjection::Dense {
                transposed_weights: &transposed_weights,
            },
            projection_inputs.selected_expert_indices,
            projection_inputs.assignment_order,
            performance_attribution,
        )?)
    }

    fn project_through_quantized(
        &self,
        projection_inputs: &StreamedProjectionInputs<'_>,
        quantized_slices: &QuantizedProjectionSlices<'_>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(gather_expert_projection(
            &self.runtime,
            projection_inputs.projection_activations,
            // Pass the streamed packed page directly to gather_qmm. Taking
            // selected matrices first would recreate the memory expansion
            // that gathered execution exists to avoid.
            StackedExpertProjection::Affine {
                packed_weights: quantized_slices.packed_weight,
                scales: quantized_slices.quantization_scales,
                biases: quantized_slices.quantization_biases,
                group_size: quantized_slices.quantization_group_size,
                bits: quantized_slices.quantization_bits,
            },
            projection_inputs.selected_expert_indices,
            projection_inputs.assignment_order,
            performance_attribution,
        )?)
    }
}

fn is_page_slot_source_eligible_for_ane_overlap(page_slots: &PageSlots<'_>) -> bool {
    !matches!(page_slots, PageSlots::LookedUp(_))
}
