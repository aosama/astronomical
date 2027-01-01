//! Sparse MoE forward execution for `qwen35-moe`:
//! - Resident fused 1..16-row decode/verify fast path (`moe_decode_gemv`)
//! - Tiled sorted-expert 2/4/5/6/8-bit group-64 and 4-bit group-32 prefill (`sorted_expert_matmul`)
//! - MLX `gather_qmm` / `gather_mm` fallback (`sparse_experts`)
//! - Fused sorted/shared expert combination
//! - Paged `astro_expert_cache` serving (full hit vs streamed miss)

use mlx_bridge::MlxArray;
use model_primitives::PerformanceAttribution;
use model_primitives::moe_decode_gemv::{
    FUSED_MOE_MAX_WINDOW_ROWS, MoeFeedForwardWeightViews, MoeRouterWeightView,
    SortedExpertSharedCombinationInputs, combine_sparse_and_shared_experts,
    fused_sorted_expert_shared_combination_if_proven, moe_route_experts,
    moe_sorted_expert_weighted_sum, moe_unsorted_expert_weighted_sum,
};
use model_primitives::sorted_expert_matmul::{
    ExpertStack, TILED_WEIGHT_BITS, sorted_expert_swiglu_from_token_rows,
    tiled_sorted_expert_matmul,
};
use model_primitives::sparse_experts::{
    SortedExpertAssignments, StackedExpertProjection, expert_assignment_order,
    gather_expert_projection, should_use_sorted_expert_reduction, sort_expert_assignments,
};
use text_generation::execution_error::TextExecutionError;

use super::model::Qwen35MoeModel;
use crate::paging::{ExpertPageDisposition, Qwen35MoeExpertPage, remap_expert_page_slots};
use crate::weights::{
    MoeAffineWeights, MoeFeedForwardWeights, MoeRouterGateWeights, quantized_affine_slice,
};

const TILED_MIN_ROWS_PER_EXPERT: usize = 4;

impl Qwen35MoeModel {
    /// Runs one sparse MoE feed-forward block using resident
    /// `astro_expert_cache` tables when complete, or streaming from storage
    /// otherwise.
    pub fn forward_moe_layer(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
        layer_index: usize,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = hidden_states
            .shape()
            .get(hidden_states.shape().len().saturating_sub(2))
            .copied()
            .ok_or(TextExecutionError::InvalidInput {
                description: "MoE hidden states must include token and hidden dimensions",
            })?;
        let expert_capacity = self.expert_pager.layer_plan(layer_index)?.expert_capacity;
        let is_full_hit = matches!(
            self.expert_page_disposition(layer_index, expert_capacity),
            ExpertPageDisposition::FullHit
        );
        if is_full_hit {
            if let Some(fused) = self.try_forward_resident_fused(
                hidden_states,
                moe_weights,
                layer_index,
                expert_capacity,
                token_count,
            )? {
                return Ok(fused);
            }
            let complete_ids: Vec<usize> = (0..expert_capacity).collect();
            let (page, table_map) = self
                .astro_expert_cache
                .borrow()
                .full_coverage_table(layer_index, &complete_ids, expert_capacity)
                .ok_or(TextExecutionError::InvalidInput {
                    description: "astro_expert_cache full hit vanished during forward",
                })?;
            let (selected_ids, selected_scores) = self.route_experts(hidden_states, moe_weights)?;
            return self.execute_table_mapped_page(
                hidden_states,
                moe_weights,
                &page,
                &table_map.slot_by_expert_id,
                &selected_ids,
                &selected_scores,
                attribution,
            );
        }
        self.forward_partial_or_streamed_moe_layer(
            hidden_states,
            moe_weights,
            layer_index,
            expert_capacity,
            attribution,
        )
    }

    fn forward_partial_or_streamed_moe_layer(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
        layer_index: usize,
        expert_capacity: usize,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let (selected_ids, selected_scores) = self.route_experts(hidden_states, moe_weights)?;
        let unique_ids = self.evaluate_unique_routed_expert_ids(&selected_ids)?;
        let warm_table_output = {
            let cache_ref = self.astro_expert_cache.borrow();
            cache_ref
                .full_coverage_table(layer_index, &unique_ids, expert_capacity)
                .map(|(warm_page, table_map)| {
                    self.execute_table_mapped_page(
                        hidden_states,
                        moe_weights,
                        &warm_page,
                        &table_map.slot_by_expert_id,
                        &selected_ids,
                        &selected_scores,
                        attribution,
                    )
                })
        };
        if let Some(output_result) = warm_table_output {
            self.astro_expert_cache
                .borrow_mut()
                .record_routed_reads(layer_index, &unique_ids);
            return output_result;
        }
        let (page, manifest) =
            self.expert_pager
                .stream_selected_experts(&self.runtime, layer_index, &unique_ids)?;
        self.astro_expert_cache
            .borrow_mut()
            .record_disk_load(unique_ids.len(), 1);
        if unique_ids.len() == expert_capacity {
            let _ = self
                .astro_expert_cache
                .borrow_mut()
                .try_adopt_complete_layer(&self.runtime, layer_index, &unique_ids, &page);
        }
        let sorted_unique = manifest.expert_ids.clone();
        let slot_indices = remap_expert_page_slots(
            &self.runtime,
            &selected_ids,
            &sorted_unique,
            &manifest,
            "remap qwen35-moe expert page slots",
        )?;
        let layer_output = self.execute_page_and_shared(
            hidden_states,
            moe_weights,
            &page,
            &slot_indices,
            &selected_scores,
            attribution,
        )?;
        self.warm_leftover_expert_slots_if_funded(
            layer_index,
            expert_capacity,
            &unique_ids,
            &page,
            &layer_output,
        )?;
        Ok(layer_output)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_table_mapped_page(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
        page: &Qwen35MoeExpertPage,
        slot_by_expert_id: &[u32],
        selected_ids: &MlxArray,
        selected_scores: &MlxArray,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let slot_table = self
            .runtime
            .array_from_u32(slot_by_expert_id, &[slot_by_expert_id.len() as i32])?;
        let slot_indices = self.runtime.take_axis(&slot_table, selected_ids, 0)?;
        self.execute_page_and_shared(
            hidden_states,
            moe_weights,
            page,
            &slot_indices,
            selected_scores,
            attribution,
        )
    }

    /// Runs a whole-expert feed-forward block (used by the in-checkpoint 1-lane
    /// MoE MTP head).
    pub fn forward_whole_experts(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
        experts: &Qwen35MoeExpertPage,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_count = hidden_states.shape().get(1).copied().unwrap_or(0);
        if let Some(output) = self.run_fused_resident_page(
            hidden_states,
            moe_weights,
            experts,
            self.config.expert_count() as usize,
            token_count,
        )? {
            return Ok(output);
        }
        let (selected_ids, selected_scores) = self.route_experts(hidden_states, moe_weights)?;
        self.execute_page_and_shared(
            hidden_states,
            moe_weights,
            experts,
            &selected_ids,
            &selected_scores,
            attribution,
        )
    }

    fn run_fused_resident_page(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
        page: &Qwen35MoeExpertPage,
        expert_capacity: usize,
        token_count: i32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        if token_count > FUSED_MOE_MAX_WINDOW_ROWS {
            return Ok(None);
        }
        let Some(kernels) = self.moe_accelerators.fused_moe_decode_kernels.as_ref() else {
            return Ok(None);
        };
        let Some(views) = moe_weight_views(moe_weights) else {
            return Ok(None);
        };
        let Some(single_views) = page.retained_single_expert_views(&self.runtime)? else {
            return Ok(None);
        };
        let top_k = self.config.experts_per_token() as i32;
        let normalize = self.config.normalizes_top_k_probabilities();
        let output = kernels.forward_resident_layer(
            &self.runtime,
            hidden_states,
            &views,
            single_views,
            expert_capacity as i32,
            top_k,
            normalize,
        )?;
        Ok(output.map(|layer_out| layer_out.output))
    }

    fn try_forward_resident_fused(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
        layer_index: usize,
        expert_capacity: usize,
        token_count: i32,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let complete_ids: Vec<usize> = (0..expert_capacity).collect();
        let cache = self.astro_expert_cache.borrow();
        let Some((page, manifest)) =
            cache.full_coverage_table(layer_index, &complete_ids, expert_capacity)
        else {
            return Ok(None);
        };
        let is_identity_slots = manifest
            .slot_by_expert_id
            .iter()
            .enumerate()
            .all(|(expert_id, &slot)| slot as usize == expert_id);
        if !is_identity_slots {
            return Ok(None);
        }
        self.run_fused_resident_page(
            hidden_states,
            moe_weights,
            &page,
            expert_capacity,
            token_count,
        )
    }

    fn route_experts(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let router_logits = match &moe_weights.router_projection {
            MoeRouterGateWeights::Affine(affine) => self.affine_linear(hidden_states, affine)?,
            MoeRouterGateWeights::Unquantized(weight) => {
                let transposed = self.runtime.transpose_axes(weight, &[1, 0])?;
                self.runtime.matmul(hidden_states, &transposed)?
            }
        };
        Ok(moe_route_experts(
            &self.runtime,
            &router_logits,
            self.config.experts_per_token() as i32,
            self.config.normalizes_top_k_probabilities(),
        )?)
    }

    fn evaluate_unique_routed_expert_ids(
        &self,
        selected_ids: &MlxArray,
    ) -> Result<Vec<usize>, TextExecutionError> {
        self.runtime.evaluate_arrays(&[selected_ids])?;
        let mut unique_ids: Vec<usize> = selected_ids
            .to_vec_u32()?
            .into_iter()
            .map(|id| id as usize)
            .collect();
        unique_ids.sort_unstable();
        unique_ids.dedup();
        Ok(unique_ids)
    }

    fn warm_leftover_expert_slots_if_funded(
        &self,
        layer_index: usize,
        expert_capacity: usize,
        unique_ids: &[usize],
        page: &Qwen35MoeExpertPage,
        layer_output: &MlxArray,
    ) -> Result<(), TextExecutionError> {
        if unique_ids.is_empty() || unique_ids.len() >= expert_capacity {
            return Ok(());
        }
        let page_bytes =
            engine_core::expert_paging::ExpertWeightPage::resident_payload_byte_count(page);
        if page_bytes == 0 {
            return Ok(());
        }
        let warm_slot_count = {
            let cache = self.astro_expert_cache.borrow();
            let stats = cache.statistics();
            let spare_bytes = stats
                .maximum_resident_payload_byte_count
                .saturating_sub(stats.resident_payload_byte_count);
            if spare_bytes < page_bytes {
                return Ok(());
            }
            let per_expert_bytes = (page_bytes / unique_ids.len() as u64).max(1);
            let funded_new_slots = usize::try_from(spare_bytes / per_expert_bytes)
                .unwrap_or(expert_capacity)
                .min(expert_capacity);
            cache
                .occupied_slot_count(layer_index)
                .saturating_add(funded_new_slots)
                .min(expert_capacity)
        };
        if warm_slot_count == 0 {
            return Ok(());
        }
        self.runtime.evaluate_arrays(&[layer_output])?;
        let mut cache_mut = self.astro_expert_cache.borrow_mut();
        cache_mut.queue_pending_prefetch_insert(layer_index, unique_ids, page, warm_slot_count)?;
        let _ = cache_mut.flush_pending_inserts(&self.runtime)?;
        Ok(())
    }

    fn execute_page_and_shared(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
        page: &Qwen35MoeExpertPage,
        page_slot_indices: &MlxArray,
        selected_scores: &MlxArray,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let expanded = self
            .runtime
            .expand_dims(&self.runtime.expand_dims(hidden_states, -2)?, -3)?;
        let use_sorted = should_use_sorted_expert_reduction(
            page_slot_indices.element_count(),
            self.moe_accelerators.sorted_weighted_sum_kernel.is_some(),
        );
        let sorted = if use_sorted {
            Some(sort_expert_assignments(
                &self.runtime,
                &expanded,
                page_slot_indices,
                attribution,
            )?)
        } else {
            None
        };
        let routed_outputs = self.run_routed_page_matmul(
            hidden_states,
            &expanded,
            page,
            page_slot_indices,
            sorted.as_ref(),
            attribution,
        )?;
        let (shared_output, shared_gate) = self.run_shared_expert(hidden_states, moe_weights)?;
        self.combine_routed_and_shared(
            &routed_outputs,
            sorted.as_ref(),
            selected_scores,
            &shared_output,
            &shared_gate,
        )
    }

    fn combine_routed_and_shared(
        &self,
        routed_outputs: &MlxArray,
        sorted: Option<&SortedExpertAssignments>,
        selected_scores: &MlxArray,
        shared_output: &MlxArray,
        shared_gate: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        if let (Some(sorted_assign), Some(combo_kernel)) = (
            sorted,
            self.moe_accelerators
                .sorted_shared_combination_kernel
                .as_ref(),
        ) {
            let combo = SortedExpertSharedCombinationInputs {
                sorted_expert_outputs: routed_outputs,
                inverse_order: &sorted_assign.inverse_order,
                selected_scores,
                shared_expert_output: shared_output,
                shared_expert_gate_logits: shared_gate,
            };
            if let Some(fused) = fused_sorted_expert_shared_combination_if_proven(
                &self.runtime,
                combo_kernel,
                &combo,
            )? {
                return Ok(fused);
            }
        }
        let sparse_sum = match sorted {
            Some(sorted_assign) => {
                let sum_kernel = self
                    .moe_accelerators
                    .sorted_weighted_sum_kernel
                    .as_ref()
                    .ok_or(TextExecutionError::InvalidInput {
                        description: "sorted weighted sum kernel missing",
                    })?;
                moe_sorted_expert_weighted_sum(
                    &self.runtime,
                    sum_kernel,
                    routed_outputs,
                    &sorted_assign.inverse_order,
                    selected_scores,
                )?
            }
            None => {
                let assignment_outputs = self.runtime.squeeze_axis(routed_outputs, -2)?;
                moe_unsorted_expert_weighted_sum(
                    &self.runtime,
                    &assignment_outputs,
                    selected_scores,
                )?
            }
        };
        Ok(combine_sparse_and_shared_experts(
            &self.runtime,
            &sparse_sum,
            shared_output,
            shared_gate,
        )?)
    }

    fn run_routed_page_matmul(
        &self,
        hidden_states: &MlxArray,
        expanded: &MlxArray,
        page: &Qwen35MoeExpertPage,
        page_slot_indices: &MlxArray,
        sorted: Option<&SortedExpertAssignments>,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        if let Some(sorted_assign) = sorted
            && let Some(tiled_out) = self.try_tiled_routed_experts(
                hidden_states,
                page,
                sorted_assign,
                page_slot_indices,
            )?
        {
            return Ok(tiled_out);
        }
        let (inputs, indices, is_sorted) = match sorted {
            Some(s) => (&s.sorted_states, &s.sorted_indices, true),
            None => (expanded, page_slot_indices, false),
        };
        let up =
            self.gather_projection(inputs, &page.up_projection, indices, is_sorted, attribution)?;
        let gate = self.gather_projection(
            inputs,
            &page.gate_projection,
            indices,
            is_sorted,
            attribution,
        )?;
        let activated =
            self.runtime
                .apply_compiled_swiglu(&self.kernels.compiled_swiglu, &gate, &up)?;
        self.gather_projection(
            &activated,
            &page.down_projection,
            indices,
            is_sorted,
            attribution,
        )
    }

    fn try_tiled_routed_experts(
        &self,
        hidden_states: &MlxArray,
        page: &Qwen35MoeExpertPage,
        sorted: &SortedExpertAssignments,
        page_slot_indices: &MlxArray,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let Some(kernels) = self.moe_accelerators.tiled_expert_kernels.as_ref() else {
            return Ok(None);
        };
        let expert_count = self.config.expert_count() as usize;
        if expert_count == 0
            || page_slot_indices.element_count() < TILED_MIN_ROWS_PER_EXPERT * expert_count
        {
            return Ok(None);
        }
        let (Some(gate), Some(up), Some(down)) = (
            tiled_stack(&page.gate_projection),
            tiled_stack(&page.up_projection),
            tiled_stack(&page.down_projection),
        ) else {
            return Ok(None);
        };
        let top_k = self.config.experts_per_token() as i32;
        let activated = match sorted_expert_swiglu_from_token_rows(
            &self.runtime,
            kernels,
            (hidden_states, &sorted.sorted_order, &sorted.sorted_indices),
            top_k,
            (&gate, &up),
        ) {
            Ok(out) => out,
            Err(_) => return Ok(None),
        };
        match tiled_sorted_expert_matmul(
            &self.runtime,
            kernels,
            &activated,
            &down,
            &sorted.sorted_indices,
        ) {
            Ok(out) => Ok(Some(out)),
            Err(_) => Ok(None),
        }
    }

    fn gather_projection(
        &self,
        activations: &MlxArray,
        weights: &MoeAffineWeights,
        indices: &MlxArray,
        is_sorted: bool,
        attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let order = expert_assignment_order(
            is_sorted,
            indices.element_count(),
            self.config.expert_count() as usize,
        );
        match weights {
            MoeAffineWeights::Unquantized { weight } => {
                let transposed = self.runtime.transpose_axes(weight, &[0, 2, 1])?;
                Ok(gather_expert_projection(
                    &self.runtime,
                    activations,
                    StackedExpertProjection::Dense {
                        transposed_weights: &transposed,
                    },
                    indices,
                    order,
                    attribution,
                )?)
            }
            MoeAffineWeights::Quantized {
                packed_weight,
                quantization_scales,
                quantization_biases,
                quantization_group_size,
                quantization_bits,
            } => Ok(gather_expert_projection(
                &self.runtime,
                activations,
                StackedExpertProjection::Affine {
                    packed_weights: packed_weight,
                    scales: quantization_scales,
                    biases: quantization_biases,
                    group_size: *quantization_group_size,
                    bits: *quantization_bits,
                },
                indices,
                order,
                attribution,
            )?),
        }
    }

    fn run_shared_expert(
        &self,
        hidden_states: &MlxArray,
        moe_weights: &MoeFeedForwardWeights,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let gate = self.affine_linear(hidden_states, &moe_weights.shared_expert_gate_projection)?;
        let up = self.affine_linear(hidden_states, &moe_weights.shared_expert_up_projection)?;
        let activated =
            self.runtime
                .apply_compiled_swiglu(&self.kernels.compiled_swiglu, &gate, &up)?;
        let output = self.affine_linear(&activated, &moe_weights.shared_expert_down_projection)?;
        let gate_logits = self.affine_linear(
            hidden_states,
            &moe_weights.shared_expert_output_gate_projection,
        )?;
        Ok((output, gate_logits))
    }
}

fn is_supported_tiled_quantization(bits: i32, group_size: i32) -> bool {
    (group_size == 64 && TILED_WEIGHT_BITS.contains(&bits)) || (group_size == 32 && bits == 4)
}

fn tiled_stack(weights: &MoeAffineWeights) -> Option<ExpertStack<'_>> {
    let slice = quantized_affine_slice(weights)?;
    is_supported_tiled_quantization(slice.bits, slice.group_size).then_some(ExpertStack {
        packed_weight: slice.packed_weight,
        scales: slice.scales,
        biases: slice.biases,
    })
}

fn moe_weight_views(weights: &MoeFeedForwardWeights) -> Option<MoeFeedForwardWeightViews<'_>> {
    let router_projection = match &weights.router_projection {
        MoeRouterGateWeights::Unquantized(w)
        | MoeRouterGateWeights::Affine(MoeAffineWeights::Unquantized { weight: w }) => {
            MoeRouterWeightView::Unquantized(w)
        }
        MoeRouterGateWeights::Affine(affine) => {
            MoeRouterWeightView::Quantized(quantized_affine_slice(affine)?)
        }
    };
    Some(MoeFeedForwardWeightViews {
        router_projection,
        shared_expert_gate_projection: quantized_affine_slice(
            &weights.shared_expert_gate_projection,
        )?,
        shared_expert_up_projection: quantized_affine_slice(&weights.shared_expert_up_projection)?,
        shared_expert_down_projection: quantized_affine_slice(
            &weights.shared_expert_down_projection,
        )?,
        shared_expert_output_gate_projection: quantized_affine_slice(
            &weights.shared_expert_output_gate_projection,
        )?,
    })
}
