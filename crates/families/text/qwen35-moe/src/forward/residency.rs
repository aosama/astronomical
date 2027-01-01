//! Budget-governed loading, `astro_expert_cache` preloading, residency
//! telemetry, and live MLX memory-ceiling resizing for [`Qwen35MoeModel`].

use std::path::Path;

use engine_core::ExpertResidencyTelemetry;
use engine_core::inference_engine::InferenceEngineError;
use ipc_protocol::{ExpertLayerSeatingCounts, ExpertMemoryMode};
use memory_policy::placement::EnginePlacement;
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use text_generation::FamilyExecutionPolicy;
use text_generation::engine_errors::{
    fatal_engine_error, fatal_runtime_error, invalid_request_error,
};
use text_generation::execution_error::TextExecutionError;
use text_generation::speculative::draft_round_target::DrafterRoomDecision;

use super::model::Qwen35MoeModel;
use crate::artifact::{ValidatedQwen35MoeArtifact, expert_layer_plans_for_artifact};
use crate::memory_budget::{MoeMemoryBudget, ResolvedMoeResidencyPlan};
use crate::paging::ExpertPageDisposition;

impl Qwen35MoeModel {
    /// Validates `active_memory_limit_bytes` against the checkpoint's
    /// [`MoeMemoryBudget`], binds resident core weights, applies `policy`, and
    /// preloads as many complete expert layers into `astro_expert_cache` as fit
    /// within the resolved budget.
    #[allow(clippy::too_many_arguments)]
    pub fn load_for_serving(
        runtime: MlxRuntime,
        validated_artifact: &mut ValidatedQwen35MoeArtifact,
        model_directory: &Path,
        active_memory_limit_bytes: usize,
        kv_growth_tokens: usize,
        policy: FamilyExecutionPolicy,
        attribution: &mut PerformanceAttribution,
    ) -> Result<Self, InferenceEngineError> {
        let layer_plans = expert_layer_plans_for_artifact(validated_artifact, model_directory)
            .map_err(|plan_err| fatal_engine_error(plan_err.to_string()))?;
        let max_prompt_chunk = policy
            .in_memory_prompt_chunk_tokens
            .max(policy.streaming_prompt_chunk_tokens);
        let memory_budget = MoeMemoryBudget::from_artifact_and_layer_plans(
            validated_artifact.total_payload_bytes(),
            &layer_plans,
            validated_artifact.config(),
            max_prompt_chunk,
        )
        .map_err(fatal_engine_error)?;
        let limit_u64 = u64::try_from(active_memory_limit_bytes).unwrap_or(u64::MAX);
        let residency_plan = memory_budget
            .resolve_for_limit(limit_u64)
            .map_err(|budget_err| invalid_request_error(budget_err.to_string()))?;
        let should_bind_vision = validated_artifact.supports_image_input();
        let mut model = Self::bind_and_construct_with_plans(
            runtime,
            validated_artifact,
            model_directory,
            layer_plans,
            should_bind_vision,
            kv_growth_tokens,
            memory_budget,
            attribution,
        )
        .map_err(|init_err| fatal_engine_error(init_err.to_string()))?;
        let layer_config = model.hybrid_layer_config();
        model
            .kernels
            .apply_execution_policy(&model.runtime, layer_config, policy, attribution)
            .map_err(|kernel_err| fatal_engine_error(kernel_err.to_string()))?;
        model
            .apply_resolved_residency_plan(residency_plan)
            .map_err(|preload_err| fatal_engine_error(preload_err.to_string()))?;
        model
            .astro_expert_cache
            .borrow_mut()
            .forget_disk_loads_made_while_loading();
        Ok(model)
    }

    pub(crate) fn apply_resolved_residency_plan(
        &mut self,
        residency_plan: ResolvedMoeResidencyPlan,
    ) -> Result<(), TextExecutionError> {
        self.astro_expert_cache
            .borrow_mut()
            .set_capacity(residency_plan.kept_expert_budget_bytes);
        self.preload_funded_complete_layers(self.expert_pager.layer_count())?;
        Ok(())
    }

    /// Preloads complete MoE layers in layer order while each layer's complete
    /// expert byte count fits inside `astro_expert_cache`'s remaining budget,
    /// without reading unfunded layers from disk.
    pub fn preload_funded_complete_layers(
        &mut self,
        max_layers_to_consider: usize,
    ) -> Result<usize, TextExecutionError> {
        let layer_count = self.expert_pager.layer_count().min(max_layers_to_consider);
        let mut newly_seated_layers = 0_usize;
        for layer_index in 0..layer_count {
            let plan = self.expert_pager.layer_plan(layer_index)?;
            let expert_capacity = plan.expert_capacity;
            if self.expert_page_disposition(layer_index, expert_capacity)
                == ExpertPageDisposition::FullHit
            {
                continue;
            }
            let layer_bytes = plan.complete_expert_payload_byte_count().map_err(|err| {
                TextExecutionError::ExpertSourceFailure {
                    description: err.to_string(),
                }
            })?;
            let remaining_budget_bytes = {
                let cache = self.astro_expert_cache.borrow();
                let stats = cache.statistics();
                stats
                    .maximum_resident_payload_byte_count
                    .saturating_sub(stats.resident_payload_byte_count)
            };
            if layer_bytes > remaining_budget_bytes {
                break;
            }
            let (page, _manifest) = self
                .expert_pager
                .load_complete_layer(&self.runtime, layer_index)?;
            let complete_ids: Vec<usize> = (0..expert_capacity).collect();
            let _ = page.retained_single_expert_views(&self.runtime)?;
            let adopted = self
                .astro_expert_cache
                .borrow_mut()
                .try_adopt_complete_layer(&self.runtime, layer_index, &complete_ids, &page)?;
            if !adopted {
                break;
            }
            newly_seated_layers += 1;
        }
        Ok(newly_seated_layers)
    }

    #[must_use]
    pub fn expert_memory_mode(&self) -> ExpertMemoryMode {
        if self.all_streamable_weights_are_resident() {
            ExpertMemoryMode::Resident
        } else if self.held_expert_payload_bytes() > 0 {
            ExpertMemoryMode::Hybrid
        } else {
            ExpertMemoryMode::Paged
        }
    }

    #[must_use]
    pub fn engine_placement(&self, active_memory_limit_bytes: u64) -> EnginePlacement {
        match self
            .memory_budget
            .resolve_for_limit(active_memory_limit_bytes)
        {
            Ok(plan) => plan.engine_placement,
            Err(budget_err) => {
                let shortfall_bytes = self
                    .memory_budget
                    .complete_residency_required_bytes()
                    .saturating_sub(active_memory_limit_bytes)
                    .max(
                        budget_err
                            .minimum_required_bytes()
                            .saturating_sub(active_memory_limit_bytes),
                    )
                    .max(1);
                EnginePlacement::CompleteResidencyDoesNotFit { shortfall_bytes }
            }
        }
    }

    #[must_use]
    pub fn held_expert_payload_bytes(&self) -> u64 {
        self.astro_expert_cache
            .borrow()
            .statistics()
            .resident_payload_byte_count
    }

    #[must_use]
    pub const fn held_model_core_payload_bytes(&self) -> u64 {
        self.memory_budget.core_weight_bytes
    }

    #[must_use]
    pub fn minimum_mlx_memory_ceiling_bytes(&self) -> u64 {
        self.memory_budget.streaming_floor_bytes().max(1)
    }

    #[must_use]
    pub fn expert_residency_telemetry(&self) -> ExpertResidencyTelemetry {
        let cache = self.astro_expert_cache.borrow();
        let stats = cache.statistics();
        let retained_counts = cache.retained_expert_counts();
        let complete_bytes = self
            .expert_pager
            .complete_expert_payload_bytes()
            .unwrap_or(self.memory_budget.complete_expert_payload_bytes);
        ExpertResidencyTelemetry {
            total_layer_count: u32::try_from(self.expert_pager.layer_count()).unwrap_or(u32::MAX),
            resident_expert_count: u32::try_from(stats.entry_count).unwrap_or(u32::MAX),
            resident_expert_payload_bytes: stats.resident_payload_byte_count,
            complete_expert_payload_byte_count: complete_bytes,
            expert_capacity: self.config.expert_count(),
            layer_seating: ExpertLayerSeatingCounts::from_retained_counts(&retained_counts),
            dense_layers: None,
        }
    }

    /// Resizes `astro_expert_cache` and updates MLX memory limits in safe order:
    /// evicts and clears `mlx_buffer_cache` BEFORE lowering MLX's active ceiling,
    /// and raises MLX's ceiling BEFORE expanding `astro_expert_cache` and
    /// preloading newly funded layers.
    pub fn resize_mlx_memory_ceiling(
        &mut self,
        requested_ceiling_bytes: u64,
    ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
        let floor_bytes = self.minimum_mlx_memory_ceiling_bytes();
        let plan = self
            .memory_budget
            .resolve_for_limit(requested_ceiling_bytes)
            .map_err(|budget_err| invalid_request_error(budget_err.to_string()))?;
        let requested_limit =
            usize::try_from(requested_ceiling_bytes).map_err(fatal_runtime_error)?;
        let current_limits = self.runtime.memory_limits();
        let next_limits = MlxMemoryLimits::new(
            requested_limit,
            current_limits
                .mlx_buffer_cache_limit_bytes()
                .min(requested_limit),
        )
        .map_err(fatal_runtime_error)?;

        if requested_limit < current_limits.active_memory_limit_bytes() {
            let reclamation = self
                .astro_expert_cache
                .borrow_mut()
                .set_capacity(plan.kept_expert_budget_bytes);
            if reclamation.released_partial_payload_bytes > 0
                || reclamation.released_complete_payload_bytes > 0
            {
                self.runtime
                    .synchronize_gpu_stream_and_clear_mlx_buffer_cache()
                    .map_err(fatal_runtime_error)?;
            }
            self.runtime
                .update_memory_limits(next_limits)
                .map_err(fatal_runtime_error)?;
        } else {
            self.runtime
                .update_memory_limits(next_limits)
                .map_err(fatal_runtime_error)?;
            self.astro_expert_cache
                .borrow_mut()
                .set_capacity(plan.kept_expert_budget_bytes);
            let seated = self
                .preload_funded_complete_layers(self.expert_pager.layer_count())
                .map_err(|preload_err| fatal_engine_error(preload_err.to_string()))?;
            if seated > 0 {
                self.astro_expert_cache
                    .borrow_mut()
                    .forget_disk_loads_made_while_loading();
                let _ = self
                    .runtime
                    .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
            }
        }
        Ok((floor_bytes, next_limits))
    }

    pub fn reclaim_expert_room_for_drafter(&mut self, required_bytes: u64) -> DrafterRoomDecision {
        let current_resident_bytes = self.held_expert_payload_bytes();
        if current_resident_bytes < required_bytes {
            return DrafterRoomDecision::InsufficientRoom {
                free_bytes: current_resident_bytes,
                required_bytes,
            };
        }
        let target_capacity = current_resident_bytes.saturating_sub(required_bytes);
        let reclamation = self
            .astro_expert_cache
            .borrow_mut()
            .set_capacity(target_capacity);
        let _ = self
            .runtime
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        let reclaimed_bytes = reclamation
            .released_partial_payload_bytes
            .saturating_add(reclamation.released_complete_payload_bytes);
        if reclaimed_bytes >= required_bytes || required_bytes == 0 {
            DrafterRoomDecision::RoomSecured
        } else {
            DrafterRoomDecision::InsufficientRoom {
                free_bytes: reclaimed_bytes,
                required_bytes,
            }
        }
    }

    pub fn begin_decode_forward_of_rows(&self, row_count: usize) {
        self.astro_expert_cache
            .borrow_mut()
            .begin_decode_forward_of_rows(row_count);
    }

    pub fn end_decode_forward(&self) {
        self.astro_expert_cache.borrow_mut().end_decode_forward();
    }

    pub fn reclaim_before_prompt_cache_retry(&self, deficit_bytes: usize) {
        let _ = self
            .runtime
            .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        let deficit_u64 = u64::try_from(deficit_bytes).unwrap_or(u64::MAX);
        let current_resident = self.held_expert_payload_bytes();
        if deficit_u64 > 0 && current_resident > 0 {
            let next_capacity = current_resident.saturating_sub(deficit_u64);
            let _ = self
                .astro_expert_cache
                .borrow_mut()
                .set_capacity(next_capacity);
            let _ = self
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
    }
}
