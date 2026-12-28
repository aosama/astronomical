//! Post-load reconciliation of startup engine placement and prompt chunk size
//! against the live memory governor (issue #2679).

use crate::InferenceEngineError;
use crate::qwen3_5_text::model::Qwen3_5Model;

use super::engine_construction::StartupPromptChunkPolicy;
use super::engine_state::Qwen3_5EngineState;

impl Qwen3_5EngineState {
    /// Reconciles startup placement and prompt chunk size against the live
    /// memory governor's own accounts once working buffers, optional
    /// accelerators, and macOS wired reserve have been measured (issue #2679).
    pub(super) fn reconcile_startup_placement_and_prompt_chunk(
        &mut self,
        model: &mut Qwen3_5Model,
    ) -> Result<(), InferenceEngineError> {
        let Some(policy) = self.startup_prompt_chunk_policy else {
            return Ok(());
        };
        let probed_span_token_count =
            model
                .probed_prompt_layer_span_token_count()
                .unwrap_or_else(|| {
                    u32::try_from(
                        self.core
                            .prompt_processing_chunk_sizer
                            .maximum_prompt_processing_chunk_size_tokens(),
                    )
                    .unwrap_or(u32::MAX)
                });
        let Some(governor_placement) = model.startup_engine_placement(probed_span_token_count)
        else {
            return Ok(());
        };
        let (settled_placement, settled_prompt_chunk) = reconcile_chunk_for_governor_placement(
            governor_placement,
            policy,
            &self.core.chunking,
            crate::chat_family_construction::this_macs_prompt_chunk_gpu(),
        );
        self.apply_reconciled_startup_placement(
            model,
            settled_placement,
            settled_prompt_chunk,
            probed_span_token_count,
        )
    }

    fn apply_reconciled_startup_placement(
        &mut self,
        model: &mut Qwen3_5Model,
        settled_placement: crate::EnginePlacement,
        settled_prompt_chunk: crate::chat_family_construction::SettledPromptChunk,
        probed_span_token_count: u32,
    ) -> Result<(), InferenceEngineError> {
        let settled_chunk_tokens = settled_prompt_chunk.report.chunk_tokens;
        let updated_sizer =
            crate::PromptProcessingChunkSizer::for_chunk_size_tokens(settled_chunk_tokens)
                .map_err(|sizer_error| {
                    crate::qwen3_5_text::inference_execution::fatal_engine_error(
                        sizer_error.to_string(),
                    )
                })?;
        self.settled_engine_placement = Some(settled_placement);
        self.prompt_processing_chunk_report = Some(settled_prompt_chunk.report);
        self.core.chunking = settled_prompt_chunk.chunking;
        self.core.prompt_processing_chunk_sizer = updated_sizer;
        tracing::info!(
            engine_placement = settled_placement.log_label(),
            chunk_tokens = settled_chunk_tokens,
            reason = ?settled_prompt_chunk.report.reason,
            probed_span_token_count,
            "reconciled startup placement and prompt chunk from memory governor"
        );
        if settled_chunk_tokens != probed_span_token_count {
            self.reprobe_working_buffers_at_settled_chunk(model)?;
        }
        Ok(())
    }

    fn reprobe_working_buffers_at_settled_chunk(
        &self,
        model: &mut Qwen3_5Model,
    ) -> Result<(), InferenceEngineError> {
        let probe_shape = self.layer_probe_shape();
        if model.expert_pager.is_some() {
            model.probe_expert_layer_mlx_working_buffers(probe_shape);
        } else {
            model
                .probe_dense_layers(probe_shape, None)
                .map_err(InferenceEngineError::from)?;
        }
        model.open_memory_governor();
        model
            .bound_mlx_buffer_cache_to_measured_working_buffers()
            .map_err(text_generation::engine_errors::fatal_runtime_error)?;
        Ok(())
    }

    /// Evaluates `MemoryLedger`-governed parallel slot admission (`1..=8`) from
    /// the model's open `MemoryGovernor` and resizes the retained turn session
    /// pool accordingly (#3093).
    pub(in crate::qwen3_5_text::inference_execution) fn reconcile_parallel_slot_budget(
        &mut self,
        model: &Qwen3_5Model,
    ) {
        let context_bytes_per_token =
            u64::try_from(self.core.context_memory_reservation_bytes_per_token).unwrap_or(u64::MAX);
        let per_slot_decoder_state_bytes =
            memory_policy::parallel_slots::estimate_per_slot_decoder_state_bytes(
                context_bytes_per_token,
                memory_policy::parallel_slots::DEFAULT_SECONDARY_SLOT_CONTEXT_TOKENS,
            );
        let Some(decision) = model.evaluate_parallel_slot_budget(
            self.core.requested_parallel_slots,
            per_slot_decoder_state_bytes,
        ) else {
            return;
        };
        let evicted_retained = self.core.set_parallel_slot_budget(
            decision.admitted_slots,
            decision.requested_slots,
            decision.clamp_reason.clone(),
        );
        if evicted_retained {
            let _ = model
                .runtime()
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
            model.set_retained_idle_context_bytes(
                self.core
                    .retained_live_turn_sessions
                    .total_retained_payload_bytes(),
            );
            model.govern_settle_context_bytes(self.core.total_context_payload_bytes());
        }
        tracing::info!(
            admitted_slots = decision.admitted_slots,
            requested_slots = ?decision.requested_slots,
            clamped = decision.clamped,
            clamp_reason = ?decision.clamp_reason,
            per_slot_decoder_state_bytes = decision.per_slot_decoder_state_bytes,
            "reconciled parallel slot budget from memory governor"
        );
    }

    /// Re-evaluates `MemoryLedger`-governed parallel slot admission against the
    /// currently loaded model (used after live MLX memory-ceiling changes).
    pub(in crate::qwen3_5_text::inference_execution) fn reconcile_parallel_slot_budget_for_loaded_model(
        &mut self,
    ) {
        let Some(model) = self.core.model.take() else {
            return;
        };
        self.reconcile_parallel_slot_budget(&model);
        self.core.model = Some(model);
    }
}

/// Pure reconciliation step: turns the memory governor's `EnginePlacement`
/// into the final startup placement and settled prompt chunk.
fn reconcile_chunk_for_governor_placement(
    governor_placement: crate::EnginePlacement,
    policy: StartupPromptChunkPolicy,
    current_chunking: &ipc_protocol::WorkerChunkingConfiguration,
    gpu: text_generation::generation_loop::prompt_processing_chunk_choice::PromptChunkGpu,
) -> (
    crate::EnginePlacement,
    crate::chat_family_construction::SettledPromptChunk,
) {
    let (engine_start, settled_placement) = crate::chat_family_construction::engine_start_choice(
        governor_placement,
        policy.architecture.keeps_the_streaming_chunk_size,
        policy.architecture.has_routed_experts,
    );
    let raw_chunking = ipc_protocol::WorkerChunkingConfiguration {
        prompt_processing_chunk_size_tokens: policy.configured_in_memory_chunk_tokens,
        ..current_chunking.clone()
    };
    let settled_prompt_chunk =
        crate::chat_family_construction::settle_prompt_chunk(raw_chunking, engine_start, gpu);
    (settled_placement, settled_prompt_chunk)
}

#[cfg(test)]
mod tests {
    use ipc_protocol::PromptProcessingChunkReason;
    use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
    use text_generation::generation_loop::prompt_processing_chunk_choice::PromptChunkGpu;

    use super::reconcile_chunk_for_governor_placement;
    use crate::EnginePlacement;
    use crate::chat_family_construction::ModelChunkArchitecture;
    use crate::qwen3_5_text::inference_execution::loading::engine_construction::StartupPromptChunkPolicy;

    fn expert_policy(configured_in_memory_chunk_tokens: Option<u32>) -> StartupPromptChunkPolicy {
        StartupPromptChunkPolicy {
            configured_in_memory_chunk_tokens,
            architecture: ModelChunkArchitecture {
                keeps_the_streaming_chunk_size: false,
                has_routed_experts: true,
            },
        }
    }

    #[test]
    fn should_switch_chunk_to_ssd_streaming_when_governor_reports_does_not_fit() {
        let current_chunking = worker_chunking_with_prompt_chunks(Some(2_048), 4_096);
        let does_not_fit = EnginePlacement::CompleteResidencyDoesNotFit {
            shortfall_bytes: 512 * 1024 * 1024,
        };
        let (settled_placement, settled_chunk) = reconcile_chunk_for_governor_placement(
            does_not_fit,
            expert_policy(None),
            &current_chunking,
            PromptChunkGpu::OlderThanM5,
        );
        assert_eq!(settled_placement, does_not_fit);
        assert_eq!(
            settled_chunk.report.reason,
            PromptProcessingChunkReason::SsdStreaming
        );
        assert_eq!(settled_chunk.report.chunk_tokens, 4_096);
    }

    #[test]
    fn should_preserve_in_memory_chunk_when_governor_reports_complete_residency_fits() {
        let current_chunking = worker_chunking_with_prompt_chunks(Some(1_024), 4_096);
        let (settled_placement, settled_chunk) = reconcile_chunk_for_governor_placement(
            EnginePlacement::CompleteResidencyFits,
            expert_policy(Some(1_024)),
            &current_chunking,
            PromptChunkGpu::M5OrNewer,
        );
        assert_eq!(settled_placement, EnginePlacement::CompleteResidencyFits);
        assert_eq!(
            settled_chunk.report.reason,
            PromptProcessingChunkReason::Configured
        );
        assert_eq!(settled_chunk.report.chunk_tokens, 1_024);
    }
}
