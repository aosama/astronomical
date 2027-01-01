//! Loaded model wrapper joining a family's [`HybridServingBackend::Model`]
//! with [`TextServingModel`], [`TextModelMemoryOwnership`], [`TextModel`],
//! [`SpeculativeDraftRuntime`], and online [`DraftPolicy`] state.

use std::cell::RefCell;

use engine_core::inference_engine::InferenceEngineError;
use engine_core::memory::MemoryReserveSnapshot;
use engine_core::speculative_decoding::draft_policy::DraftPolicy;
use engine_core::{AstroDecoderStateCacheLayout, ExpertResidencyTelemetry};
use ipc_protocol::{DraftModelStatus, DraftingSkipReason, ExpertMemoryMode};
use memory_policy::ledger::LedgerReading;
use memory_policy::telemetry::MlxActiveMemoryBreakdown;
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemorySnapshot, MlxRuntime};

use super::backend::HybridServingBackend;
use super::draft_cost_ledger::HybridDraftRoundCostLedger;
use super::engine::HybridEngineRequest;
use crate::decoder_state::RequestDecoderStateStack;
use crate::engine_errors::fatal_runtime_error;
use crate::execution_error::TextExecutionError;
use crate::family_execution_policy::FamilyExecutionPolicy;
use crate::layers::hybrid_model::{
    HybridLayerForwardModel, collect_hybrid_generation_evaluation_arrays, embed_hybrid_tokens,
    forward_hybrid_serving_stretch, prefill_hybrid_chunk_state_only,
};
use crate::model::TextServingModel;
use crate::model::memory_breakdown::TextModelMemoryOwnership;
use crate::model::text_model::TextModel;
use crate::speculative::draft_policy_runtime::{max_verify_rows_for_target, target_cost_profile};
use crate::speculative::engine_draft_runtime::SpeculativeDraftRuntime;

/// Loaded model owner stored inside [`crate::generation_loop::execution_core::TextExecutionCore`].
pub struct HybridLoadedModel<B: HybridServingBackend> {
    pub model: B::Model,
    pub policy: FamilyExecutionPolicy,
    pub artifact_payload_bytes: u64,
    pub tokenizer_json_bytes: Option<Vec<u8>>,
    pub draft_runtime: Option<SpeculativeDraftRuntime>,
    pub draft_model_status: DraftModelStatus,
    pub draft_load_skip_reason: Option<DraftingSkipReason>,
    pub draft_cost_ledger: HybridDraftRoundCostLedger,
    pub draft_policy: RefCell<Option<DraftPolicy>>,
}

impl<B: HybridServingBackend> HybridLoadedModel<B> {
    #[must_use]
    pub fn new(
        model: B::Model,
        policy: FamilyExecutionPolicy,
        artifact_payload_bytes: u64,
        tokenizer_json_bytes: Option<Vec<u8>>,
    ) -> Self {
        Self {
            model,
            policy,
            artifact_payload_bytes,
            tokenizer_json_bytes,
            draft_runtime: None,
            draft_model_status: DraftModelStatus::None,
            draft_load_skip_reason: None,
            draft_cost_ledger: HybridDraftRoundCostLedger::new(),
            draft_policy: RefCell::new(None),
        }
    }

    #[must_use]
    pub fn is_streamed_moe(&self) -> bool {
        B::expert_count(&self.model) > 0
            && B::expert_memory_mode(&self.model) != ExpertMemoryMode::Resident
    }

    /// Lazily initializes or re-targets `DraftPolicy` when expert residency
    /// changes between resident and streamed MoE modes.
    pub fn ensure_draft_policy(&self) {
        let expert_count = B::expert_count(&self.model);
        let desired_profile = target_cost_profile(expert_count, self.is_streamed_moe());
        let node_budget = self
            .draft_runtime
            .as_ref()
            .map(|draft_rt| draft_rt.tree_options.node_budget);
        let max_verify_rows = max_verify_rows_for_target(node_budget, expert_count);
        let mut policy_slot = self.draft_policy.borrow_mut();
        match policy_slot.as_mut() {
            Some(existing) => existing.update_profile_if_changed(desired_profile),
            None => *policy_slot = Some(DraftPolicy::new(desired_profile, max_verify_rows)),
        }
    }

    /// Embeds `stretch_token_ids` and splices any pending multimodal visual
    /// rows into `<|image_pad|>` slots, dropping `active_request.visual_embeddings`
    /// as soon as the final visual row is consumed.
    pub fn embed_stretch_with_optional_visuals(
        &self,
        active_request: &mut HybridEngineRequest,
        stretch_token_ids: &[u32],
    ) -> Result<MlxArray, TextExecutionError> {
        let text_embeddings = embed_hybrid_tokens(&self.model, stretch_token_ids)?;
        let Some(visual_rows) = active_request.visual_embeddings.as_ref() else {
            return Ok(text_embeddings);
        };
        let total_visual_rows =
            usize::try_from(visual_rows.shape().first().copied().unwrap_or(0)).unwrap_or(0);
        let (spliced_embeddings, consumed_in_chunk) = B::inject_visual_embeddings(
            self.model.runtime(),
            &text_embeddings,
            stretch_token_ids,
            visual_rows,
            active_request.consumed_visual_embedding_count,
            active_request.image_pad_token_id,
        )?;
        active_request.consumed_visual_embedding_count = active_request
            .consumed_visual_embedding_count
            .saturating_add(consumed_in_chunk);
        if active_request.consumed_visual_embedding_count >= total_visual_rows {
            active_request.visual_embeddings = None;
        }
        Ok(spliced_embeddings)
    }
}

impl<B: HybridServingBackend> TextServingModel for HybridLoadedModel<B> {
    fn runtime(&self) -> &MlxRuntime {
        self.model.runtime()
    }

    fn vocabulary_size(&self) -> u32 {
        u32::try_from(self.model.hybrid_config().vocabulary_size).unwrap_or(0)
    }

    fn maximum_position_count(&self) -> u32 {
        self.model.hybrid_config().max_context_tokens
    }

    fn astro_decoder_state_cache_layout(&self) -> &AstroDecoderStateCacheLayout {
        B::astro_decoder_state_cache_layout(&self.model)
    }

    fn select_highest_logit_token(
        &self,
        final_position_logits: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(self
            .model
            .runtime()
            .argmax_axis(final_position_logits, -1)?)
    }

    fn vision_tower_resident_payload_bytes(&self) -> u64 {
        B::vision_tower_resident_payload_bytes(&self.model)
    }

    fn compiled_elementwise_graphs(&self) -> &MlxCompiledElementwiseGraphs {
        &self.model.hybrid_kernels().compiled_elementwise_graphs
    }

    fn release_vision_tower_after_image_request(&mut self) {
        B::release_vision_tower_after_image_request(&mut self.model);
    }
}

impl<B: HybridServingBackend> TextModelMemoryOwnership for HybridLoadedModel<B> {
    fn mlx_active_memory_ceiling_bytes(&self) -> u64 {
        u64::try_from(
            self.model
                .runtime()
                .memory_limits()
                .active_memory_limit_bytes(),
        )
        .unwrap_or(u64::MAX)
    }

    fn held_expert_payload_bytes(&self) -> u64 {
        B::held_expert_payload_bytes(&self.model)
    }

    fn held_model_core_payload_bytes(&self) -> u64 {
        B::held_model_core_payload_bytes(&self.model, self.artifact_payload_bytes)
    }

    fn governed_memory_reserve_snapshot(&self) -> Option<MemoryReserveSnapshot> {
        None
    }
}

impl<B: HybridServingBackend> TextModel for HybridLoadedModel<B> {
    fn observed_expert_memory_mode(&self) -> ExpertMemoryMode {
        B::expert_memory_mode(&self.model)
    }

    fn expert_memory_mode(&self) -> ExpertMemoryMode {
        B::expert_memory_mode(&self.model)
    }

    fn expert_residency_telemetry_for_breakdown(
        &self,
        _active_memory_breakdown: &MlxActiveMemoryBreakdown,
    ) -> ExpertResidencyTelemetry {
        B::expert_residency_telemetry(&self.model)
    }

    fn latest_memory_ledger_reading(&self) -> Option<LedgerReading> {
        None
    }

    fn memory_snapshot_for_telemetry(&self) -> Result<MlxMemorySnapshot, InferenceEngineError> {
        self.model
            .runtime()
            .memory_snapshot()
            .map_err(fatal_runtime_error)
    }

    fn minimum_mlx_memory_ceiling_bytes(&self) -> Result<u64, InferenceEngineError> {
        Ok(B::minimum_mlx_memory_ceiling_bytes(
            &self.model,
            self.artifact_payload_bytes,
        ))
    }

    fn resident_model_payload_byte_count(&self) -> u64 {
        B::held_model_core_payload_bytes(&self.model, self.artifact_payload_bytes)
            .saturating_add(B::held_expert_payload_bytes(&self.model))
    }

    fn prefill_chunk_with_performance_attribution(
        &self,
        tokens: &[u32],
        start_pos: u32,
        state: &mut RequestDecoderStateStack,
        attr: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        prefill_hybrid_chunk_state_only(&self.model, tokens, start_pos, state, None, None, attr)
            .map(|_| ())
    }

    fn build_forward_chunk_with_performance_attribution(
        &self,
        tokens: &[u32],
        start_pos: u32,
        state: &mut RequestDecoderStateStack,
        attr: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let emb = embed_hybrid_tokens(&self.model, tokens)?;
        let out = forward_hybrid_serving_stretch(
            &self.model,
            emb,
            tokens.len(),
            start_pos,
            state,
            None,
            None,
            true,
            attr,
        )?;
        out.final_logits.ok_or(TextExecutionError::InvalidInput {
            description: "hybrid forward requested logits but returned none",
        })
    }

    fn async_evaluate_generation(
        &self,
        tok: &MlxArray,
        state: &RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        let roots = collect_hybrid_generation_evaluation_arrays(tok, state);
        Ok(self.model.runtime().async_eval_arrays(&roots)?)
    }
}
