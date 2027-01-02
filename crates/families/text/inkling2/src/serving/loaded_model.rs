//! The loaded model as the generation loop sees it.
//!
//! The arithmetic is the network's and the memory arithmetic is the
//! budget's. This type joins them to the MLX runtime and answers the
//! loop's questions about the model.

use std::cell::RefCell;

use engine_core::memory::MemoryReserveSnapshot;
use engine_core::speculative_decoding::draft_policy::DraftPolicy;
use engine_core::{AstroDecoderStateCacheLayout, InferenceEngineError};
use ipc_protocol::{
    DraftModelStatus, DraftingSkipReason, ExpertLayerSeatingCounts, ExpertMemoryMode,
};
use memory_policy::ledger::LedgerReading;
use memory_policy::telemetry::{ExpertResidencyTelemetry, MlxActiveMemoryBreakdown};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxMemorySnapshot, MlxRuntime, MlxRuntimeError};
use text_generation::engine_errors::{fatal_runtime_error, invalid_request_error};
use text_generation::execution_error::TextExecutionError;
use text_generation::model::TextServingModel;
use text_generation::model::memory_breakdown::TextModelMemoryOwnership;
use text_generation::model::text_model::TextModel;
use text_generation::serving_shell::draft_cost_ledger::HybridDraftRoundCostLedger;
use text_generation::speculative::draft_round_target::DrafterRoomDecision;
use text_generation::speculative::engine_draft_runtime::SpeculativeDraftRuntime;
use text_generation::speculative::speculative_decode_driver::SpeculativeDecodeModel;
use text_generation::{RequestDecoderStateStack, TextInferenceRequest};

use super::engine::Inkling2EngineRequest;
use super::memory_budget::{
    ExpertHolding, PictureMemoryCost, RequestMemoryCost, ResidentMemoryBudget,
};
use super::picture_tower::{PictureTower, SavedPictureRows};
use crate::network::{GraphEvaluation, LanguageModel};
use crate::plan::ForwardPlan;
use crate::request_memory::{Inkling2RequestMemory, persistence_layout};
use crate::vision::{PictureRowCursor, with_picture_rows};

/// What a forward should hand back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ForwardOutput {
    /// Nothing: a prompt chunk that is not the prompt's last.
    Nothing,
    /// The scores for the token after the last one read.
    NextTokenLogits,
}

pub struct Inkling2LoadedModel {
    runtime: MlxRuntime,
    model: LanguageModel,
    /// The vision tower, when the pack has one.
    picture_tower: Option<PictureTower>,
    compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
    memory_budget: ResidentMemoryBudget,
    /// The shell's per-layer decoder state, which this family leaves
    /// empty: its memory rides as the request's family state.
    shell_layer_layout: AstroDecoderStateCacheLayout,
    /// What that family state saves in the `astro_ssd_prompt_cache`: one
    /// entry per memory slot of the forward plan.
    persistence_layout: AstroDecoderStateCacheLayout,
    /// Hosted DFlash2 speculative drafter, when one pairs and fits under the limit.
    draft_runtime: Option<SpeculativeDraftRuntime>,
    draft_model_status: DraftModelStatus,
    draft_load_skip_reason: Option<DraftingSkipReason>,
    draft_cost_ledger: HybridDraftRoundCostLedger,
    draft_policy: RefCell<Option<DraftPolicy>>,
}

impl Inkling2LoadedModel {
    /// `prompt_chunk_tokens` is the largest chunk a prompt is read in.
    /// The budget of `model` with every expert in memory.
    pub(super) fn in_memory_budget(
        model: &LanguageModel,
        picture_tower: Option<&PictureTower>,
        prompt_chunk_tokens: usize,
    ) -> ResidentMemoryBudget {
        let description = model.description();
        ResidentMemoryBudget {
            expert_bytes: model.expert_payload_bytes(),
            expert_holding: ExpertHolding::AllInMemory,
            other_weight_bytes: model.other_weight_payload_bytes(),
            request_cost: RequestMemoryCost::of(description, &ForwardPlan::for_pack(description)),
            prompt_chunk_tokens: prompt_chunk_tokens as u64,
            picture_cost: match picture_tower {
                Some(picture_tower) => PictureMemoryCost::of_with_ane_limit(
                    description,
                    picture_tower.payload_bytes(),
                    picture_tower.ane_max_patch_count(),
                ),
                None => None,
            },
        }
    }

    /// `memory_budget` is the budget `model` was assembled under.
    pub(super) fn new(
        runtime: MlxRuntime,
        model: LanguageModel,
        picture_tower: Option<PictureTower>,
        memory_budget: ResidentMemoryBudget,
        whole_context_growth_tokens: i32,
    ) -> Result<Self, InferenceEngineError> {
        let description = model.description();
        Ok(Self {
            compiled_elementwise_graphs: MlxCompiledElementwiseGraphs::new()
                .map_err(fatal_runtime_error)?,
            memory_budget,
            shell_layer_layout: AstroDecoderStateCacheLayout::new(Vec::new())
                .map_err(fatal_runtime_error)?,
            persistence_layout: persistence_layout(
                &ForwardPlan::for_pack(description),
                description,
                usize::try_from(whole_context_growth_tokens).map_err(fatal_runtime_error)?,
            )
            .map_err(fatal_runtime_error)?,
            runtime,
            model,
            picture_tower,
            draft_runtime: None,
            draft_model_status: DraftModelStatus::None,
            draft_load_skip_reason: None,
            draft_cost_ledger: HybridDraftRoundCostLedger::new(),
            draft_policy: RefCell::new(None),
        })
    }

    pub(super) fn language_model(&self) -> &LanguageModel {
        &self.model
    }

    pub(super) fn draft_runtime(&self) -> Option<&SpeculativeDraftRuntime> {
        self.draft_runtime.as_ref()
    }

    pub(super) fn draft_model_status(&self) -> &DraftModelStatus {
        &self.draft_model_status
    }

    pub(super) fn neural_engine_vision_status(
        &self,
    ) -> Option<ipc_protocol::NeuralEngineVisionStatus> {
        self.picture_tower
            .as_ref()
            .and_then(PictureTower::neural_engine_vision_status)
    }

    pub(super) fn poll_changed_neural_engine_vision_status(
        &mut self,
    ) -> Option<ipc_protocol::NeuralEngineVisionStatus> {
        self.picture_tower
            .as_mut()
            .and_then(PictureTower::poll_changed_neural_engine_vision_status)
    }

    pub(super) fn draft_load_skip_reason(&self) -> Option<DraftingSkipReason> {
        self.draft_load_skip_reason
    }

    pub(super) fn draft_cost_ledger(&self) -> &HybridDraftRoundCostLedger {
        &self.draft_cost_ledger
    }

    pub(super) fn draft_policy(&self) -> &RefCell<Option<DraftPolicy>> {
        &self.draft_policy
    }

    pub(super) fn install_draft_runtime(
        &mut self,
        draft_runtime: Option<SpeculativeDraftRuntime>,
        draft_model_status: DraftModelStatus,
        draft_load_skip_reason: Option<DraftingSkipReason>,
    ) {
        self.draft_runtime = draft_runtime;
        self.draft_model_status = draft_model_status;
        self.draft_load_skip_reason = draft_load_skip_reason;
        self.ensure_draft_policy();
    }

    pub(super) fn is_streamed_moe(&self) -> bool {
        self.model.experts_per_layer() > 0
            && self.expert_memory_mode() != ExpertMemoryMode::Resident
    }

    /// Reclaims streamed-expert cache headroom if needed so a paired DFlash2
    /// drafter can load cleanly under the active memory limit.
    pub(super) fn make_room_for_drafter(&mut self, required_bytes: u64) -> DrafterRoomDecision {
        let limit_bytes = self.runtime.memory_limits().active_memory_limit_bytes() as u64;
        let needed_with_drafter = self
            .memory_budget
            .floor_bytes()
            .saturating_add(required_bytes);
        if self.is_streamed_moe()
            && self
                .hold_experts_beside(needed_with_drafter, limit_bytes)
                .is_ok()
        {
            let _ = self
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
        let Ok(snapshot) = self.runtime.memory_snapshot() else {
            return DrafterRoomDecision::Unsupported;
        };
        let active_bytes = u64::try_from(snapshot.active_memory_bytes()).unwrap_or(0);
        let free_bytes = limit_bytes.saturating_sub(active_bytes);
        if free_bytes >= required_bytes {
            DrafterRoomDecision::RoomSecured
        } else {
            DrafterRoomDecision::InsufficientRoom {
                free_bytes,
                required_bytes,
            }
        }
    }

    pub(super) fn embed_tokens_for_verify(
        &self,
        token_ids: &[u32],
    ) -> Result<MlxArray, TextExecutionError> {
        self.embedded(token_ids, None)
    }

    pub(super) fn memory_budget(&self) -> ResidentMemoryBudget {
        self.memory_budget
    }

    /// Reads every weight held from load on into memory.
    pub(super) fn materialize_weights(&self) -> Result<(), MlxRuntimeError> {
        self.model.materialize(&self.runtime)
    }

    /// When experts stream from the SSD, gives the `astro_expert_cache`
    /// what `limit_bytes` leaves beside `needed_bytes`.
    fn hold_experts_beside(
        &self,
        needed_bytes: u64,
        limit_bytes: u64,
    ) -> Result<(), InferenceEngineError> {
        let Some(held_expert_bytes) = self
            .memory_budget
            .held_expert_bytes_beside(needed_bytes, limit_bytes)
        else {
            return Ok(());
        };
        self.model
            .hold_experts_at_most(&self.runtime, held_expert_bytes)
            .map_err(fatal_runtime_error)
    }

    /// Moves the MLX limit to `requested_limit_bytes` and returns the
    /// limits now in force. A limit under the budget's floor is refused.
    pub(super) fn move_memory_limit(
        &mut self,
        requested_limit_bytes: u64,
    ) -> Result<MlxMemoryLimits, InferenceEngineError> {
        self.memory_budget
            .admit_limit(requested_limit_bytes)
            .map_err(|refusal| invalid_request_error(refusal.to_string()))?;
        let requested_limit =
            usize::try_from(requested_limit_bytes).map_err(fatal_runtime_error)?;
        let memory_limits = MlxMemoryLimits::new(
            requested_limit,
            self.runtime
                .memory_limits()
                .mlx_buffer_cache_limit_bytes()
                .min(requested_limit),
        )
        .map_err(fatal_runtime_error)?;
        // Lowered first, so the experts let go fit under the new limit.
        self.hold_experts_beside(self.memory_budget.floor_bytes(), requested_limit_bytes)?;
        self.runtime
            .update_memory_limits(memory_limits)
            .map_err(fatal_runtime_error)?;
        Ok(memory_limits)
    }

    /// Refuses a request whose prompt cannot be read under the limit now
    /// in force.
    pub(super) fn admit_request(
        &self,
        inference_request: &TextInferenceRequest,
    ) -> Result<(), InferenceEngineError> {
        let limit_bytes = self.runtime.memory_limits().active_memory_limit_bytes() as u64;
        // Reserve only the bounded output working window rather than the full
        // effective ceiling: an unbounded request resolves to u16::MAX or the
        // remaining context window, and charging 65,535 tokens of KV upfront
        // would evict warm experts or refuse short prompts on tight Macs.
        let reserved_output_tokens = engine_core::bounded_output_reservation_token_count(
            usize::from(inference_request.max_output_tokens()),
            inference_request.thinking_budget().map(usize::from),
        ) as u64;
        let needed_bytes = self
            .memory_budget
            .admit_request(
                inference_request.input_token_ids().len() as u64,
                reserved_output_tokens,
                inference_request.processed_visual_images(),
                limit_bytes,
            )
            .map_err(|refusal| invalid_request_error(refusal.to_string()))?;
        // A long conversation or a picture takes room the held experts
        // had; a short one gives it back.
        self.hold_experts_beside(needed_bytes, limit_bytes)
    }

    /// The rows a request's pictures become, one per region, or `None` for
    /// a request without pictures. The tower lets go of its weights once
    /// they are computed.
    pub(super) fn picture_rows_of(
        &mut self,
        inference_request: &TextInferenceRequest,
        saved_picture_rows: Option<SavedPictureRows<'_>>,
    ) -> Result<Option<MlxArray>, InferenceEngineError> {
        let processed_images = inference_request.processed_visual_images();
        if processed_images.is_empty() {
            return Ok(None);
        }
        let picture_tower = self
            .picture_tower
            .as_mut()
            .ok_or_else(|| invalid_request_error("this model does not accept images"))?;
        let mut region_count = 0_usize;
        for processed_image in processed_images {
            region_count += processed_image.image_token_count_after_spatial_merge;
        }
        let image_token_id = inference_request.image_pad_token_id();
        let mut image_token_count = 0_usize;
        for token_id in inference_request.input_token_ids() {
            if Some(*token_id) == image_token_id {
                image_token_count += 1;
            }
        }
        if image_token_count != region_count {
            return Err(invalid_request_error(format!(
                "the prompt has {image_token_count} image tokens for {region_count} picture regions"
            )));
        }
        let picture_rows = picture_tower
            .picture_rows(&self.runtime, processed_images, saved_picture_rows)
            .map_err(fatal_runtime_error)?;
        Ok(Some(picture_rows))
    }

    /// Reads one prompt chunk that is not the prompt's last, putting the
    /// request's picture rows in place of the chunk's image tokens, and
    /// optionally capturing DFlash2 hidden-state taps.
    pub(super) fn read_prompt_chunk_with_taps(
        &self,
        request: &mut Inkling2EngineRequest,
        token_ids: &[u32],
        tap_layer_ids: &[i32],
    ) -> Result<Vec<MlxArray>, InferenceEngineError> {
        let (_, taps) = self.forward_request_chunk_with_taps(
            request,
            token_ids,
            ForwardOutput::Nothing,
            tap_layer_ids,
        )?;
        Ok(taps)
    }

    fn forward_request_chunk_with_taps(
        &self,
        request: &mut Inkling2EngineRequest,
        token_ids: &[u32],
        forward_output: ForwardOutput,
        tap_layer_ids: &[i32],
    ) -> Result<(Option<MlxArray>, Vec<MlxArray>), TextExecutionError> {
        let picture_rows = match &request.visual_embeddings {
            Some(picture_rows) => Some(PictureRowCursor {
                picture_rows,
                used_row_count: &mut request.consumed_visual_embedding_count,
                image_token_id: request.image_pad_token_id,
            }),
            None => None,
        };
        self.forward_with_taps(
            token_ids,
            picture_rows,
            &mut request.request_decoder_state,
            forward_output,
            tap_layer_ids,
            &mut request.performance_attribution,
        )
    }

    /// Reads `token_ids` on top of what the request remembers and returns
    /// the scores for the token after them, still lazy, plus any requested
    /// draft hidden-state taps.
    pub(super) fn next_token_logits_with_taps(
        &self,
        request: &mut Inkling2EngineRequest,
        token_ids: &[u32],
        tap_layer_ids: &[i32],
    ) -> Result<(MlxArray, Vec<MlxArray>), InferenceEngineError> {
        let (logits, taps) = self.forward_request_chunk_with_taps(
            request,
            token_ids,
            ForwardOutput::NextTokenLogits,
            tap_layer_ids,
        )?;
        let logits = logits
            .ok_or_else(|| fatal_runtime_error("a forward asked for logits returned none"))?;
        Ok((logits, taps))
    }

    /// What a new request carries: the shell's stack with this family's
    /// empty memory on it. `whole_context_growth_tokens` is how many tokens
    /// a whole-context key or value slab gains at a time.
    pub(super) fn new_request_decoder_state(
        &self,
        whole_context_growth_tokens: i32,
    ) -> Result<RequestDecoderStateStack, MlxRuntimeError> {
        let mut request_decoder_state =
            RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(
                &self.shell_layer_layout,
            )?;
        request_decoder_state.install_family_state(Box::new(
            self.model
                .empty_request_memory(whole_context_growth_tokens)?,
        ));
        Ok(request_decoder_state)
    }

    /// The chunk's embeddings, with its picture rows in place of its image
    /// tokens when the request has pictures.
    fn embedded(
        &self,
        token_ids: &[u32],
        picture_rows: Option<PictureRowCursor<'_>>,
    ) -> Result<MlxArray, TextExecutionError> {
        let mut signed_token_ids = Vec::with_capacity(token_ids.len());
        for token_id in token_ids {
            signed_token_ids.push(i32::try_from(*token_id).map_err(|_| {
                TextExecutionError::InvalidTensor {
                    tensor_name: "token ids".to_owned(),
                    description: "a token id exceeds the range MLX indexes",
                }
            })?);
        }
        let embeddings = self.model.embed_tokens(&self.runtime, &signed_token_ids)?;
        match picture_rows {
            Some(picture_rows) => Ok(with_picture_rows(
                &self.runtime,
                &embeddings,
                token_ids,
                picture_rows,
            )?),
            None => Ok(embeddings),
        }
    }

    /// The one way tokens reach the network. A chunk of several tokens is
    /// evaluated layer by layer so its many runs are never one graph; a
    /// single token is left whole, which makes a reply token one
    /// evaluation.
    fn forward(
        &self,
        token_ids: &[u32],
        picture_rows: Option<PictureRowCursor<'_>>,
        request_decoder_state: &mut RequestDecoderStateStack,
        forward_output: ForwardOutput,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        Ok(self
            .forward_with_taps(
                token_ids,
                picture_rows,
                request_decoder_state,
                forward_output,
                &[],
                performance_attribution,
            )?
            .0)
    }

    fn forward_with_taps(
        &self,
        token_ids: &[u32],
        picture_rows: Option<PictureRowCursor<'_>>,
        request_decoder_state: &mut RequestDecoderStateStack,
        forward_output: ForwardOutput,
        tap_layer_ids: &[i32],
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(Option<MlxArray>, Vec<MlxArray>), TextExecutionError> {
        let graph_evaluation = if token_ids.len() > 1 {
            GraphEvaluation::AfterEachLayer
        } else {
            GraphEvaluation::Deferred
        };
        let embeddings = self.embedded(token_ids, picture_rows)?;
        let output = self.model.forward_chunk_with_taps(
            &self.runtime,
            &embeddings,
            Inkling2RequestMemory::of_request(request_decoder_state)?,
            graph_evaluation,
            tap_layer_ids,
            performance_attribution,
        )?;
        if forward_output == ForwardOutput::Nothing {
            return Ok((None, output.hidden_state_taps));
        }
        let token_count = output.final_rows.shape()[1];
        let hidden_size = output.final_rows.shape()[2];
        let last_row = self.runtime.slice(
            &output.final_rows,
            &[0, token_count - 1, 0],
            &[1, token_count, hidden_size],
            &[1, 1, 1],
        )?;
        Ok((
            Some(self.model.scored_logits(&self.runtime, &last_row)?),
            output.hidden_state_taps,
        ))
    }
}

impl TextServingModel for Inkling2LoadedModel {
    fn runtime(&self) -> &MlxRuntime {
        &self.runtime
    }

    fn vocabulary_size(&self) -> u32 {
        u32::try_from(self.model.description().scored_vocabulary_size).unwrap_or(0)
    }

    fn maximum_position_count(&self) -> u32 {
        self.model.description().maximum_position_count
    }

    fn astro_decoder_state_cache_layout(&self) -> &AstroDecoderStateCacheLayout {
        &self.shell_layer_layout
    }

    fn astro_ssd_prompt_cache_persistence_layout(&self) -> &AstroDecoderStateCacheLayout {
        &self.persistence_layout
    }

    fn select_highest_logit_token(
        &self,
        final_position_logits: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(self.runtime.argmax_axis(final_position_logits, -1)?)
    }

    fn vision_tower_resident_payload_bytes(&self) -> u64 {
        self.picture_tower
            .as_ref()
            .map_or(0, PictureTower::resident_payload_bytes)
    }

    fn compiled_elementwise_graphs(&self) -> &MlxCompiledElementwiseGraphs {
        &self.compiled_elementwise_graphs
    }

    /// Lets the tower's weights go once a request's pictures are rows, and
    /// hands their buffers back, as the Qwen family does.
    fn release_vision_tower_after_image_request(&mut self) {
        let Some(picture_tower) = self.picture_tower.as_mut() else {
            return;
        };
        // A failed release leaves the weights in memory until the next
        // picture's release; serving goes on either way.
        if let Ok(true) = picture_tower.release_read_weights(&self.runtime) {
            let _ = self
                .runtime
                .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
        }
    }
}

impl TextModelMemoryOwnership for Inkling2LoadedModel {
    fn mlx_active_memory_ceiling_bytes(&self) -> u64 {
        u64::try_from(self.runtime.memory_limits().active_memory_limit_bytes()).unwrap_or(u64::MAX)
    }

    fn held_expert_payload_bytes(&self) -> u64 {
        self.model.held_expert_bytes()
    }

    fn held_model_core_payload_bytes(&self) -> u64 {
        self.memory_budget.other_weight_bytes
    }

    /// No memory governor runs: the budget sizes the `astro_expert_cache`
    /// at each request and whenever the limit moves.
    fn governed_memory_reserve_snapshot(&self) -> Option<MemoryReserveSnapshot> {
        None
    }
}

impl TextModel for Inkling2LoadedModel {
    fn observed_expert_memory_mode(&self) -> ExpertMemoryMode {
        self.expert_memory_mode()
    }

    fn expert_memory_mode(&self) -> ExpertMemoryMode {
        match self.memory_budget.expert_holding {
            ExpertHolding::AllInMemory => ExpertMemoryMode::Resident,
            ExpertHolding::StreamedFromSsd { .. } => ExpertMemoryMode::Hybrid,
        }
    }

    fn expert_residency_telemetry_for_breakdown(
        &self,
        _active_memory_breakdown: &MlxActiveMemoryBreakdown,
    ) -> ExpertResidencyTelemetry {
        let layer_count = self.model.description().layers.len();
        let experts_per_layer = self.model.experts_per_layer();
        let expert_count = u64::try_from(layer_count)
            .unwrap_or(u64::MAX)
            .saturating_mul(u64::from(experts_per_layer));
        let held_expert_bytes = self.model.held_expert_bytes();
        // Counted by bytes: the layers' experts differ in size by format,
        // so this is the share of the pack's expert bytes that is held.
        let held_expert_count = expert_count
            .saturating_mul(held_expert_bytes)
            .checked_div(self.memory_budget.expert_bytes)
            .unwrap_or(0);
        ExpertResidencyTelemetry {
            total_layer_count: u32::try_from(layer_count).unwrap_or(u32::MAX),
            resident_expert_count: u32::try_from(held_expert_count).unwrap_or(u32::MAX),
            resident_expert_payload_bytes: held_expert_bytes,
            complete_expert_payload_byte_count: self.memory_budget.expert_bytes,
            expert_capacity: experts_per_layer,
            layer_seating: ExpertLayerSeatingCounts::default(),
            dense_layers: None,
        }
    }

    fn latest_memory_ledger_reading(&self) -> Option<LedgerReading> {
        None
    }

    fn memory_snapshot_for_telemetry(&self) -> Result<MlxMemorySnapshot, InferenceEngineError> {
        self.runtime.memory_snapshot().map_err(fatal_runtime_error)
    }

    fn minimum_mlx_memory_ceiling_bytes(&self) -> Result<u64, InferenceEngineError> {
        Ok(self.memory_budget.floor_bytes())
    }

    fn resident_model_payload_byte_count(&self) -> u64 {
        self.memory_budget.weight_bytes()
    }

    /// The position argument of the two forwards below is the loop's own
    /// count. The request's memory counts what each layer run has read, and
    /// that is the position used.
    fn prefill_chunk_with_performance_attribution(
        &self,
        token_ids: &[u32],
        _starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        self.forward(
            token_ids,
            None,
            request_decoder_state,
            ForwardOutput::Nothing,
            performance_attribution,
        )?;
        Ok(())
    }

    fn build_forward_chunk_with_performance_attribution(
        &self,
        token_ids: &[u32],
        _starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let next_token_logits = self.forward(
            token_ids,
            None,
            request_decoder_state,
            ForwardOutput::NextTokenLogits,
            performance_attribution,
        )?;
        next_token_logits.ok_or(TextExecutionError::InvalidInput {
            description: "a forward that was asked for logits returned none",
        })
    }

    fn async_evaluate_generation(
        &self,
        generated_token: &MlxArray,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> Result<(), TextExecutionError> {
        // The convolution rows are on no output's path, so they are
        // evaluated with the token or each reply token's update would chain
        // onto the last.
        let mut arrays_to_evaluate = vec![generated_token];
        request_decoder_state.append_family_state_evaluation_arrays(&mut arrays_to_evaluate);
        Ok(self.runtime.async_eval_arrays(&arrays_to_evaluate)?)
    }
}
