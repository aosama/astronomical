//! The loaded model as the generation loop sees it.
//!
//! The arithmetic is the network's and the memory arithmetic is the
//! budget's. This type joins them to the MLX runtime and answers the
//! loop's questions about the model.

use engine_core::memory::MemoryReserveSnapshot;
use engine_core::{AstroDecoderStateCacheLayout, InferenceEngineError};
use ipc_protocol::{ExpertLayerSeatingCounts, ExpertMemoryMode};
use memory_policy::ledger::LedgerReading;
use memory_policy::telemetry::{ExpertResidencyTelemetry, MlxActiveMemoryBreakdown};
use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs};
use model_primitives::PerformanceAttribution;
use runtime_integration::{MlxMemoryLimits, MlxMemorySnapshot, MlxRuntime, MlxRuntimeError};
use text_generation::RequestDecoderStateStack;
use text_generation::engine_errors::{fatal_runtime_error, invalid_request_error};
use text_generation::execution_error::TextExecutionError;
use text_generation::model::TextServingModel;
use text_generation::model::memory_breakdown::TextModelMemoryOwnership;
use text_generation::model::text_model::TextModel;

use super::engine::Inkling2EngineRequest;
use super::memory_budget::{RequestMemoryCost, ResidentMemoryBudget};
use crate::network::{GraphEvaluation, LanguageModel};
use crate::plan::ForwardPlan;
use crate::request_memory::Inkling2RequestMemory;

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
    compiled_elementwise_graphs: MlxCompiledElementwiseGraphs,
    memory_budget: ResidentMemoryBudget,
    /// The shell's per-layer decoder state, which this family leaves
    /// empty: its memory rides as the request's family state.
    shell_layer_layout: AstroDecoderStateCacheLayout,
}

impl Inkling2LoadedModel {
    /// `prompt_chunk_tokens` is the largest chunk a prompt is read in.
    pub(super) fn new(
        runtime: MlxRuntime,
        model: LanguageModel,
        prompt_chunk_tokens: usize,
    ) -> Result<Self, InferenceEngineError> {
        let expert_bytes = model.expert_payload_bytes();
        let description = model.description();
        Ok(Self {
            compiled_elementwise_graphs: MlxCompiledElementwiseGraphs::new()
                .map_err(fatal_runtime_error)?,
            memory_budget: ResidentMemoryBudget {
                expert_bytes,
                other_weight_bytes: model.payload_bytes().saturating_sub(expert_bytes),
                request_cost: RequestMemoryCost::of(
                    description,
                    &ForwardPlan::for_pack(description),
                ),
                prompt_chunk_tokens: prompt_chunk_tokens as u64,
            },
            shell_layer_layout: AstroDecoderStateCacheLayout::new(Vec::new())
                .map_err(fatal_runtime_error)?,
            runtime,
            model,
        })
    }

    pub(super) fn memory_budget(&self) -> ResidentMemoryBudget {
        self.memory_budget
    }

    /// Reads every weight into memory.
    pub(super) fn materialize_weights(&self) -> Result<(), MlxRuntimeError> {
        self.model.materialize(&self.runtime)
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
        self.runtime
            .update_memory_limits(memory_limits)
            .map_err(fatal_runtime_error)?;
        Ok(memory_limits)
    }

    /// Refuses a request whose prompt cannot be read under the limit now
    /// in force.
    pub(super) fn admit_request(
        &self,
        prompt_tokens: usize,
        output_tokens: usize,
    ) -> Result<(), InferenceEngineError> {
        let limit_bytes = self.runtime.memory_limits().active_memory_limit_bytes() as u64;
        self.memory_budget
            .admit_request(prompt_tokens as u64, output_tokens as u64, limit_bytes)
            .map_err(|refusal| invalid_request_error(refusal.to_string()))
    }

    /// Reads `token_ids` on top of what the request remembers and returns
    /// the scores for the token after them, still lazy.
    pub(super) fn next_token_logits(
        &self,
        request: &mut Inkling2EngineRequest,
        token_ids: &[u32],
    ) -> Result<MlxArray, InferenceEngineError> {
        Ok(self.build_forward_chunk_with_performance_attribution(
            token_ids,
            request.next_position_tokens,
            &mut request.request_decoder_state,
            &mut request.performance_attribution,
        )?)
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

    /// The one way tokens reach the network. A chunk of several tokens is
    /// evaluated layer by layer so its many runs are never one graph; a
    /// single token is left whole, which makes a reply token one
    /// evaluation.
    fn forward(
        &self,
        token_ids: &[u32],
        request_decoder_state: &mut RequestDecoderStateStack,
        forward_output: ForwardOutput,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<Option<MlxArray>, TextExecutionError> {
        let mut signed_token_ids = Vec::with_capacity(token_ids.len());
        for token_id in token_ids {
            signed_token_ids.push(i32::try_from(*token_id).map_err(|_| {
                TextExecutionError::InvalidTensor {
                    tensor_name: "token ids".to_owned(),
                    description: "a token id exceeds the range MLX indexes",
                }
            })?);
        }
        let graph_evaluation = if token_ids.len() > 1 {
            GraphEvaluation::AfterEachLayer
        } else {
            GraphEvaluation::Deferred
        };
        let embeddings = self.model.embed_tokens(&self.runtime, &signed_token_ids)?;
        let output_rows = self.model.forward_chunk(
            &self.runtime,
            &embeddings,
            Inkling2RequestMemory::of_request(request_decoder_state)?,
            graph_evaluation,
            performance_attribution,
        )?;
        if forward_output == ForwardOutput::Nothing {
            return Ok(None);
        }
        let token_count = output_rows.shape()[1];
        let hidden_size = output_rows.shape()[2];
        let last_row = self.runtime.slice(
            &output_rows,
            &[0, token_count - 1, 0],
            &[1, token_count, hidden_size],
            &[1, 1, 1],
        )?;
        Ok(Some(self.model.scored_logits(&self.runtime, &last_row)?))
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

    fn select_highest_logit_token(
        &self,
        final_position_logits: &MlxArray,
    ) -> Result<MlxArray, TextExecutionError> {
        Ok(self.runtime.argmax_axis(final_position_logits, -1)?)
    }

    fn vision_tower_resident_payload_bytes(&self) -> u64 {
        0
    }

    fn compiled_elementwise_graphs(&self) -> &MlxCompiledElementwiseGraphs {
        &self.compiled_elementwise_graphs
    }

    fn release_vision_tower_after_image_request(&mut self) {}
}

impl TextModelMemoryOwnership for Inkling2LoadedModel {
    fn mlx_active_memory_ceiling_bytes(&self) -> u64 {
        u64::try_from(self.runtime.memory_limits().active_memory_limit_bytes()).unwrap_or(u64::MAX)
    }

    fn held_expert_payload_bytes(&self) -> u64 {
        self.memory_budget.expert_bytes
    }

    fn held_model_core_payload_bytes(&self) -> u64 {
        self.memory_budget.other_weight_bytes
    }

    /// No memory governor runs while every weight is kept in memory.
    fn governed_memory_reserve_snapshot(&self) -> Option<MemoryReserveSnapshot> {
        None
    }
}

impl TextModel for Inkling2LoadedModel {
    fn observed_expert_memory_mode(&self) -> ExpertMemoryMode {
        ExpertMemoryMode::Resident
    }

    fn expert_memory_mode(&self) -> ExpertMemoryMode {
        ExpertMemoryMode::Resident
    }

    fn expert_residency_telemetry_for_breakdown(
        &self,
        _active_memory_breakdown: &MlxActiveMemoryBreakdown,
    ) -> ExpertResidencyTelemetry {
        let layer_count = self.model.description().layers.len();
        let experts_per_layer = self.model.experts_per_layer();
        ExpertResidencyTelemetry {
            total_layer_count: u32::try_from(layer_count).unwrap_or(u32::MAX),
            resident_expert_count: u32::try_from(layer_count)
                .unwrap_or(u32::MAX)
                .saturating_mul(experts_per_layer),
            resident_expert_payload_bytes: self.memory_budget.expert_bytes,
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
