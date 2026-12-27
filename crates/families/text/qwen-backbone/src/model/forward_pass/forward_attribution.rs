//! The streaming model's own attributed forward. The prefill forwards both
//! models run are in `qwen3_5_core::model::prefill_forward`.

use crate::qwen3_5_core::model::prefill_forward::Qwen3_5PrefillForward;
use crate::qwen3_5_core::model::target_forward_graph::Qwen3_5ForwardPositions;
use mlx_bridge::MlxArray;

use crate::PerformanceAttribution;
use crate::Qwen3_5MoEPagedExecutionMode;

use crate::InferenceEngineError;
use crate::model::Qwen3_5Model;
use crate::model::{RequestDecoderStateStack, TextExecutionError};
use text_generation::AstroSsdPromptCacheBoundaryCheckpointCollector;
use text_generation::engine_request::{PreparedPlainTokenSampling, SampledPlainToken};

impl Qwen3_5Model {
    pub fn forward_chunk_with_performance_attribution(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_indices = self.token_indices_without_validation(token_ids)?;
        self.forward_resolving_expert_routes(
            &token_indices,
            chunk_forward_positions(token_ids, starting_position_tokens),
            request_decoder_state,
            performance_attribution,
        )
    }

    /// Runs a prompt-tail or single-token chunk forward and evaluates its
    /// sampled token inside the forward's single blocking GPU evaluation.
    pub fn forward_and_sample_chunk_with_performance_attribution(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
        prepared_sampling: &PreparedPlainTokenSampling,
    ) -> Result<SampledPlainToken, InferenceEngineError> {
        let token_indices = self
            .token_indices_without_validation(token_ids)
            .map_err(InferenceEngineError::from)?;
        self.forward_and_sample_resolving_expert_routes(
            &token_indices,
            chunk_forward_positions(token_ids, starting_position_tokens),
            request_decoder_state,
            performance_attribution,
            prepared_sampling,
        )
    }
}

fn chunk_forward_positions(
    token_ids: &[u32],
    starting_position_tokens: u32,
) -> Qwen3_5ForwardPositions<'_> {
    Qwen3_5ForwardPositions {
        token_count: token_ids.len() as i32,
        starting_position_tokens,
        token_position_offsets: None,
        host_token_ids: Some(token_ids),
    }
}

impl Qwen3_5PrefillForward for Qwen3_5Model {
    const PRODUCTION_FORWARD_MODE: Qwen3_5MoEPagedExecutionMode =
        Qwen3_5MoEPagedExecutionMode::ProductionDefault;

    /// Evaluates the decoder state and resolves the expert routes the
    /// forward deferred.
    fn evaluate_prefill_decoder_state(
        &self,
        request_decoder_state: &RequestDecoderStateStack,
        boundary_checkpoint_collector: Option<&AstroSsdPromptCacheBoundaryCheckpointCollector>,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<(), TextExecutionError> {
        self.evaluate_decoder_state_for_paged_route_resolution(
            request_decoder_state,
            boundary_checkpoint_collector,
            performance_attribution,
        )
    }
}
