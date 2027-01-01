//! Attributed prefill, one-token decode, and graph-building forwards for
//! Qwen3.5. The prefill forwards both models run are in
//! `qwen3_5_core::model::prefill_forward`.

use crate::qwen3_5_core::model::prefill_forward::Qwen3_5PrefillForward;
use crate::qwen3_5_core::model::target_forward_graph::{
    Qwen3_5ForwardPositions, Qwen3_5TargetForwardGraph,
};
use mlx_bridge::{MlxArray, MlxDtype};

use crate::qwen3_5_text::PerformanceAttribution;
use crate::qwen3_5_text::Qwen3_5MoEPagedExecutionMode;

use crate::qwen3_5_text::InferenceEngineError;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::forward_contract;
use crate::qwen3_5_text::model::{RequestDecoderStateStack, TextExecutionError};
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

    pub fn build_forward_chunk_with_performance_attribution(
        &self,
        token_ids: &[u32],
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_indices = self.token_indices_without_validation(token_ids)?;
        self.build_forward_graph_with_host_token_ids(
            &token_indices,
            Some(token_ids),
            token_ids.len() as i32,
            starting_position_tokens,
            request_decoder_state,
            Qwen3_5MoEPagedExecutionMode::ProductionDefault,
            performance_attribution,
        )
    }

    pub fn build_generated_token_forward_with_performance_attribution(
        &self,
        generated_token: &MlxArray,
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        self.build_generated_token_forward_with_host_id_and_performance_attribution(
            generated_token,
            None,
            starting_position_tokens,
            request_decoder_state,
            performance_attribution,
        )
    }

    /// Runs a 1-token decode forward with an optional host-known token ID so
    /// Qwen 4 / Flash-Next skips the GPU-to-host token-ID readback (#3102).
    pub fn build_generated_token_forward_with_host_id_and_performance_attribution(
        &self,
        generated_token: &MlxArray,
        generated_token_id: Option<u32>,
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxArray, TextExecutionError> {
        let token_indices = self.validated_generated_token_indices(
            generated_token,
            starting_position_tokens,
            request_decoder_state,
        )?;
        // The token becomes visible to the request only once its routes are
        // known to have been served from memory or read from storage.
        self.forward_resolving_expert_routes(
            &token_indices,
            single_token_forward_positions(
                generated_token_id.as_ref().map(std::slice::from_ref),
                starting_position_tokens,
            ),
            request_decoder_state,
            performance_attribution,
        )
    }

    /// Runs a 1-token decode forward and evaluates the sampled next token and
    /// stepped PRNG key in the forward's single blocking GPU evaluation
    /// (issue #2570).
    pub fn build_and_sample_generated_token_forward_with_host_id(
        &self,
        generated_token: &MlxArray,
        generated_token_id: Option<u32>,
        starting_position_tokens: u32,
        request_decoder_state: &mut RequestDecoderStateStack,
        performance_attribution: &mut PerformanceAttribution,
        prepared_sampling: &PreparedPlainTokenSampling,
    ) -> Result<SampledPlainToken, InferenceEngineError> {
        let token_indices = self
            .validated_generated_token_indices(
                generated_token,
                starting_position_tokens,
                request_decoder_state,
            )
            .map_err(InferenceEngineError::from)?;
        self.forward_and_sample_resolving_expert_routes(
            &token_indices,
            single_token_forward_positions(
                generated_token_id.as_ref().map(std::slice::from_ref),
                starting_position_tokens,
            ),
            request_decoder_state,
            performance_attribution,
            prepared_sampling,
        )
    }

    fn validated_generated_token_indices(
        &self,
        generated_token: &MlxArray,
        starting_position_tokens: u32,
        request_decoder_state: &RequestDecoderStateStack,
    ) -> Result<MlxArray, TextExecutionError> {
        forward_contract::validate_generated_token_forward(
            generated_token,
            starting_position_tokens,
            request_decoder_state.layer_count(),
            self.config.layer_count() as usize,
            self.config.maximum_position_count(),
        )?;
        Ok(self.runtime.astype(generated_token, MlxDtype::Int32)?)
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

fn single_token_forward_positions(
    host_token_ids: Option<&[u32]>,
    starting_position_tokens: u32,
) -> Qwen3_5ForwardPositions<'_> {
    Qwen3_5ForwardPositions {
        token_count: 1,
        starting_position_tokens,
        token_position_offsets: None,
        host_token_ids,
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
