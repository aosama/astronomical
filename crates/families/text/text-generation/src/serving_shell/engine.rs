//! Owner-thread [`HybridTextInferenceExecution`] state, per-request speculative
//! drafting extension, and [`MlxInferenceExecution`] bridge.

use std::collections::VecDeque;
use std::time::Duration;

use engine_core::inference_engine::{
    EngineGenerationStart, InferenceEngineError, LoadProgressReporter, MlxInferenceExecution,
};
use engine_core::speculative_decoding::draft_policy::DenseBlockWidener;
use ipc_protocol::{DraftingSkipReason, PromptProcessingChunkReport, RequestDraftingStatistics};

use super::backend::{HybridEngineSettings, HybridServingBackend};
use super::loaded_model::HybridLoadedModel;
use crate::engine_request::TextEngineRequest;
use crate::generation_loop::engine_construction::TextEngineConstruction;
use crate::generation_loop::execution_core::{TextExecutionCore, TextExecutionCoreOwner};
use crate::request::TextInferenceRequest;
use crate::speculative::context_copy_proposer::ContextCopyProposer;
use crate::speculative::draft_round_payoff::DraftRoundPayoff;
use crate::speculative::draft_session::DraftSession;

/// Active per-reply DFlash2 + context-copy drafting state.
pub struct HybridReplyDrafting {
    pub session: DraftSession,
    pub emission_queue: VecDeque<u32>,
    pub payoff: DraftRoundPayoff,
    pub tokens_decided_by_last_step: u32,
    pub last_round_elapsed: Option<Duration>,
    pub context_copy: ContextCopyProposer,
    pub dense_block_widener: DenseBlockWidener,
    pub has_indexed_first_reply_token: bool,
}

impl HybridReplyDrafting {
    #[must_use]
    pub fn undelivered_token_count(&self) -> usize {
        self.emission_queue.len()
    }

    #[must_use]
    pub fn is_cooling_down(&self) -> bool {
        self.payoff.is_cooling_down()
    }
}

/// Request extension stored on [`TextEngineRequest`] for 1-lane hybrid engines.
#[derive(Default)]
pub struct HybridRequestExtension {
    pub drafting: Option<HybridReplyDrafting>,
    pub drafting_skip_reason: Option<DraftingSkipReason>,
    pub drafting_statistics: RequestDraftingStatistics,
}

pub type HybridExecutionCore<B> = TextExecutionCore<
    HybridLoadedModel<B>,
    HybridRequestExtension,
    <B as HybridServingBackend>::Artifact,
>;

pub type HybridEngineRequest = TextEngineRequest<HybridRequestExtension>;

/// Full `TextExecutionCore`-backed owner-thread inference execution shared by
/// `qwen35-dense`, `prism-ternary`, and `qwen35-moe`.
pub struct HybridTextInferenceExecution<B: HybridServingBackend> {
    pub core: HybridExecutionCore<B>,
    pub backend: B,
    pub prompt_chunk_report: Option<PromptProcessingChunkReport>,
}

impl<B: HybridServingBackend> TextExecutionCoreOwner for HybridTextInferenceExecution<B> {
    type Artifact = B::Artifact;
    type Model = HybridLoadedModel<B>;
    type RequestExtension = HybridRequestExtension;

    fn execution_core(&self) -> &HybridExecutionCore<B> {
        &self.core
    }

    fn execution_core_mut(&mut self) -> &mut HybridExecutionCore<B> {
        &mut self.core
    }
}

impl<B: HybridServingBackend> TextEngineConstruction for HybridTextInferenceExecution<B> {
    type EngineSettings = HybridEngineSettings<B>;

    fn new_on_owner_thread(
        core: HybridExecutionCore<B>,
        engine_settings: HybridEngineSettings<B>,
    ) -> Self {
        Self {
            core,
            backend: engine_settings.backend,
            prompt_chunk_report: engine_settings.prompt_chunk_report,
        }
    }
}

impl<B: HybridServingBackend> MlxInferenceExecution for HybridTextInferenceExecution<B> {
    type Request = TextInferenceRequest;

    fn start_generation_with_progress(
        &mut self,
        inference_request: Self::Request,
        progress_reporter: &LoadProgressReporter,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        self.start_generation_with_progress_impl(inference_request, progress_reporter)
    }

    crate::text_shared_inference_execution_methods!(HybridTextInferenceExecution<B>);
}
