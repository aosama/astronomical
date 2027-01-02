//! Owner-thread [`HybridTextInferenceExecution`] state, per-request speculative
//! drafting extension, and [`MlxInferenceExecution`] bridge.

use engine_core::inference_engine::{
    EngineGenerationStart, InferenceEngineError, LoadProgressReporter, MlxInferenceExecution,
};
use ipc_protocol::PromptProcessingChunkReport;

use super::backend::{HybridEngineSettings, HybridServingBackend};
use super::loaded_model::HybridLoadedModel;
use crate::engine_request::TextEngineRequest;
use crate::generation_loop::engine_construction::TextEngineConstruction;
use crate::generation_loop::execution_core::{TextExecutionCore, TextExecutionCoreOwner};
use crate::request::TextInferenceRequest;
pub use crate::speculative::speculative_decode_driver::{
    ReplyDraftingState as HybridReplyDrafting,
    SpeculativeRequestExtension as HybridRequestExtension,
};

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
