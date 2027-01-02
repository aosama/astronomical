//! The loop's hooks this family has nothing to do in yet.
//!
//! Each answer here is the plain one, and each has a reason: with every
//! weight kept in memory there is no governor to consult before a forward,
//! nothing to evict for injected input, no reply record to keep, and
//! nothing to lease or reclaim around a restore or a save of the
//! `astro_ssd_prompt_cache`, whose steps are the shell's own.
//! A hook moves out of this file in the change that gives it work.

use engine_core::InferenceEngineError;
use engine_core::inference_engine::contract::GenerationFinalization;
use model_primitives::{PerformanceAttribution, PerformanceAttributionOutcome};
use runtime_integration::MlxMemorySnapshot;
use text_generation::RequestDecoderStateStack;
use text_generation::astro_ssd_prompt_cache_capture::TextAstroSsdPromptCacheCapture;
use text_generation::generation_loop::astro_ssd_prompt_cache_restore::TextAstroSsdPromptCacheRestoreHooks;
use text_generation::generation_loop::forward_memory_governance::{
    TextForwardKind, TextForwardMemoryGovernance,
};
use text_generation::generation_loop::generation_finalization_steps::TextFinalizationHooks;
use text_generation::generation_loop::input_injection::TextInputInjectionHooks;
use text_generation::generation_loop::request_end::{self, TextRequestEndHooks};
use text_generation::model::text_model::TextModel;

use super::engine::{Inkling2EngineRequest, Inkling2InferenceExecution};
use super::loaded_model::Inkling2LoadedModel;

impl TextFinalizationHooks for Inkling2InferenceExecution {
    /// No prompt step is measured at load, so nothing is reported.
    fn measured_prompt_mlx_working_buffer_bytes(&self) -> Option<u64> {
        None
    }

    fn finalize_generation_request(
        &mut self,
        ended_request: Inkling2EngineRequest,
        attribution_outcome: PerformanceAttributionOutcome,
        failure: Option<&'static str>,
    ) -> GenerationFinalization {
        request_end::finalize_generation_request(self, ended_request, attribution_outcome, failure)
    }
}

impl TextRequestEndHooks for Inkling2InferenceExecution {
    type ReplyRecord = ipc_protocol::RequestDraftingStatistics;

    fn take_reply_record(
        &mut self,
        active_request: &mut Inkling2EngineRequest,
    ) -> Self::ReplyRecord {
        text_generation::speculative::speculative_decode_driver::collect_reply_drafting_statistics(
            &self.core,
            active_request,
        )
    }

    fn attach_reply_record(
        generation_finalization: GenerationFinalization,
        reply_record: Self::ReplyRecord,
    ) -> GenerationFinalization {
        generation_finalization.with_drafting_statistics(reply_record)
    }
}

impl TextForwardMemoryGovernance for Inkling2InferenceExecution {
    type ForwardInProgress = ();

    fn begin_governed_forward(
        &mut self,
        _forward_kind: TextForwardKind,
        _request_decoder_state: &RequestDecoderStateStack,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }

    fn complete_governed_forward(
        &self,
        _forward_in_progress: (),
        _stored_state_bytes: u64,
        _performance_attribution: &mut PerformanceAttribution,
    ) -> Result<MlxMemorySnapshot, InferenceEngineError> {
        self.core.loaded_model()?.memory_snapshot_for_telemetry()
    }
}

impl TextInputInjectionHooks for Inkling2InferenceExecution {
    fn prepare_for_injected_input(
        &mut self,
        _active_request: &mut Inkling2EngineRequest,
        _projected_context_tokens: usize,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }
}

/// No memory governor leases room for a restore, so the defaults stand.
impl TextAstroSsdPromptCacheRestoreHooks for Inkling2InferenceExecution {}

impl TextAstroSsdPromptCacheCapture for Inkling2InferenceExecution {
    fn reclaim_before_publication_retry(
        &self,
        _model: &Inkling2LoadedModel,
        _active_request: &mut Inkling2EngineRequest,
        _active_memory_deficit_bytes: usize,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }
}
