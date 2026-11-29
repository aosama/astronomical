//! The loop's hooks this engine answers plainly: finalization, request
//! end, forward memory governance, injected input, the memory limit and
//! the `astro_ssd_prompt_cache`. With every weight kept in memory there is
//! no governor to consult.

use engine_core::InferenceEngineError;
use engine_core::inference_engine::contract::GenerationFinalization;
use model_primitives::{PerformanceAttribution, PerformanceAttributionOutcome};
use runtime_integration::{MlxMemoryLimits, MlxMemorySnapshot};
use text_generation::RequestDecoderStateStack;
use text_generation::astro_ssd_prompt_cache_capture::TextAstroSsdPromptCacheCapture;
use text_generation::engine_errors::fatal_engine_error;
use text_generation::generation_loop::astro_ssd_prompt_cache_restore::TextAstroSsdPromptCacheRestoreHooks;
use text_generation::generation_loop::forward_memory_governance::{
    TextForwardKind, TextForwardMemoryGovernance,
};
use text_generation::generation_loop::generation_finalization_steps::TextFinalizationHooks;
use text_generation::generation_loop::input_injection::TextInputInjectionHooks;
use text_generation::generation_loop::mlx_memory_limit_change::TextMlxMemoryLimitHooks;
use text_generation::generation_loop::request_end::{self, TextRequestEndHooks};
use text_generation::model::text_model::TextModel;

use super::engine_state::{Inkling2EngineRequest, Inkling2InferenceExecution};
use super::serving_model::Inkling2ServingModel;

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
    type ReplyRecord = ();

    fn take_reply_record(&mut self, _active_request: &mut Inkling2EngineRequest) {}

    fn attach_reply_record(
        generation_finalization: GenerationFinalization,
        _reply_record: (),
    ) -> GenerationFinalization {
        generation_finalization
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

impl TextMlxMemoryLimitHooks for Inkling2InferenceExecution {
    /// The limit may move anywhere at or above what the kept weights and
    /// one forward need. Nothing can be evicted to follow it lower, so a
    /// smaller request is refused with the least this model serves under.
    fn change_model_mlx_memory_ceiling(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
        _request_is_running: bool,
    ) -> Result<(u64, MlxMemoryLimits), InferenceEngineError> {
        let model =
            self.core.model.as_mut().ok_or_else(|| {
                fatal_engine_error("the memory limit changed before a model loaded")
            })?;
        model.set_mlx_memory_limit(requested_mlx_memory_ceiling_bytes)
    }
}

/// Nothing is restored from or saved to the `astro_ssd_prompt_cache` until
/// its blocks carry visit state, so the defaults stand.
impl TextAstroSsdPromptCacheRestoreHooks for Inkling2InferenceExecution {}

impl TextAstroSsdPromptCacheCapture for Inkling2InferenceExecution {
    fn reclaim_before_publication_retry(
        &self,
        _model: &Inkling2ServingModel,
        _active_request: &mut Inkling2EngineRequest,
        _active_memory_deficit_bytes: usize,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }
}
