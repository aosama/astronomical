//! Fallback owner-thread execution state compiled when a text family crate is
//! built without `direct-mlx`.

use engine_core::inference_engine::{
    EngineGenerationStart, EngineLoadResult, GeneratedToken, GenerationFinalization,
    InferenceEngineError, MlxInferenceExecution,
};
use engine_core::memory::telemetry::MlxMemoryLimitAdjustment;
use ipc_protocol::RequestId;

use crate::TextChatStartCommon;
use crate::request::TextInferenceRequest;

/// Fallback execution state used when a family crate is compiled without the
/// `direct-mlx` feature.
pub struct UnavailableInferenceExecution {
    family_label: &'static str,
}

impl UnavailableInferenceExecution {
    #[must_use]
    pub const fn new(family_label: &'static str) -> Self {
        Self { family_label }
    }

    fn unavailable_error(&self) -> InferenceEngineError {
        InferenceEngineError::Fatal {
            reason: format!(
                "{} was built without the direct-mlx feature",
                self.family_label
            ),
        }
    }
}

impl MlxInferenceExecution for UnavailableInferenceExecution {
    type Request = TextInferenceRequest;

    fn load(&mut self) -> Result<EngineLoadResult, InferenceEngineError> {
        Err(self.unavailable_error())
    }

    fn start_generation(
        &mut self,
        _request: Self::Request,
    ) -> Result<EngineGenerationStart, InferenceEngineError> {
        Err(self.unavailable_error())
    }

    fn decode_next_token(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GeneratedToken, InferenceEngineError> {
        Err(self.unavailable_error())
    }

    fn inject_input_tokens(
        &mut self,
        _request_id: RequestId,
        _input_token_ids: Vec<u32>,
    ) -> Result<(), InferenceEngineError> {
        Ok(())
    }

    fn cancel_generation(
        &mut self,
        _request_id: RequestId,
    ) -> Result<GenerationFinalization, InferenceEngineError> {
        Ok(GenerationFinalization::new(None, None, None))
    }

    fn update_mlx_memory_limit(
        &mut self,
        requested_mlx_memory_ceiling_bytes: u64,
    ) -> Result<MlxMemoryLimitAdjustment, InferenceEngineError> {
        Ok(MlxMemoryLimitAdjustment::resident(
            requested_mlx_memory_ceiling_bytes,
            0,
            0,
            None,
        ))
    }
}

/// Starts an owner-thread engine backed by [`UnavailableInferenceExecution`].
pub fn start_unavailable_serving_engine(
    _chat_start: TextChatStartCommon,
    family_label: &'static str,
) -> Result<
    engine_core::mlx_inference_engine::MlxInferenceEngine<UnavailableInferenceExecution>,
    InferenceEngineError,
> {
    engine_core::mlx_inference_engine::MlxInferenceEngine::new(move || {
        UnavailableInferenceExecution::new(family_label)
    })
}
