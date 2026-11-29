//! The engine's state on the MLX owner thread, and the execution contract
//! it answers by forwarding to the loop's shared steps.

use engine_core::{InferenceEngineError, MlxInferenceEngine, MlxInferenceExecution};
use mlx_bridge::MlxArray;
use text_generation::TextInferenceRequest;
use text_generation::generation_loop::engine_construction::TextEngineConstruction;
use text_generation::generation_loop::execution_core::{TextExecutionCore, TextExecutionCoreOwner};
use text_generation::model::text_model::TextModel;

use super::artifact::ValidatedInkling2Artifact;
use super::serving_model::Inkling2ServingModel;

/// Request state only this engine keeps. It keeps none yet.
#[derive(Debug, Default)]
pub struct Inkling2RequestExtension;

pub(super) type Inkling2ExecutionCore =
    TextExecutionCore<Inkling2ServingModel, Inkling2RequestExtension, ValidatedInkling2Artifact>;

pub(super) type Inkling2EngineRequest =
    text_generation::engine_request::TextEngineRequest<Inkling2RequestExtension>;

/// Everything the engine keeps between steps: the shared core holds the
/// loaded model, the active request and the limits it started with.
pub struct Inkling2InferenceExecution {
    pub(super) core: Inkling2ExecutionCore,
}

/// The engine the worker holds.
pub type Inkling2TextEngine = MlxInferenceEngine<Inkling2InferenceExecution>;

/// What only this engine is started with: nothing yet.
#[derive(Debug, Default)]
pub struct Inkling2EngineSettings;

impl TextExecutionCoreOwner for Inkling2InferenceExecution {
    type Artifact = ValidatedInkling2Artifact;
    type Model = Inkling2ServingModel;
    type RequestExtension = Inkling2RequestExtension;

    fn execution_core(&self) -> &Inkling2ExecutionCore {
        &self.core
    }

    fn execution_core_mut(&mut self) -> &mut Inkling2ExecutionCore {
        &mut self.core
    }
}

impl TextEngineConstruction for Inkling2InferenceExecution {
    type EngineSettings = Inkling2EngineSettings;

    fn new_on_owner_thread(
        core: Inkling2ExecutionCore,
        _engine_settings: Inkling2EngineSettings,
    ) -> Self {
        Self { core }
    }
}

impl MlxInferenceExecution for Inkling2InferenceExecution {
    type Request = TextInferenceRequest;

    text_generation::text_shared_inference_execution_methods!(Inkling2InferenceExecution);
}

/// Forwards tokens on top of a request's decoder state and returns the last
/// one's logits, still lazy.
pub(super) fn forward_request_tokens(
    model: &Inkling2ServingModel,
    request: &mut Inkling2EngineRequest,
    token_ids: &[u32],
) -> Result<MlxArray, InferenceEngineError> {
    let logits = model.build_forward_chunk_with_performance_attribution(
        token_ids,
        request.next_position_tokens,
        &mut request.request_decoder_state,
        &mut request.performance_attribution,
    )?;
    Ok(logits)
}
