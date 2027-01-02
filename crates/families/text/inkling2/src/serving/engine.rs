//! The engine's state on the MLX owner thread, and the execution contract
//! it answers by forwarding to the loop's shared steps.

use engine_core::{MlxInferenceEngine, MlxInferenceExecution};
use text_generation::TextInferenceRequest;
use text_generation::generation_loop::engine_construction::TextEngineConstruction;
use text_generation::generation_loop::execution_core::{TextExecutionCore, TextExecutionCoreOwner};

use super::loaded_model::Inkling2LoadedModel;
use super::pack_artifact::ValidatedInkling2Artifact;
use super::speculative_drafting::Inkling2RequestExtension;

/// The loop's core for this family.
pub(super) type Inkling2ExecutionCore =
    TextExecutionCore<Inkling2LoadedModel, Inkling2RequestExtension, ValidatedInkling2Artifact>;

pub(super) type Inkling2EngineRequest =
    text_generation::engine_request::TextEngineRequest<Inkling2RequestExtension>;

/// Everything the engine keeps between steps: the shared core holds the
/// loaded model, the active request and the limits it started with.
pub struct Inkling2InferenceExecution {
    pub(super) core: Inkling2ExecutionCore,
}

/// The engine the worker holds.
pub type Inkling2TextEngine = MlxInferenceEngine<Inkling2InferenceExecution>;

impl TextExecutionCoreOwner for Inkling2InferenceExecution {
    type Artifact = ValidatedInkling2Artifact;
    type Model = Inkling2LoadedModel;
    type RequestExtension = Inkling2RequestExtension;

    fn execution_core(&self) -> &Inkling2ExecutionCore {
        &self.core
    }

    fn execution_core_mut(&mut self) -> &mut Inkling2ExecutionCore {
        &mut self.core
    }
}

impl TextEngineConstruction for Inkling2InferenceExecution {
    type EngineSettings = ();

    fn new_on_owner_thread(core: Inkling2ExecutionCore, _engine_settings: ()) -> Self {
        Self { core }
    }
}

impl MlxInferenceExecution for Inkling2InferenceExecution {
    type Request = TextInferenceRequest;
    const PREPARES_NEURAL_ENGINE_PROGRAMS: bool = true;

    text_generation::text_shared_inference_execution_methods!(Inkling2InferenceExecution);

    fn poll_live_neural_engine_telemetry(
        &mut self,
    ) -> engine_core::inference_engine::contract::LiveNeuralEngineTelemetryUpdate {
        let vision_status = self
            .core
            .model
            .as_mut()
            .and_then(Inkling2LoadedModel::poll_changed_neural_engine_vision_status);
        (None, vision_status)
    }
}
