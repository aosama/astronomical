//! Loads a speech model swapped into a running worker: the engine loads,
//! must report the identity the policy selected, and is announced with the
//! voices it offers.

use super::worker_engines::{LoadedReplacementOf, ModelFactoryRuntimeOf, WorkerEngines};
use crate::{SpeechEngine as _, SpeechMemoryEngine as _};
use ipc_protocol::WorkerModelConfiguration;

use super::model_swap::LoadedReplacement;
use super::support::{ModelFactoryRuntime, WorkerRuntimeError};
use super::{EngineBackedWorker, LoadedRuntime};

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Loads a speech replacement; `load_replacement_runtime` loads every
    /// kind other than the forward-pass ones itself.
    pub(super) fn load_speech_replacement(
        &self,
        factory_runtime: ModelFactoryRuntimeOf<Engines>,
        model_configuration: &WorkerModelConfiguration,
    ) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError> {
        let ModelFactoryRuntime::Speech(mut speech_engine) = factory_runtime else {
            return Err(WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason: "the selected model is not a forward-pass model"
                    .to_owned(),
            });
        };
        let speech_load_result = speech_engine.load().map_err(|load_failure| {
            tracing::error!(model_id = ?model_configuration.model_id(), reason = ?load_failure, "speech engine load failed after swap creation");
            WorkerRuntimeError::ModelSwapFailed {
                model_load_failure_reason: load_failure.to_string(),
            }
        })?;
        let minimum = speech_engine.minimum_mlx_memory_ceiling_bytes();
        verified_helper_replacement::<Engines>(
            LoadedRuntime::Speech(speech_engine),
            speech_load_result.model_id.clone(),
            super::speech::speech_model_capabilities(&speech_load_result),
            minimum,
            model_configuration,
            "loaded speech model identity does not match the selected model",
        )
    }
}

pub(super) fn verified_helper_replacement<Engines: WorkerEngines>(
    loaded_runtime: super::worker_engines::LoadedRuntimeOf<Engines>,
    loaded_model_id: String,
    capabilities: ipc_protocol::WorkerModelCapabilities,
    minimum_mlx_memory_ceiling_bytes: u64,
    model_configuration: &WorkerModelConfiguration,
    mismatch_reason: &str,
) -> Result<LoadedReplacementOf<Engines>, WorkerRuntimeError> {
    if loaded_model_id != model_configuration.model_id() {
        return Err(WorkerRuntimeError::ModelSwapFailed {
            model_load_failure_reason: mismatch_reason.to_owned(),
        });
    }
    Ok(LoadedReplacement::helper_model(
        loaded_runtime,
        loaded_model_id,
        capabilities,
        minimum_mlx_memory_ceiling_bytes,
        model_configuration,
    ))
}
