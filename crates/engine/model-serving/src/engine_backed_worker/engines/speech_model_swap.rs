//! Loads a speech model swapped into a running worker: the engine loads,
//! must report the identity the policy selected, and is announced with the
//! voices it offers.

use crate::engine_backed_worker::worker_engines::{
    LoadedReplacementOf, ModelFactoryRuntimeOf, WorkerEngines,
};
use crate::{SpeechEngine as _, SpeechMemoryEngine as _};
use ipc_protocol::WorkerModelConfiguration;

use crate::engine_backed_worker::model_swap::LoadedReplacement;
use crate::engine_backed_worker::support::{ModelFactoryRuntime, WorkerRuntimeError};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime};

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Loads a speech or transcription engine at startup and announces readiness.
    pub(in crate::engine_backed_worker) async fn announce_helper_readiness<WriteTransport>(
        &mut self,
        modality_label: &str,
        load_outcome: Result<
            (String, ipc_protocol::WorkerModelCapabilities, u64),
            impl std::fmt::Display,
        >,
        event_writer: &mut ipc_protocol::ProtocolWriter<WriteTransport>,
    ) -> Result<(), WorkerRuntimeError>
    where
        WriteTransport: tokio::io::AsyncWrite + Unpin,
    {
        let (model_id, capabilities, minimum_mlx_memory_ceiling_bytes) =
            load_outcome.map_err(|load_failure| {
                WorkerRuntimeError::InferenceEngineInitializationFailed {
                    reason: format!(
                        "{modality_label} engine initialization failed: {load_failure}"
                    ),
                }
            })?;
        self.announce_ready_with_memory_sample(
            model_id,
            capabilities,
            minimum_mlx_memory_ceiling_bytes,
            event_writer,
        )
        .await
    }

    /// Loads a speech replacement; `load_replacement_runtime` loads every
    /// kind other than the forward-pass ones itself.
    pub(in crate::engine_backed_worker) fn load_speech_replacement(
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
            map_helper_swap_load_failure("speech", model_configuration, load_failure)
        })?;
        let minimum = speech_engine.minimum_mlx_memory_ceiling_bytes();
        verified_helper_replacement::<Engines>(
            LoadedRuntime::Speech(speech_engine),
            speech_load_result.model_id.clone(),
            crate::engine_backed_worker::speech::speech_model_capabilities(&speech_load_result),
            minimum,
            model_configuration,
            "loaded speech model identity does not match the selected model",
        )
    }
}

pub(in crate::engine_backed_worker) fn map_helper_swap_load_failure(
    modality_label: &str,
    model_configuration: &WorkerModelConfiguration,
    load_failure: impl std::fmt::Display + std::fmt::Debug,
) -> WorkerRuntimeError {
    tracing::error!(
        modality = modality_label,
        model_id = ?model_configuration.model_id(),
        reason = ?load_failure,
        "helper engine load failed after swap creation"
    );
    WorkerRuntimeError::ModelSwapFailed {
        model_load_failure_reason: load_failure.to_string(),
    }
}

pub(in crate::engine_backed_worker) fn verified_helper_replacement<Engines: WorkerEngines>(
    loaded_runtime: crate::engine_backed_worker::worker_engines::LoadedRuntimeOf<Engines>,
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
