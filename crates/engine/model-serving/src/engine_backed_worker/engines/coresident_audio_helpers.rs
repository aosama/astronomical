//! Co-resident speech (TTS) and transcription (STT) helper slots held beside
//! an active autoregressive chat model so voice turns run without evicting the
//! chat model or its `astro_decoder_state_cache`.
//!
//! Daemon admission only enables co-resident helpers beside fully resident
//! chat models (excluding Hybrid/Paged sparse and layer-streamed dense models),
//! so the streamed memory ledger is never affected.

use ipc_protocol::{WorkerCoresidentModel, WorkerModelConfiguration};
use speech_contract::SpeechFailure;
use transcription_contract::TranscriptionFailure;

use crate::engine_backed_worker::support::{ModelFactory, ModelFactoryRuntime};
use crate::engine_backed_worker::worker_engines::{ModelFactoryRuntimeOf, WorkerEngines};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedRuntime};
use crate::{SpeechEngine as _, TranscriptionEngine as _};

/// One lightweight audio helper engine currently loaded beside the primary
/// autoregressive model.
pub(crate) struct LoadedCoresidentAudioHelper<Engine> {
    model_id: String,
    model_directory: String,
    pub(crate) engine: Engine,
}

impl<Engine> LoadedCoresidentAudioHelper<Engine> {
    fn matches(&self, model_id: &str, model_directory: &str) -> bool {
        self.model_id == model_id && self.model_directory == model_directory
    }
}

/// Optional co-resident TTS and STT helper engines kept beside an active
/// autoregressive runtime. Cleared on primary model swap, before any
/// non-below-floor live memory-limit attempt, and on any accepted live
/// memory-limit change so no helper ever retains stale limits.
pub(crate) struct CoresidentAudioHelpers<TextToSpeechEngine, SpeechToTextEngine> {
    speech: Option<LoadedCoresidentAudioHelper<TextToSpeechEngine>>,
    transcription: Option<LoadedCoresidentAudioHelper<SpeechToTextEngine>>,
}

impl<TextToSpeechEngine, SpeechToTextEngine>
    CoresidentAudioHelpers<TextToSpeechEngine, SpeechToTextEngine>
{
    pub(crate) const fn empty() -> Self {
        Self {
            speech: None,
            transcription: None,
        }
    }

    /// Drops both co-resident audio helpers, releasing their MLX weights and
    /// runtime handles.
    pub(crate) fn clear(&mut self) {
        self.speech = None;
        self.transcription = None;
    }

    pub(crate) fn speech_engine_mut(&mut self) -> Option<&mut TextToSpeechEngine> {
        self.speech.as_mut().map(|helper| &mut helper.engine)
    }

    pub(crate) fn transcription_engine_mut(&mut self) -> Option<&mut SpeechToTextEngine> {
        self.transcription.as_mut().map(|helper| &mut helper.engine)
    }
}

/// Loads a typed co-resident engine from a validated factory runtime and
/// returns the loaded engine plus its advertised model identifier.
type CoresidentRuntimeLoader<Engines, Engine, Failure> =
    fn(ModelFactoryRuntimeOf<Engines>) -> Result<(Engine, String), Failure>;

/// Describes one co-resident audio helper modality so speech and transcription
/// share the exact same slot-reuse, validation, factory-creation, and identity
/// verification path without duplicating code.
struct CoresidentHelperAdapter<Engines: WorkerEngines, Engine, Failure> {
    modality_label: &'static str,
    configuration_matches: fn(&WorkerModelConfiguration) -> bool,
    invalid_request: fn(String) -> Failure,
    fatal_execution: fn(String) -> Failure,
    extract_and_load: CoresidentRuntimeLoader<Engines, Engine, Failure>,
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    /// Returns whether a primary autoregressive model is currently loaded and
    /// eligible to host a co-resident audio helper.
    pub(crate) fn has_autoregressive_primary_runtime(&self) -> bool {
        matches!(self.loaded_runtime, Some(LoadedRuntime::Autoregressive(_)))
    }

    /// Ensures the requested speech helper is loaded in the co-resident slot
    /// beside the active chat model, reusing it when already loaded.
    pub(crate) async fn ensure_coresident_speech_engine(
        &mut self,
        requested_model_id: &str,
        coresident_model: &WorkerCoresidentModel,
    ) -> Result<&mut Engines::TextToSpeechEngine, SpeechFailure> {
        let adapter =
            CoresidentHelperAdapter::<Engines, Engines::TextToSpeechEngine, SpeechFailure> {
                modality_label: "speech",
                configuration_matches: is_speech_configuration,
                invalid_request: SpeechFailure::invalid_request,
                fatal_execution: SpeechFailure::fatal_execution,
                extract_and_load: load_speech_from_factory_runtime::<Engines>,
            };
        validate_coresident_helper_request(requested_model_id, coresident_model, &adapter)?;
        let slot_matches = self
            .coresident_audio_helpers
            .speech
            .as_ref()
            .is_some_and(|helper| {
                helper.matches(requested_model_id, &coresident_model.model_directory)
            });
        if !slot_matches {
            // Drop any previous speech helper only after request validation so
            // invalid commands never evict a valid warm helper, while replacement
            // models never overlap in GPU memory.
            self.coresident_audio_helpers.speech = None;
            let loaded_helper = self
                .load_coresident_helper(requested_model_id, coresident_model, &adapter)
                .await?;
            self.coresident_audio_helpers.speech = Some(loaded_helper);
        }
        self.coresident_audio_helpers
            .speech_engine_mut()
            .ok_or_else(|| SpeechFailure::fatal_execution("co-resident speech helper unavailable"))
    }

    /// Ensures the requested transcription helper is loaded in the co-resident
    /// slot beside the active chat model, reusing it when already loaded.
    pub(crate) async fn ensure_coresident_transcription_engine(
        &mut self,
        requested_model_id: &str,
        coresident_model: &WorkerCoresidentModel,
    ) -> Result<&mut Engines::SpeechToTextEngine, TranscriptionFailure> {
        let adapter =
            CoresidentHelperAdapter::<Engines, Engines::SpeechToTextEngine, TranscriptionFailure> {
                modality_label: "transcription",
                configuration_matches: is_transcription_configuration,
                invalid_request: TranscriptionFailure::invalid_request,
                fatal_execution: TranscriptionFailure::fatal_execution,
                extract_and_load: load_transcription_from_factory_runtime::<Engines>,
            };
        validate_coresident_helper_request(requested_model_id, coresident_model, &adapter)?;
        let slot_matches = self
            .coresident_audio_helpers
            .transcription
            .as_ref()
            .is_some_and(|helper| {
                helper.matches(requested_model_id, &coresident_model.model_directory)
            });
        if !slot_matches {
            // Drop any previous transcription helper only after request validation
            // so invalid commands never evict a valid warm helper, while replacement
            // models never overlap in GPU memory.
            self.coresident_audio_helpers.transcription = None;
            let loaded_helper = self
                .load_coresident_helper(requested_model_id, coresident_model, &adapter)
                .await?;
            self.coresident_audio_helpers.transcription = Some(loaded_helper);
        }
        self.coresident_audio_helpers
            .transcription_engine_mut()
            .ok_or_else(|| {
                TranscriptionFailure::fatal_execution(
                    "co-resident transcription helper unavailable",
                )
            })
    }

    async fn load_coresident_helper<Engine, Failure>(
        &self,
        requested_model_id: &str,
        coresident_model: &WorkerCoresidentModel,
        adapter: &CoresidentHelperAdapter<Engines, Engine, Failure>,
    ) -> Result<LoadedCoresidentAudioHelper<Engine>, Failure> {
        let model_factory = self.model_factory.as_ref().ok_or_else(|| {
            (adapter.fatal_execution)(format!(
                "model factory is unavailable for co-resident {}",
                adapter.modality_label
            ))
        })?;
        tracing::info!(
            modality = adapter.modality_label,
            model_id = requested_model_id,
            "loading co-resident audio helper beside active chat model"
        );
        let factory_runtime = model_factory
            .create(
                &coresident_model.model_directory,
                coresident_model.model_configuration.clone(),
            )
            .await
            .map_err(adapter.fatal_execution)?;
        let (engine, loaded_model_id) = (adapter.extract_and_load)(factory_runtime)?;
        if loaded_model_id != requested_model_id {
            return Err((adapter.fatal_execution)(format!(
                "loaded co-resident {} model identity does not match the selected model",
                adapter.modality_label
            )));
        }
        Ok(LoadedCoresidentAudioHelper {
            model_id: requested_model_id.to_owned(),
            model_directory: coresident_model.model_directory.clone(),
            engine,
        })
    }
}

fn validate_coresident_helper_request<Engines: WorkerEngines, Engine, Failure>(
    requested_model_id: &str,
    coresident_model: &WorkerCoresidentModel,
    adapter: &CoresidentHelperAdapter<Engines, Engine, Failure>,
) -> Result<(), Failure> {
    if !(adapter.configuration_matches)(&coresident_model.model_configuration) {
        return Err((adapter.invalid_request)(format!(
            "co-resident model configuration must be a {} model",
            adapter.modality_label
        )));
    }
    if coresident_model.model_configuration.model_id() != requested_model_id {
        return Err((adapter.invalid_request)(format!(
            "co-resident {} model identity does not match requested model",
            adapter.modality_label
        )));
    }
    Ok(())
}

fn is_speech_configuration(model_configuration: &WorkerModelConfiguration) -> bool {
    matches!(model_configuration, WorkerModelConfiguration::Speech(_))
}

fn is_transcription_configuration(model_configuration: &WorkerModelConfiguration) -> bool {
    matches!(
        model_configuration,
        WorkerModelConfiguration::Transcription(_)
    )
}

fn load_speech_from_factory_runtime<Engines: WorkerEngines>(
    factory_runtime: ModelFactoryRuntimeOf<Engines>,
) -> Result<(Engines::TextToSpeechEngine, String), SpeechFailure> {
    let ModelFactoryRuntime::Speech(mut speech_engine) = factory_runtime else {
        return Err(SpeechFailure::fatal_execution(
            "model factory returned a non-speech runtime for co-resident speech",
        ));
    };
    let load_result = speech_engine.load()?;
    Ok((speech_engine, load_result.model_id))
}

fn load_transcription_from_factory_runtime<Engines: WorkerEngines>(
    factory_runtime: ModelFactoryRuntimeOf<Engines>,
) -> Result<(Engines::SpeechToTextEngine, String), TranscriptionFailure> {
    let ModelFactoryRuntime::Transcription(mut transcription_engine) = factory_runtime else {
        return Err(TranscriptionFailure::fatal_execution(
            "model factory returned a non-transcription runtime for co-resident transcription",
        ));
    };
    let load_result = transcription_engine.load()?;
    Ok((transcription_engine, load_result.model_id))
}
