pub struct EngineBackedWorker<Engines: worker_engines::WorkerEngines> {
    pub(crate) loaded_runtime: Option<worker_engines::LoadedRuntimeOf<Engines>>,
    pub(crate) model_factory: Option<Engines::Factory>,
    pub(crate) machine_mlx_memory_ceiling_bytes: u64,
    pub(crate) effective_mlx_memory_ceiling_bytes: u64,
    pub(crate) minimum_mlx_memory_ceiling_bytes: u64,
    /// GPU memory macOS granted this worker as a wired pool; `None` when
    /// serving is pageable. Reported in the idle event so the daemon can
    /// name the operating-system bound whenever it clamps the ceiling.
    pub(crate) wired_residency_budget_bytes: Option<u64>,
    /// The highest ceiling a loaded model may be raised to so it can serve at
    /// its floor (#1902): the user's own limit when they set one below the
    /// machine, otherwise unbounded. Zero until startup reports it, which
    /// never raises.
    pub(crate) floor_raise_limit_bytes: u64,
    /// The ceiling the model factory holds: never raised to a model's floor,
    /// so each newly loaded model is judged against it rather than against a
    /// floor an earlier model was raised to.
    pub(crate) factory_mlx_memory_ceiling_bytes: u64,
    pub(crate) worker_runtime_feature_configuration:
        Option<ipc_protocol::WorkerRuntimeFeatureConfiguration>,
    /// The placement startup selection gave the loaded autoregressive
    /// engine; `None` while another kind of engine, or none, is loaded.
    pub(crate) engine_placement: Option<crate::EnginePlacement>,
    /// Programs are still being prepared beside the serving model.
    pub(crate) is_neural_engine_preparation_running: bool,
    /// Only a request can teach anything about running programs, so an idle worker
    /// that has served none never crosses to the owner thread to ask.
    pub(crate) has_request_run_since_settling: bool,
    /// Opt-out, VM-pressure-aware idle keep-alive for Apple Silicon AGX clocks
    /// and resident pages between interactive replies.
    pub(crate) agx_residency_keep_alive: agx_residency_keep_alive::AgxResidencyKeepAliveState,
    /// Optional lightweight speech (TTS) and transcription (STT) helpers kept
    /// co-resident beside an active autoregressive chat model.
    pub(crate) coresident_audio_helpers: coresident_audio_helpers::CoresidentAudioHelpers<
        Engines::TextToSpeechEngine,
        Engines::SpeechToTextEngine,
    >,
}

pub(crate) enum LoadedRuntime<
    Processor,
    Engine,
    ImageEngine,
    EmbeddingEngine,
    DecisionsEngine,
    TextToSpeechEngine,
    SpeechToTextEngine = crate::TranscriptionUnavailableEngine,
> {
    Autoregressive(LoadedModel<Processor, Engine>),
    Image(ImageEngine),
    Embeddings(EmbeddingEngine),
    Decisions(DecisionsEngine),
    /// Every speech family is one trait object, so the worker's bundle of
    /// engine types (`WorkerEngines`) names a single speech engine.
    Speech(TextToSpeechEngine),
    Transcription(SpeechToTextEngine),
}

pub(crate) struct LoadedModel<Processor, Engine> {
    pub(crate) processor: Processor,
    pub(crate) engine: Engine,
}

mod agx_residency_keep_alive;
mod construction;
mod coresident_audio_helpers;
mod decision_training;
mod decisions;
mod embeddings;
mod fatal;
mod forward_pass_memory;
mod generation_advance;
mod generation_advance_prefill;
mod generation_start;
mod idle_command;
mod image_generation;
mod load_announcement;
mod memory_ledger_snapshot;
mod memory_limit;
mod model_swap;
mod neural_engine_preparation_relay;
mod output;
mod protocol;
mod single_shot_request;
mod speech;
mod speech_model_swap;
mod stepped_request;
mod support;
mod token_count;
mod trained_tensors_handover_writing;
mod transcription;
mod worker_engines;

pub use support::{ModelFactory, ModelFactoryRuntime, WorkerRuntimeError};
pub use worker_engines::{DirectEngines, FactoryEngines, WorkerEngines};

#[cfg(test)]
mod tests;
