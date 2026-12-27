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
    /// Live `MemoryLedger`-governed parallel slot budget and utilization (#3093).
    pub(crate) parallel_slots_status: Option<ipc_protocol::ParallelSlotsStatus>,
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
    /// Bounded LRU pool of zero-GPU pure Apple Neural Engine autoregressive
    /// runtimes kept parked across MLX and ANE model swaps (#3538, #3547).
    pub(crate) parked_zero_gpu_runtime:
        parked_zero_gpu_runtime::ParkedZeroGpuRuntime<Engines::Processor, Engines::Engine>,
    /// Non-blocking idle background preloader for zero-GPU Neural Engine models (#3547).
    pub(crate) zero_gpu_preloader: zero_gpu_background_preloader::ZeroGpuBackgroundPreloader<
        Engines::Processor,
        Engines::Engine,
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

mod engines;
mod generation;
mod requests;
mod runtime;

use engines::{
    coresident_audio_helpers, load_announcement, model_swap, parked_zero_gpu_runtime,
    speech_model_swap, worker_engines, zero_gpu_background_preloader,
};
use generation::{generation_advance_prefill, generation_start, output};
use requests::{speech, trained_tensors_handover_writing, transcription};
use runtime::{
    agx_residency_keep_alive, fatal, forward_pass_memory, memory_ledger_snapshot, support,
};

pub use engines::worker_engines::{
    DirectEngines, FactoryEngines, ModelFactory, ModelFactoryRuntime, WorkerEngines,
};
pub use runtime::support::WorkerRuntimeError;

#[cfg(test)]
mod tests;
