use crate::InferenceEngine;
use crate::engine_backed_worker::worker_engines::DirectEngines;
use crate::engine_backed_worker::worker_engines::WorkerEngines;
use crate::engine_backed_worker::{EngineBackedWorker, LoadedModel, LoadedRuntime};
use crate::model_generation_processor::ModelGenerationProcessor;

impl<Processor, Engine> EngineBackedWorker<DirectEngines<Processor, Engine>>
where
    Processor: ModelGenerationProcessor + Send + 'static,
    Engine: InferenceEngine<Request = Processor::InferenceRequest> + Send + 'static,
{
    pub fn new(processor: Processor, engine: Engine) -> Self {
        Self {
            loaded_runtime: Some(LoadedRuntime::Autoregressive(LoadedModel {
                processor,
                engine,
            })),
            model_factory: None,
            machine_mlx_memory_ceiling_bytes: 0,
            effective_mlx_memory_ceiling_bytes: 0,
            minimum_mlx_memory_ceiling_bytes: 1,
            wired_residency_budget_bytes: None,
            floor_raise_limit_bytes: 0,
            factory_mlx_memory_ceiling_bytes: 0,
            worker_runtime_feature_configuration: None,
            // A directly injected engine is treated as complete-resident:
            // startup engine selection did not run, and every injected
            // engine owns all of its weights.
            engine_placement: Some(crate::EnginePlacement::CompleteResidencyFits),
            is_neural_engine_preparation_running: false,
            has_request_run_since_settling: false,
            agx_residency_keep_alive:
                crate::engine_backed_worker::agx_residency_keep_alive::AgxResidencyKeepAliveState::default(),
            coresident_audio_helpers:
                crate::engine_backed_worker::coresident_audio_helpers::CoresidentAudioHelpers::empty(),
            parked_zero_gpu_runtime:
                crate::engine_backed_worker::parked_zero_gpu_runtime::ParkedZeroGpuRuntime::empty(),
            zero_gpu_preloader:
                crate::engine_backed_worker::zero_gpu_background_preloader::ZeroGpuBackgroundPreloader::empty(),
        }
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    pub fn idle_with_model_factory(
        model_factory: Engines::Factory,
        mlx_memory_ceiling_bytes: u64,
    ) -> Self {
        Self::idle_with_model_factory_and_machine_mlx_memory_ceiling(
            model_factory,
            mlx_memory_ceiling_bytes,
            mlx_memory_ceiling_bytes,
        )
    }

    pub fn idle_with_model_factory_and_machine_mlx_memory_ceiling(
        model_factory: Engines::Factory,
        machine_mlx_memory_ceiling_bytes: u64,
        effective_mlx_memory_ceiling_bytes: u64,
    ) -> Self {
        Self {
            loaded_runtime: None,
            model_factory: Some(model_factory),
            machine_mlx_memory_ceiling_bytes,
            effective_mlx_memory_ceiling_bytes,
            minimum_mlx_memory_ceiling_bytes: 1,
            wired_residency_budget_bytes: None,
            floor_raise_limit_bytes: 0,
            factory_mlx_memory_ceiling_bytes: effective_mlx_memory_ceiling_bytes,
            worker_runtime_feature_configuration: None,
            // No autoregressive engine is loaded, so there is no placement.
            engine_placement: None,
            is_neural_engine_preparation_running: false,
            has_request_run_since_settling: false,
            agx_residency_keep_alive:
                crate::engine_backed_worker::agx_residency_keep_alive::AgxResidencyKeepAliveState::default(),
            coresident_audio_helpers:
                crate::engine_backed_worker::coresident_audio_helpers::CoresidentAudioHelpers::empty(),
            parked_zero_gpu_runtime:
                crate::engine_backed_worker::parked_zero_gpu_runtime::ParkedZeroGpuRuntime::empty(),
            zero_gpu_preloader:
                crate::engine_backed_worker::zero_gpu_background_preloader::ZeroGpuBackgroundPreloader::empty(),
        }
    }

    /// Records the wired-residency budget granted at worker startup so the
    /// daemon's status surface can name the operating-system bound.
    #[must_use]
    pub fn with_wired_residency_budget_bytes(
        mut self,
        wired_residency_budget_bytes: Option<u64>,
    ) -> Self {
        self.wired_residency_budget_bytes = wired_residency_budget_bytes;
        self
    }

    /// Records how far a loaded model may be raised to serve at its floor; see
    /// the field. Startup derives it from the configured maximum.
    #[must_use]
    pub const fn with_floor_raise_limit_bytes(mut self, floor_raise_limit_bytes: u64) -> Self {
        self.floor_raise_limit_bytes = floor_raise_limit_bytes;
        self
    }

    /// Attaches the worker-startup feature policy that must be acknowledged to the daemon.
    #[must_use]
    pub fn with_worker_runtime_feature_configuration(
        mut self,
        worker_runtime_feature_configuration: ipc_protocol::WorkerRuntimeFeatureConfiguration,
    ) -> Self {
        self.worker_runtime_feature_configuration = Some(worker_runtime_feature_configuration);
        self
    }
}
