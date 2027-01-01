use crate::InferenceEngine;
use crate::engine_backed_worker::worker_engines::{DirectEngines, LoadedRuntimeOf, WorkerEngines};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedModel, LoadedRuntime};
use crate::model_generation_processor::ModelGenerationProcessor;

impl<Processor, Engine> EngineBackedWorker<DirectEngines<Processor, Engine>>
where
    Processor: ModelGenerationProcessor + Send + 'static,
    Engine: InferenceEngine<Request = Processor::InferenceRequest> + Send + 'static,
{
    pub fn new(processor: Processor, engine: Engine) -> Self {
        Self::assemble(
            Some(LoadedRuntime::Autoregressive(LoadedModel {
                processor,
                engine,
            })),
            None,
            0,
            0,
            // A directly injected engine is treated as complete-resident:
            // startup engine selection did not run, and every injected
            // engine owns all of its weights.
            Some(crate::EnginePlacement::CompleteResidencyFits),
        )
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
        Self::assemble(
            None,
            Some(model_factory),
            machine_mlx_memory_ceiling_bytes,
            effective_mlx_memory_ceiling_bytes,
            // No autoregressive engine is loaded, so there is no placement.
            None,
        )
    }

    fn assemble(
        loaded_runtime: Option<LoadedRuntimeOf<Engines>>,
        model_factory: Option<Engines::Factory>,
        machine_mlx_memory_ceiling_bytes: u64,
        effective_mlx_memory_ceiling_bytes: u64,
        engine_placement: Option<crate::EnginePlacement>,
    ) -> Self {
        Self {
            loaded_runtime,
            model_factory,
            machine_mlx_memory_ceiling_bytes,
            effective_mlx_memory_ceiling_bytes,
            minimum_mlx_memory_ceiling_bytes: 1,
            wired_residency_budget_bytes: None,
            floor_raise_limit_bytes: 0,
            factory_mlx_memory_ceiling_bytes: effective_mlx_memory_ceiling_bytes,
            worker_runtime_feature_configuration: None,
            engine_placement,
            parallel_slots_status: None,
            is_neural_engine_preparation_running: false,
            is_neural_engine_vision_prewarm_running: false,
            has_request_run_since_settling: false,
            agx_residency_keep_alive:
                crate::engine_backed_worker::agx_residency_keep_alive::AgxResidencyKeepAliveState::default(),
            coresident_audio_helpers:
                crate::engine_backed_worker::coresident_audio_helpers::CoresidentAudioHelpers::empty(),
            parked_zero_gpu_runtime:
                crate::engine_backed_worker::parked_zero_gpu_runtime::ParkedZeroGpuRuntime::empty(),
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

    /// Sets the initial parallel slot budget for tests or direct workers (#3093).
    #[must_use]
    pub fn with_parallel_slots_status(
        mut self,
        parallel_slots_status: ipc_protocol::ParallelSlotsStatus,
    ) -> Self {
        self.parallel_slots_status = Some(parallel_slots_status);
        self
    }

    /// Configures machine and effective MLX memory ceilings on a directly assembled worker.
    #[must_use]
    pub const fn with_mlx_memory_ceilings(
        mut self,
        machine_mlx_memory_ceiling_bytes: u64,
        effective_mlx_memory_ceiling_bytes: u64,
    ) -> Self {
        self.machine_mlx_memory_ceiling_bytes = machine_mlx_memory_ceiling_bytes;
        self.effective_mlx_memory_ceiling_bytes = effective_mlx_memory_ceiling_bytes;
        self
    }

    /// Returns the settled autoregressive engine placement, if an autoregressive engine is loaded.
    #[must_use]
    pub const fn engine_placement(&self) -> Option<crate::EnginePlacement> {
        self.engine_placement
    }
}
