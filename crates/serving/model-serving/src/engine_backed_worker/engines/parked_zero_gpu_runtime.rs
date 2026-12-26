//! Parks one zero-GPU pure Apple Neural Engine autoregressive runtime beside
//! active MLX/GPU models so mixed GPU + Neural Engine sessions swap back to
//! the Neural Engine model in `0 ms` without re-triggering Core ML or
//! `ANECompilerService` specialization (issue #3538).

use ipc_protocol::{WorkerEvent, WorkerLoadedModelRuntimeConfiguration};

use crate::engine_backed_worker::model_swap::{LoadStatusEvents, LoadedReplacement};
use crate::engine_backed_worker::support::ModelFactoryRuntime;
use crate::engine_backed_worker::worker_engines::{
    LoadedReplacementOf, LoadedRuntimeOf, ModelFactoryRuntimeOf, WorkerEngines,
};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedModel, LoadedRuntime};
use crate::{EnginePlacement, InferenceEngine};

/// Minimum effective MLX memory ceiling (`8.00 GB` = `8 * 2^30` bytes) required
/// to keep a zero-GPU pure-ANE runtime (`~270–550 MiB` host lexicon + `MLState`,
/// `0.00 GB` MLX/GPU memory) parked across MLX/GPU model swaps.
pub(crate) const MINIMUM_CEILING_FOR_PARKED_ZERO_GPU_RUNTIME_BYTES: u64 = 8 * (1_u64 << 30);

#[derive(Clone)]
pub(in crate::engine_backed_worker) struct ZeroGpuRuntimeMetadata {
    pub(in crate::engine_backed_worker) model_directory: String,
    pub(in crate::engine_backed_worker) runtime_configuration:
        WorkerLoadedModelRuntimeConfiguration,
    pub(in crate::engine_backed_worker) model_swapped_event: WorkerEvent,
    pub(in crate::engine_backed_worker) minimum_mlx_memory_ceiling_bytes: u64,
    pub(in crate::engine_backed_worker) engine_placement: Option<EnginePlacement>,
    pub(in crate::engine_backed_worker) load_status_events: Vec<WorkerEvent>,
}

struct ParkedZeroGpuEntry<Processor, Engine> {
    metadata: ZeroGpuRuntimeMetadata,
    loaded_model: LoadedModel<Processor, Engine>,
}

/// Tracks metadata for an active zero-GPU autoregressive runtime and holds at
/// most one parked zero-GPU autoregressive runtime while an MLX/GPU runtime
/// occupies `EngineBackedWorker::loaded_runtime`.
pub(crate) struct ParkedZeroGpuRuntime<Processor, Engine> {
    active_metadata: Option<ZeroGpuRuntimeMetadata>,
    parked: Option<ParkedZeroGpuEntry<Processor, Engine>>,
}

impl<Processor, Engine> ParkedZeroGpuRuntime<Processor, Engine> {
    pub(crate) const fn empty() -> Self {
        Self {
            active_metadata: None,
            parked: None,
        }
    }

    /// Drops both tracked metadata and any parked zero-GPU runtime.
    pub(crate) fn clear_all(&mut self) {
        self.active_metadata = None;
        self.parked = None;
    }

    /// Drops any parked zero-GPU runtime when the adopted memory ceiling falls
    /// below [`MINIMUM_CEILING_FOR_PARKED_ZERO_GPU_RUNTIME_BYTES`].
    pub(crate) fn evict_if_below_ceiling(&mut self, effective_ceiling_bytes: u64) {
        if effective_ceiling_bytes < MINIMUM_CEILING_FOR_PARKED_ZERO_GPU_RUNTIME_BYTES {
            self.parked = None;
        }
    }

    #[must_use]
    pub(crate) fn matches_parked(
        &self,
        model_directory: &str,
        runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
    ) -> bool {
        self.parked.as_ref().is_some_and(|entry| {
            entry.metadata.model_directory == model_directory
                && &entry.metadata.runtime_configuration == runtime_configuration
        })
    }

    pub(crate) fn parked_engine_mut(&mut self) -> Option<&mut Engine> {
        self.parked
            .as_mut()
            .map(|entry| &mut entry.loaded_model.engine)
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    #[must_use]
    pub(in crate::engine_backed_worker) fn can_park_zero_gpu_runtime(&self) -> bool {
        self.machine_mlx_memory_ceiling_bytes >= MINIMUM_CEILING_FOR_PARKED_ZERO_GPU_RUNTIME_BYTES
            && self.effective_mlx_memory_ceiling_bytes
                >= MINIMUM_CEILING_FOR_PARKED_ZERO_GPU_RUNTIME_BYTES
    }

    /// Parks `outgoing_runtime` when it is a zero-GPU autoregressive engine
    /// with recorded swap metadata and `can_park` holds; otherwise drops it.
    pub(in crate::engine_backed_worker) fn park_outgoing_zero_gpu_runtime_if_eligible(
        &mut self,
        outgoing_runtime: Option<LoadedRuntimeOf<Engines>>,
    ) {
        let can_park = self.can_park_zero_gpu_runtime();
        let active_metadata = self.parked_zero_gpu_runtime.active_metadata.take();
        if !can_park {
            self.parked_zero_gpu_runtime.parked = None;
            drop(outgoing_runtime);
            return;
        }
        let Some(LoadedRuntime::Autoregressive(loaded_model)) = outgoing_runtime else {
            return;
        };
        if !loaded_model.engine.uses_zero_mlx_gpu_memory() {
            return;
        }
        let Some(metadata) = active_metadata else {
            return;
        };
        tracing::info!(
            model_id = metadata.runtime_configuration.model_id(),
            "parking co-resident zero-GPU Neural Engine runtime across MLX model swap"
        );
        self.parked_zero_gpu_runtime.parked = Some(ParkedZeroGpuEntry {
            metadata,
            loaded_model,
        });
    }

    /// Restores the matching parked zero-GPU runtime into a `LoadedReplacement`
    /// without invoking `ModelFactory` or Core ML compilation.
    pub(in crate::engine_backed_worker) fn take_matching_parked_zero_gpu_replacement(
        &mut self,
        model_directory: &str,
        runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
    ) -> Option<LoadedReplacementOf<Engines>> {
        if !self
            .parked_zero_gpu_runtime
            .matches_parked(model_directory, runtime_configuration)
        {
            return None;
        }
        let entry = self.parked_zero_gpu_runtime.parked.take()?;
        tracing::info!(
            model_id = entry.metadata.runtime_configuration.model_id(),
            "restoring parked co-resident zero-GPU Neural Engine runtime with zero recompilation"
        );
        let metadata = entry.metadata;
        self.parked_zero_gpu_runtime.active_metadata = Some(metadata.clone());
        Some(LoadedReplacement {
            replacement_runtime: LoadedRuntime::Autoregressive(entry.loaded_model),
            model_swapped_event: metadata.model_swapped_event,
            minimum_mlx_memory_ceiling_bytes: metadata.minimum_mlx_memory_ceiling_bytes,
            runtime_configuration: metadata.runtime_configuration,
            engine_placement: metadata.engine_placement,
            load_status_events: LoadStatusEvents {
                engine_status_events: metadata.load_status_events,
            },
        })
    }

    /// Records swap metadata whenever a freshly loaded primary runtime is a
    /// zero-GPU autoregressive engine so a future MLX swap can park it.
    pub(in crate::engine_backed_worker) fn record_active_zero_gpu_metadata_if_applicable(
        &mut self,
        model_directory: &str,
        replacement: &LoadedReplacementOf<Engines>,
    ) {
        let LoadedRuntime::Autoregressive(loaded_model) = &replacement.replacement_runtime else {
            self.parked_zero_gpu_runtime.active_metadata = None;
            return;
        };
        if !loaded_model.engine.uses_zero_mlx_gpu_memory() {
            self.parked_zero_gpu_runtime.active_metadata = None;
            return;
        }
        self.parked_zero_gpu_runtime.active_metadata = Some(ZeroGpuRuntimeMetadata {
            model_directory: model_directory.to_owned(),
            runtime_configuration: replacement.runtime_configuration.clone(),
            model_swapped_event: replacement.model_swapped_event.clone(),
            minimum_mlx_memory_ceiling_bytes: replacement.minimum_mlx_memory_ceiling_bytes,
            engine_placement: replacement.engine_placement,
            load_status_events: replacement.load_status_events.engine_status_events.clone(),
        });
    }
}

#[must_use]
pub(in crate::engine_backed_worker) fn factory_runtime_uses_zero_mlx_gpu_memory<
    Engines: WorkerEngines,
>(
    factory_runtime: &ModelFactoryRuntimeOf<Engines>,
) -> bool {
    match factory_runtime {
        ModelFactoryRuntime::Autoregressive { engine, .. } => engine.uses_zero_mlx_gpu_memory(),
        ModelFactoryRuntime::Image(_)
        | ModelFactoryRuntime::Embeddings(_)
        | ModelFactoryRuntime::Decisions(_)
        | ModelFactoryRuntime::Speech(_)
        | ModelFactoryRuntime::Transcription(_) => false,
    }
}
