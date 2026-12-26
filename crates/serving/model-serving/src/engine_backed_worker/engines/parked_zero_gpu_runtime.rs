//! Bounded LRU pool of zero-GPU pure Apple Neural Engine autoregressive
//! runtimes kept co-resident across both MLX/GPU and pure-ANE model swaps so
//! switching between 2B, 4B, 9B, and GPU models takes `< 2 ms` with zero
//! Core ML or `ANECompilerService` recompilation (issues #3538, #3547).

use std::collections::VecDeque;

use ipc_protocol::{WorkerEvent, WorkerLoadedModelRuntimeConfiguration};

use crate::engine_backed_worker::model_swap::{LoadStatusEvents, LoadedReplacement};
use crate::engine_backed_worker::worker_engines::{
    LoadedReplacementOf, LoadedRuntimeOf, WorkerEngines,
};
use crate::engine_backed_worker::{EngineBackedWorker, LoadedModel, LoadedRuntime};
use crate::{EnginePlacement, InferenceEngine};

const EIGHT_GIB: u64 = 8 * (1_u64 << 30);
const SIXTEEN_GIB: u64 = 16 * (1_u64 << 30);
const TWENTY_FOUR_GIB: u64 = 24 * (1_u64 << 30);

/// Scales the number of co-resident parked zero-GPU Neural Engine runtimes
/// (`~1.1–2.2 GiB` host footprint each, `0.00 GB` MLX/GPU memory) with the
/// adopted memory ceiling so 32+ GB Macs keep all three Bonsai ANE tiers
/// (`2B`, `4B`, `9B`) warm simultaneously without pressuring 8 GB Macs.
#[must_use]
pub(crate) const fn max_parked_zero_gpu_runtimes(effective_ceiling_bytes: u64) -> usize {
    if effective_ceiling_bytes < EIGHT_GIB {
        0
    } else if effective_ceiling_bytes < SIXTEEN_GIB {
        1
    } else if effective_ceiling_bytes < TWENTY_FOUR_GIB {
        2
    } else {
        3
    }
}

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

/// Tracks swap metadata for an active zero-GPU autoregressive runtime and holds
/// a bounded LRU queue of parked zero-GPU autoregressive runtimes.
pub(crate) struct ParkedZeroGpuRuntime<Processor, Engine> {
    active_metadata: Option<ZeroGpuRuntimeMetadata>,
    parked: VecDeque<ParkedZeroGpuEntry<Processor, Engine>>,
}

impl<Processor, Engine> ParkedZeroGpuRuntime<Processor, Engine> {
    pub(crate) const fn empty() -> Self {
        Self {
            active_metadata: None,
            parked: VecDeque::new(),
        }
    }

    #[must_use]
    pub(crate) fn parked_count(&self) -> usize {
        self.parked.len()
    }

    /// Evicts oldest parked zero-GPU runtimes whenever the adopted memory
    /// ceiling lowers the allowed co-resident pool capacity.
    pub(crate) fn evict_if_below_ceiling(&mut self, effective_ceiling_bytes: u64) {
        let capacity = max_parked_zero_gpu_runtimes(effective_ceiling_bytes);
        while self.parked.len() > capacity {
            self.parked.pop_front();
        }
    }

    #[must_use]
    pub(crate) fn matches_active(
        &self,
        model_directory: &str,
        runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
    ) -> bool {
        self.active_metadata.as_ref().is_some_and(|meta| {
            meta.model_directory == model_directory
                && &meta.runtime_configuration == runtime_configuration
        })
    }

    #[must_use]
    pub(crate) fn matches_parked(
        &self,
        model_directory: &str,
        runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
    ) -> bool {
        self.parked.iter().any(|entry| {
            entry.metadata.model_directory == model_directory
                && &entry.metadata.runtime_configuration == runtime_configuration
        })
    }

    pub(crate) fn parked_engines_mut(&mut self) -> impl Iterator<Item = &mut Engine> {
        self.parked
            .iter_mut()
            .map(|entry| &mut entry.loaded_model.engine)
    }

    fn insert_entry(&mut self, entry: ParkedZeroGpuEntry<Processor, Engine>, max_slots: usize) {
        if max_slots == 0 {
            return;
        }
        self.parked.retain(|existing| {
            !(existing.metadata.model_directory == entry.metadata.model_directory
                && existing.metadata.runtime_configuration == entry.metadata.runtime_configuration)
        });
        while self.parked.len() >= max_slots {
            self.parked.pop_front();
        }
        self.parked.push_back(entry);
    }
}

impl<Engines: WorkerEngines> EngineBackedWorker<Engines> {
    #[must_use]
    pub(in crate::engine_backed_worker) fn max_parked_zero_gpu_slots(&self) -> usize {
        let governing_ceiling = self
            .machine_mlx_memory_ceiling_bytes
            .min(self.effective_mlx_memory_ceiling_bytes);
        max_parked_zero_gpu_runtimes(governing_ceiling)
    }

    /// Parks `outgoing_runtime` when it is a zero-GPU autoregressive engine
    /// with recorded swap metadata and pool capacity allows; otherwise drops it.
    pub(in crate::engine_backed_worker) fn park_outgoing_zero_gpu_runtime_if_eligible(
        &mut self,
        outgoing_runtime: Option<LoadedRuntimeOf<Engines>>,
    ) {
        let max_slots = self.max_parked_zero_gpu_slots();
        let active_metadata = self.parked_zero_gpu_runtime.active_metadata.take();
        if max_slots == 0 {
            self.parked_zero_gpu_runtime.parked.clear();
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
            max_slots,
            "parking co-resident zero-GPU Neural Engine runtime across model swap"
        );
        self.parked_zero_gpu_runtime.insert_entry(
            ParkedZeroGpuEntry {
                metadata,
                loaded_model,
            },
            max_slots,
        );
    }

    /// Parks a background-preloaded zero-GPU replacement directly into the LRU
    /// pool without disturbing the currently active primary runtime.
    pub(in crate::engine_backed_worker) fn park_preloaded_zero_gpu_replacement(
        &mut self,
        model_directory: String,
        replacement: LoadedReplacementOf<Engines>,
    ) {
        let max_slots = self.max_parked_zero_gpu_slots();
        if max_slots == 0
            || self
                .parked_zero_gpu_runtime
                .matches_active(&model_directory, &replacement.runtime_configuration)
        {
            return;
        }
        let LoadedRuntime::Autoregressive(loaded_model) = replacement.replacement_runtime else {
            return;
        };
        if !loaded_model.engine.uses_zero_mlx_gpu_memory() {
            return;
        }
        let model_id = replacement.runtime_configuration.model_id().to_owned();
        let metadata = ZeroGpuRuntimeMetadata {
            model_directory,
            runtime_configuration: replacement.runtime_configuration,
            model_swapped_event: replacement.model_swapped_event,
            minimum_mlx_memory_ceiling_bytes: replacement.minimum_mlx_memory_ceiling_bytes,
            engine_placement: replacement.engine_placement,
            load_status_events: replacement.load_status_events.engine_status_events,
        };
        self.parked_zero_gpu_runtime.insert_entry(
            ParkedZeroGpuEntry {
                metadata,
                loaded_model,
            },
            max_slots,
        );
        tracing::info!(
            model_id,
            parked_count = self.parked_zero_gpu_runtime.parked_count(),
            max_slots,
            "parked background-warmed zero-GPU Neural Engine runtime"
        );
    }

    /// Removes and returns the matching parked zero-GPU runtime as a
    /// `LoadedReplacement` without invoking `ModelFactory` or Core ML compilation.
    pub(in crate::engine_backed_worker) fn take_matching_parked_zero_gpu_replacement(
        &mut self,
        model_directory: &str,
        runtime_configuration: &WorkerLoadedModelRuntimeConfiguration,
    ) -> Option<LoadedReplacementOf<Engines>> {
        let position = self
            .parked_zero_gpu_runtime
            .parked
            .iter()
            .position(|entry| {
                entry.metadata.model_directory == model_directory
                    && &entry.metadata.runtime_configuration == runtime_configuration
            })?;
        let entry = self.parked_zero_gpu_runtime.parked.remove(position)?;
        tracing::info!(
            model_id = entry.metadata.runtime_configuration.model_id(),
            "restoring parked co-resident zero-GPU Neural Engine runtime with zero recompilation"
        );
        let metadata = entry.metadata;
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

    /// Records swap metadata whenever a freshly installed primary runtime is a
    /// zero-GPU autoregressive engine so a future swap can park it.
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
