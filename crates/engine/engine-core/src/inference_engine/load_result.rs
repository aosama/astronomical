use ipc_protocol::{
    CustomMetalKernelReport, DraftModelStatus, ExpertMemoryMode, NeuralEnginePrefillStatus,
    NeuralEngineVisionStatus, ParallelSlotsStatus, PromptProcessingChunkReport,
};
use memory_policy::placement::EnginePlacement;

/// Immutable readiness metadata captured after all engine load transitions.
///
/// The worker publishes this snapshot with `Ready` or `ModelSwapped`; callers do
/// not infer runtime mode from artifact names, configuration, or memory totals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngineLoadResult {
    expert_memory_mode: Option<ExpertMemoryMode>,
    /// Governor-settled startup placement once loading has probed working
    /// buffers and opened the memory governor (issue #2679).
    engine_placement: Option<EnginePlacement>,
    minimum_mlx_memory_ceiling_bytes: u64,
    neural_engine_prefill_status: NeuralEnginePrefillStatus,
    /// `None` for models without a pre-baked Apple Neural Engine vision tower.
    neural_engine_vision_status: Option<NeuralEngineVisionStatus>,
    /// `None` for an engine that never looks for a drafter, so it announces nothing.
    draft_model_status: Option<DraftModelStatus>,
    /// `None` for an engine without custom Metal kernels, so it announces nothing.
    custom_metal_kernel_report: Option<CustomMetalKernelReport>,
    /// `None` for an engine that settles no prompt chunk, so it announces nothing.
    prompt_processing_chunk_report: Option<PromptProcessingChunkReport>,
    /// Memory-governed parallel slot budget settled at load (#3093).
    parallel_slots_status: Option<ParallelSlotsStatus>,
}

impl EngineLoadResult {
    #[must_use]
    pub fn new() -> Self {
        Self {
            expert_memory_mode: None,
            engine_placement: None,
            minimum_mlx_memory_ceiling_bytes: 1,
            neural_engine_prefill_status: NeuralEnginePrefillStatus::Off,
            neural_engine_vision_status: None,
            draft_model_status: None,
            custom_metal_kernel_report: None,
            prompt_processing_chunk_report: None,
            parallel_slots_status: None,
        }
    }

    /// Sets the governor-settled startup placement produced after load.
    #[must_use]
    pub const fn with_engine_placement(
        mut self,
        engine_placement: Option<EnginePlacement>,
    ) -> Self {
        self.engine_placement = engine_placement;
        self
    }

    /// Returns the governor-settled startup placement, when the engine settled
    /// one during load.
    #[must_use]
    pub const fn engine_placement(&self) -> Option<EnginePlacement> {
        self.engine_placement
    }

    /// Sets the loaded model's expert-memory mode.
    #[must_use]
    pub const fn with_expert_memory_mode(
        mut self,
        expert_memory_mode: Option<ExpertMemoryMode>,
    ) -> Self {
        self.expert_memory_mode = expert_memory_mode;
        self
    }

    /// Sets the loaded model's safe idle MLX minimum in exact bytes.
    #[must_use]
    pub const fn with_minimum_mlx_memory_ceiling_bytes(
        mut self,
        minimum_mlx_memory_ceiling_bytes: u64,
    ) -> Self {
        self.minimum_mlx_memory_ceiling_bytes = minimum_mlx_memory_ceiling_bytes;
        self
    }

    /// Sets what the loaded model's Neural Engine prefill ended up doing.
    #[must_use]
    pub fn with_neural_engine_prefill_status(
        mut self,
        neural_engine_prefill_status: NeuralEnginePrefillStatus,
    ) -> Self {
        self.neural_engine_prefill_status = neural_engine_prefill_status;
        self
    }

    /// For an engine that has no Neural Engine path: a user who opted in still
    /// gets told why it is not running, rather than seeing it reported as off.
    #[must_use]
    pub fn neural_engine_prefill_unsupported_when_enabled(
        is_enabled: bool,
    ) -> NeuralEnginePrefillStatus {
        if is_enabled {
            NeuralEnginePrefillStatus::Unavailable {
                reason: "this model is running on an engine without Neural Engine programs, either its architecture's or the low-memory one".to_owned(),
            }
        } else {
            NeuralEnginePrefillStatus::Off
        }
    }

    /// Whether this load left programs being prepared beside the serving model.
    #[must_use]
    pub const fn is_neural_engine_preparation_running(&self) -> bool {
        matches!(
            self.neural_engine_prefill_status,
            NeuralEnginePrefillStatus::Preparing { .. }
        )
    }

    /// The event announcing a setting that was on, or `None` when it was off,
    /// so workers that never opt in publish exactly what they always did.
    #[must_use]
    pub fn neural_engine_prefill_event(&self) -> Option<ipc_protocol::WorkerEvent> {
        if self.neural_engine_prefill_status == NeuralEnginePrefillStatus::Off {
            return None;
        }
        Some(ipc_protocol::WorkerEvent::NeuralEnginePrefillChanged {
            neural_engine_prefill: self.neural_engine_prefill_status.clone(),
        })
    }

    /// Sets the loaded model's pre-baked Apple Neural Engine vision tower
    /// status, when the model ships an ANE vision sidecar.
    #[must_use]
    pub fn with_neural_engine_vision_status(
        mut self,
        neural_engine_vision_status: Option<NeuralEngineVisionStatus>,
    ) -> Self {
        self.neural_engine_vision_status = neural_engine_vision_status;
        self
    }

    /// The event announcing an Apple Neural Engine vision tower, or `None`
    /// for models without one.
    #[must_use]
    pub fn neural_engine_vision_event(&self) -> Option<ipc_protocol::WorkerEvent> {
        self.neural_engine_vision_status
            .clone()
            .map(
                |neural_engine_vision| ipc_protocol::WorkerEvent::NeuralEngineVisionChanged {
                    neural_engine_vision,
                },
            )
    }

    /// Sets what the engine found when it looked for a drafter.
    #[must_use]
    pub fn with_draft_model_status(mut self, draft_model_status: DraftModelStatus) -> Self {
        self.draft_model_status = Some(draft_model_status);
        self
    }

    /// The event announcing the drafter state, or `None` for an engine that
    /// never looks for a drafter, so such engines publish exactly what they always did.
    #[must_use]
    pub fn draft_model_event(&self) -> Option<ipc_protocol::WorkerEvent> {
        self.draft_model_status
            .clone()
            .map(|draft_model| ipc_protocol::WorkerEvent::DraftModelChanged { draft_model })
    }

    /// Sets what the capability probes proved and which custom kernels the
    /// loaded model holds.
    #[must_use]
    pub fn with_custom_metal_kernel_report(
        mut self,
        custom_metal_kernel_report: CustomMetalKernelReport,
    ) -> Self {
        self.custom_metal_kernel_report = Some(custom_metal_kernel_report);
        self
    }

    /// The event announcing the custom kernel report, or `None` for an
    /// engine without custom kernels.
    #[must_use]
    pub fn custom_metal_kernels_event(&self) -> Option<ipc_protocol::WorkerEvent> {
        self.custom_metal_kernel_report
            .clone()
            .map(
                |custom_metal_kernels| ipc_protocol::WorkerEvent::CustomMetalKernelsChanged {
                    custom_metal_kernels,
                },
            )
    }

    /// Sets the prompt chunk the load settled on and what decided it; `None`
    /// leaves the load announcing no chunk.
    #[must_use]
    pub const fn with_prompt_processing_chunk_report(
        mut self,
        prompt_processing_chunk_report: Option<PromptProcessingChunkReport>,
    ) -> Self {
        self.prompt_processing_chunk_report = prompt_processing_chunk_report;
        self
    }

    /// The event announcing the prompt chunk in use, or `None` for an engine
    /// that settled none.
    #[must_use]
    pub fn prompt_processing_chunk_event(&self) -> Option<ipc_protocol::WorkerEvent> {
        self.prompt_processing_chunk_report
            .map(prompt_processing_chunk_changed_event)
    }

    /// Sets the `MemoryLedger`-governed parallel slot admission status settled
    /// at load (#3093).
    #[must_use]
    pub fn with_parallel_slots_status(
        mut self,
        parallel_slots_status: Option<ParallelSlotsStatus>,
    ) -> Self {
        self.parallel_slots_status = parallel_slots_status;
        self
    }

    /// Returns the parallel slot status settled at load, when reported.
    #[must_use]
    pub fn parallel_slots_status(&self) -> Option<&ParallelSlotsStatus> {
        self.parallel_slots_status.as_ref()
    }

    /// The event announcing the settled parallel slot budget, when present.
    #[must_use]
    pub fn parallel_slots_event(&self) -> Option<ipc_protocol::WorkerEvent> {
        self.parallel_slots_status.clone().map(|parallel_slots| {
            ipc_protocol::WorkerEvent::ParallelSlotsChanged { parallel_slots }
        })
    }

    /// Every status event a settled load announces, in the order the worker
    /// sends them: the Neural Engine prefill, the drafter, the custom
    /// kernels, the prompt chunk, and the parallel slot budget.
    #[must_use]
    pub fn engine_status_events(&self) -> Vec<ipc_protocol::WorkerEvent> {
        let mut engine_status_events = Vec::new();
        engine_status_events.extend(self.neural_engine_prefill_event());
        engine_status_events.extend(self.neural_engine_vision_event());
        engine_status_events.extend(self.draft_model_event());
        engine_status_events.extend(self.custom_metal_kernels_event());
        engine_status_events.extend(self.prompt_processing_chunk_event());
        engine_status_events.extend(self.parallel_slots_event());
        engine_status_events
    }

    /// Returns the expert-memory mode selected before readiness.
    #[must_use]
    pub const fn expert_memory_mode(&self) -> Option<ExpertMemoryMode> {
        self.expert_memory_mode
    }

    /// Returns the exact safe idle MLX minimum for the loaded engine.
    #[must_use]
    pub const fn minimum_mlx_memory_ceiling_bytes(&self) -> u64 {
        self.minimum_mlx_memory_ceiling_bytes
    }
}

/// The event announcing one prompt chunk report.
const fn prompt_processing_chunk_changed_event(
    prompt_processing_chunk: PromptProcessingChunkReport,
) -> ipc_protocol::WorkerEvent {
    ipc_protocol::WorkerEvent::PromptProcessingChunkChanged {
        prompt_processing_chunk,
    }
}

impl Default for EngineLoadResult {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "load_result_tests.rs"]
mod tests;
