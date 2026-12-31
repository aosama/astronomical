//! Whether Neural Engine programs fit under the user's memory ceiling.
//!
//! Their weights live outside MLX, so MLX's own accounting never sees them, yet the
//! ceiling is the user's promise about the whole model. Their cost is measured per
//! model when they first run, because it depends on the model, the weight form, the
//! Mac and macOS: 3.3 times the weights on a 0.8B model, 2.0 on a 2B model and 1.5 on
//! a 9B model (issue #161). No fixed ratio is right for more than one of them.
//!
//! Two questions follow, and neither assumes the model's largest context. The driver
//! holds this memory only during prefill, so what matters is the prompt really running.

/// Every memory claim weighed when deciding whether programs can ever run, in bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NeuralEnginePrefillMemoryRequirements {
    pub resident_model_payload_bytes: u64,
    /// Decoder state after one chunk, the least any prompt using the programs holds.
    pub one_chunk_state_bytes: u64,
    /// The least the programs can cost before they run, or what they cost once measured.
    pub program_bytes: u64,
    pub active_memory_ceiling_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NeuralEnginePrefillAdmission {
    Admitted,
    Refused { required_bytes: u64 },
}

impl NeuralEnginePrefillMemoryRequirements {
    /// Saturating arithmetic refuses absurd inputs instead of wrapping into an
    /// admission.
    #[must_use]
    pub const fn decide(self) -> NeuralEnginePrefillAdmission {
        let required_bytes = self
            .resident_model_payload_bytes
            .saturating_add(self.one_chunk_state_bytes)
            .saturating_add(self.program_bytes);
        if required_bytes <= self.active_memory_ceiling_bytes {
            NeuralEnginePrefillAdmission::Admitted
        } else {
            NeuralEnginePrefillAdmission::Refused { required_bytes }
        }
    }
}

/// Whether this chunk may use the programs, from the peak MLX is projected to reach
/// during it. A chunk that does not fit runs on the GPU alone, which costs speed and
/// never the request.
#[must_use]
pub const fn chunk_fits_beside_programs(
    projected_chunk_peak_bytes: u64,
    program_bytes: u64,
    active_memory_ceiling_bytes: u64,
) -> bool {
    projected_chunk_peak_bytes.saturating_add(program_bytes) <= active_memory_ceiling_bytes
}

/// Inputs to the 3-tier Apple Neural Engine reclamation policy when a loaded
/// model's live memory ceiling moves (#3002).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TieredNeuralEngineReclamationInputs {
    /// Ceiling in effect before the live change.
    pub previous_ceiling_bytes: u64,
    /// New ceiling being applied.
    pub new_ceiling_bytes: u64,
    /// Whether the user's configuration enables ANE prefill (`on`).
    pub prefill_enabled_by_config: bool,
    /// Whether the model currently has ANE text-prefill layer handles attached.
    pub prefill_currently_attached: bool,
    /// Whether ANE text-prefill previously stood down because an earlier
    /// ceiling drop left insufficient headroom, making it eligible for
    /// automatic Tier 3 re-admission once the ceiling rises again.
    pub prefill_stood_down_for_memory_ceiling: bool,
    /// Resident model payload bytes plus one-chunk state bytes required beside
    /// the ANE prefill programs.
    pub resident_model_payload_bytes: u64,
    pub one_chunk_state_bytes: u64,
    /// Wired bytes of the ANE text-prefill programs + shared ping-pong surfaces.
    pub prefill_program_bytes: u64,
}

/// Ordered reclamation / re-admission actions to execute on a live ceiling move (#3002).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TieredNeuralEngineReclamationPlan {
    /// Tier 1 (zero steady-state impact): release idle warm vision LRU buckets
    /// and trim idle `PageAlignedFp16Pool` output slabs on any ceiling drop.
    pub release_idle_vision_and_slab_pools: bool,
    /// Tier 2 (graceful GPU fallback): release attached ANE text-prefill layer
    /// handles and transition status to `Unavailable` when the lowered ceiling
    /// no longer admits the programs.
    pub release_prefill_handles_to_gpu: Option<u64>,
    /// Tier 3 (automatic re-admission): re-warm ANE text-prefill handles from
    /// `astro_neural_engine_program_cache` when the ceiling rises back above
    /// admission after an earlier memory stand-down.
    pub readmit_prefill_from_cache: bool,
}

/// Evaluates the 3-tier Apple Neural Engine reclamation policy for a live
/// `maximum_mlx_memory_gb` change (#3002).
#[must_use]
pub const fn plan_tiered_neural_engine_reclamation(
    inputs: TieredNeuralEngineReclamationInputs,
) -> TieredNeuralEngineReclamationPlan {
    let is_lowering = inputs.new_ceiling_bytes < inputs.previous_ceiling_bytes;
    let is_raising = inputs.new_ceiling_bytes > inputs.previous_ceiling_bytes;
    let admission = NeuralEnginePrefillMemoryRequirements {
        resident_model_payload_bytes: inputs.resident_model_payload_bytes,
        one_chunk_state_bytes: inputs.one_chunk_state_bytes,
        program_bytes: inputs.prefill_program_bytes,
        active_memory_ceiling_bytes: inputs.new_ceiling_bytes,
    }
    .decide();
    let release_prefill_handles_to_gpu = match (inputs.prefill_currently_attached, admission) {
        (true, NeuralEnginePrefillAdmission::Refused { required_bytes }) => Some(required_bytes),
        _ => None,
    };
    let readmit_prefill_from_cache = is_raising
        && inputs.prefill_enabled_by_config
        && !inputs.prefill_currently_attached
        && inputs.prefill_stood_down_for_memory_ceiling
        && matches!(admission, NeuralEnginePrefillAdmission::Admitted);
    TieredNeuralEngineReclamationPlan {
        release_idle_vision_and_slab_pools: is_lowering,
        release_prefill_handles_to_gpu,
        readmit_prefill_from_cache,
    }
}

#[cfg(test)]
#[path = "neural_engine_admission_tests.rs"]
mod tests;
