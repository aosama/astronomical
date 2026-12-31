//! The memory governor handle and between-event lease/measurement state
//! owned by a served model.

use std::cell::{Cell, RefCell};

use engine_core::memory::MemoryPhase;
use memory_policy::ledger::{LeaseId, LedgerPhase, LedgerReading, MemoryGovernor, RedoAttempt};

/// One completed forward's memory readings, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct CompletedForwardMemoryReadings {
    pub memory_phase: MemoryPhase,
    pub forward_token_count: usize,
    pub live_context_state_payload_bytes: u64,
    pub active_bytes_before_forward: u64,
    pub active_bytes_after_forward: u64,
    pub peak_bytes_during_forward: u64,
}

/// The memory governor and what an engine holds from it between events.
#[derive(Debug, Default)]
pub struct GovernedMemory {
    /// Room set aside for a drafter while it loads; zero once it is hosted
    /// and its own measured weights are counted instead.
    pub drafter_load_reserve_bytes: Cell<u64>,
    /// The owner of this model's memory ledger, opened once loading has
    /// measured what it can.
    pub governor: RefCell<Option<MemoryGovernor>>,
    /// The redo a forward that hit the limit is being retried under, until
    /// the retried forward is measured or the request ends.
    pub pending_redo_attempt: RefCell<Option<RedoAttempt>>,
    /// Room leased for publishing `astro_ssd_prompt_cache` blocks, until the
    /// next forward completes.
    pub publication_workspace_lease: Cell<Option<LeaseId>>,
    /// Room leased for blocks read back from the `astro_ssd_prompt_cache`,
    /// until they have joined the request's stored state.
    pub restore_workspace_lease: Cell<Option<LeaseId>>,
    /// Room leased for bounded offloaded sparse KV pool slabs while
    /// full-history slabs are drained to SSD and released (#3604).
    pub sparse_kv_offload_workspace_lease: Cell<Option<LeaseId>>,
    /// Peak buffered span hidden states and `astro_ssd_prompt_cache` boundary
    /// checkpoints reserved upfront for the in-flight layer-major prefill group.
    pub layer_major_prefill_workspace_lease: Cell<Option<LeaseId>>,
    /// Live visual embedding rows held by active multimodal requests during prefill.
    pub visual_embeddings_workspace_lease: Cell<Option<LeaseId>>,
    /// Resident `astro_decoder_state_cache` bytes held in idle pooled turn
    /// sessions alongside the active request (#3604).
    pub retained_idle_context_bytes: Cell<u64>,
    /// Room leased for `mlx_buffer_cache` during a streamed complete-layer
    /// prompt so async read-ahead does not hit `ClearMlxBufferCacheThenAdmit`
    /// synchronous GPU drains; returned as soon as the reply begins or the
    /// request ends.
    pub prompt_mlx_buffer_cache_headroom_lease: Cell<Option<LeaseId>>,
    /// What MLX held at the last layer boundary of a prompt that is being
    /// measured one layer at a time; `None` outside such a prompt.
    pub prompt_layer_boundary_active_bytes: Cell<Option<u64>>,
    /// Whether the forward in flight was measured one layer at a time, so
    /// it is not measured again as one large step when it completes.
    pub measured_forward_layer_by_layer: Cell<bool>,
    /// The largest peak of the prompt layers measured since the forward in
    /// flight began. Measuring each layer resets MLX's peak counter, so the
    /// forward's own peak has to be kept here.
    pub largest_prompt_layer_peak_bytes: Cell<usize>,
}

impl GovernedMemory {
    /// Total `astro_decoder_state_cache` bytes accounted by the governor:
    /// active request state plus idle pooled turn sessions.
    #[must_use]
    pub fn total_governed_context_bytes(&self, active_context_bytes: u64) -> u64 {
        active_context_bytes.saturating_add(self.retained_idle_context_bytes.get())
    }

    /// Resets per-forward peak and layer-by-layer measurement tracking.
    pub fn begin_measuring_a_new_forward(&self) {
        self.largest_prompt_layer_peak_bytes.set(0);
        self.measured_forward_layer_by_layer.set(false);
    }

    /// Clears the active layer-boundary snapshot when a prompt finishes.
    pub fn end_prompt_layer_measurement(&self) {
        self.prompt_layer_boundary_active_bytes.set(None);
    }

    /// Returns the governor's phase when it matches `memory_phase`.
    #[must_use]
    pub fn current_ledger_phase(&self, memory_phase: MemoryPhase) -> Option<LedgerPhase> {
        let memory_governor = self.governor.borrow();
        let ledger_phase = memory_governor.as_ref()?.phase();
        match (memory_phase, ledger_phase) {
            (MemoryPhase::Prefill, LedgerPhase::ReadingPrompt { .. })
            | (MemoryPhase::Decode, LedgerPhase::WritingReply) => Some(ledger_phase),
            _ => None,
        }
    }

    /// Returns `(overflow_count, redo_attempt_count)` recorded since load.
    #[must_use]
    pub fn memory_redo_counts(&self) -> (u64, u64) {
        self.governor
            .borrow()
            .as_ref()
            .map_or((0, 0), |memory_governor| {
                (
                    memory_governor.overflow_count(),
                    memory_governor.redo_attempt_count(),
                )
            })
    }

    /// Returns the governor's most recent completed-forward ledger reading.
    #[must_use]
    pub fn latest_memory_ledger_reading(&self) -> Option<LedgerReading> {
        self.governor
            .borrow()
            .as_ref()
            .and_then(MemoryGovernor::latest_reading)
    }

    /// Records whether the governor is currently in `LedgerPhase::WritingReply`.
    #[must_use]
    pub fn is_writing_reply(&self) -> bool {
        self.governor
            .try_borrow()
            .ok()
            .and_then(|governor| governor.as_ref().map(MemoryGovernor::phase))
            .is_some_and(|phase| matches!(phase, LedgerPhase::WritingReply))
    }
}
