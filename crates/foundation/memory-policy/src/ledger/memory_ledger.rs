//! The owner of the limit: the events that change the accounts.
//!
//! Kept-weight capacity is never stored. It is composed from the accounts in
//! front of it each time it is asked for, so it changes only when one of
//! them does: a request starts or ends, the phase changes, the context
//! grows, the limit moves, a layer step measures more MLX working buffers than
//! was known, or a lease is granted or given back. Between those events it
//! does not move, which is what keeps a request from trimming and refilling
//! the same weights.

use thiserror::Error;

use super::accounts::{AccountInputs, LedgerAccounts, compose_accounts};
use super::lease::{LeaseBook, LeaseId, LeasePurpose};
use super::mlx_working_buffers::MlxWorkingBufferMeasurements;
use super::model_shape::ModelMemoryShape;
use super::phase::LedgerPhase;
use super::reconciliation::{HeldMemory, LedgerReconciliation};
use super::system_wired_ceiling::{
    SystemWiredReading, limit_past_system_wired_ceiling_bytes, next_system_wired_reserve_bytes,
    wired_outside_mlx_bytes, with_wired_outside_mlx_bytes,
};
use super::wired_outside_mlx_window::WiredOutsideMlxWindow;

/// A request the ledger cannot carry out.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum MemoryLedgerError {
    #[error("the memory limit must be at least one byte")]
    ZeroLimit,
    #[error("no such lease is held; it was given back already or never granted")]
    UnknownLease,
}

/// One loaded model's memory, by account.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MemoryLedger {
    limit_bytes: u64,
    model_shape: ModelMemoryShape,
    context_bytes: u64,
    neural_engine_wired_bytes: u64,
    phase: LedgerPhase,
    mlx_working_buffers: MlxWorkingBufferMeasurements,
    leases: LeaseBook,
    system_wired_reserve_bytes: u64,
    /// The last reading of the system's wired total and the kernel's wire
    /// limit; `None` before any reading.
    latest_system_wired_reading: Option<(u64, u64)>,
    /// What MLX held at the last accepted system-wired reading; used to detect
    /// an unrefreshed macOS `host_statistics64` sample where `system_wired_bytes`
    /// stayed bit-for-bit identical while MLX allocated or freed memory.
    latest_system_wired_mlx_held_bytes: Option<u64>,
    /// The recent readings of the memory wired outside MLX, so a rise that
    /// lasts no longer than macOS's release lag does not move the reserve.
    wired_outside_mlx_window: WiredOutsideMlxWindow,
    /// Optional tighter stream-slot reserve for an active short prompt that
    /// streams only its routed union with no complete-layer read-ahead.
    prompt_stream_slot_bytes_override: Option<u64>,
}

impl MemoryLedger {
    /// Opens the ledger for a model that has just loaded: idle, no context,
    /// nothing measured.
    pub fn new(limit_bytes: u64, model_shape: ModelMemoryShape) -> Result<Self, MemoryLedgerError> {
        if limit_bytes == 0 {
            return Err(MemoryLedgerError::ZeroLimit);
        }
        Ok(Self {
            limit_bytes,
            model_shape,
            context_bytes: 0,
            neural_engine_wired_bytes: 0,
            phase: LedgerPhase::Idle,
            mlx_working_buffers: MlxWorkingBufferMeasurements::default(),
            leases: LeaseBook::default(),
            system_wired_reserve_bytes: 0,
            latest_system_wired_reading: None,
            latest_system_wired_mlx_held_bytes: None,
            wired_outside_mlx_window: WiredOutsideMlxWindow::default(),
            prompt_stream_slot_bytes_override: None,
        })
    }

    /// Every account as it stands now.
    #[must_use]
    pub fn accounts(&self) -> LedgerAccounts {
        compose_accounts(AccountInputs {
            limit_bytes: self.limit_bytes,
            model_shape: self.model_shape,
            context_bytes: self.context_bytes,
            neural_engine_wired_bytes: self.neural_engine_wired_bytes,
            phase: self.phase,
            mlx_working_buffer_reserve: self.mlx_working_buffers.reserve_for(self.phase),
            lease_bytes: self.leases.held_bytes(),
            system_wired_reserve_bytes: self.system_wired_reserve_bytes,
            prompt_stream_slot_bytes_override: self.prompt_stream_slot_bytes_override,
        })
    }

    /// The accounts as they would stand in `phase` with `context_bytes` of
    /// stored state and everything else as it is. A question only: nothing
    /// changes.
    #[must_use]
    pub fn accounts_while(&self, phase: LedgerPhase, context_bytes: u64) -> LedgerAccounts {
        compose_accounts(AccountInputs {
            limit_bytes: self.limit_bytes,
            model_shape: self.model_shape,
            context_bytes,
            neural_engine_wired_bytes: self.neural_engine_wired_bytes,
            phase,
            mlx_working_buffer_reserve: self.mlx_working_buffers.reserve_for(phase),
            lease_bytes: self.leases.held_bytes(),
            system_wired_reserve_bytes: self.system_wired_reserve_bytes,
            prompt_stream_slot_bytes_override: None,
        })
    }

    #[must_use]
    pub const fn phase(&self) -> LedgerPhase {
        self.phase
    }

    #[must_use]
    pub const fn model_shape(&self) -> ModelMemoryShape {
        self.model_shape
    }

    /// Moves the limit. Measurements are kept: one layer's MLX working buffers
    /// does not depend on how much else is in memory.
    pub fn change_limit(&mut self, limit_bytes: u64) -> Result<LedgerAccounts, MemoryLedgerError> {
        if limit_bytes == 0 {
            return Err(MemoryLedgerError::ZeroLimit);
        }
        self.limit_bytes = limit_bytes;
        Ok(self.accounts())
    }

    /// Updates the live wired footprint of active Apple Neural Engine programs
    /// and IOSurfaces governed under this ceiling (#3002).
    ///
    /// Excluded from MLX active-memory reconciliation because Core ML wires
    /// ANE programs outside MLX's Metal allocator, while still deducting from
    /// `astro_expert_cache` capacity and `unassigned_bytes` so combined wired
    /// memory stays under the configured ceiling.
    pub fn set_neural_engine_wired_bytes(
        &mut self,
        neural_engine_wired_bytes: u64,
    ) -> LedgerAccounts {
        self.neural_engine_wired_bytes = neural_engine_wired_bytes;
        self.accounts()
    }

    /// A request starts with this much stored state to hold.
    pub fn start_request(&mut self, context_bytes: u64) -> LedgerAccounts {
        self.start_request_with_prompt_stream_slot_bytes(context_bytes, None)
    }

    /// A request starts with this much stored state to hold and an optional
    /// tighter stream-slot reserve for a prompt that streams only routed
    /// experts instead of two complete layers.
    pub fn start_request_with_prompt_stream_slot_bytes(
        &mut self,
        context_bytes: u64,
        prompt_stream_slot_bytes: Option<u64>,
    ) -> LedgerAccounts {
        self.context_bytes = context_bytes;
        self.prompt_stream_slot_bytes_override = prompt_stream_slot_bytes;
        self.accounts()
    }

    /// The stored state is now exactly this, by the engine's own count.
    pub fn settle_context(&mut self, context_bytes: u64) -> LedgerAccounts {
        self.context_bytes = context_bytes;
        self.accounts()
    }

    /// The stored state grows, as it does while a reply is written.
    pub fn grow_context(&mut self, additional_context_bytes: u64) -> LedgerAccounts {
        self.context_bytes = self.context_bytes.saturating_add(additional_context_bytes);
        self.accounts()
    }

    /// The request is over. Whatever stored state outlives it, such as a
    /// prefix kept for the next turn, stays on the context account.
    pub fn finish_request(&mut self, retained_context_bytes: u64) -> LedgerAccounts {
        self.context_bytes = retained_context_bytes;
        self.phase = LedgerPhase::Idle;
        self.prompt_stream_slot_bytes_override = None;
        self.accounts()
    }

    /// The model moves between idle, reading a prompt and writing a reply.
    pub fn enter_phase(&mut self, phase: LedgerPhase) -> LedgerAccounts {
        self.phase = phase;
        if !matches!(phase, LedgerPhase::ReadingPrompt { .. }) {
            self.prompt_stream_slot_bytes_override = None;
        }
        self.accounts()
    }

    /// One layer step of `phase` needed this many MLX working buffers. A step
    /// that hit the limit reports at least what it reached, so the next
    /// attempt is planned around the larger number.
    pub fn record_mlx_working_buffers(
        &mut self,
        phase: LedgerPhase,
        observed_mlx_working_buffer_bytes: u64,
    ) -> LedgerAccounts {
        self.mlx_working_buffers
            .record(phase, observed_mlx_working_buffer_bytes);
        self.accounts()
    }

    /// Moves the system wired reserve after a reading of the memory macOS
    /// has wired across the whole system.
    pub fn observe_system_wired(&mut self, reading: SystemWiredReading) -> LedgerAccounts {
        // macOS `host_statistics64` refreshes `wire_count` lazily (~500-1000 ms
        // under load). When `system_wired_bytes` is bit-for-bit identical to
        // the previous sample while `mlx_held_bytes` moved, subtracting the new
        // MLX total from the stale kernel total produces `-delta(mlx_held)` as
        // phantom changes in `wired_outside_mlx`: an MLX growth drops the
        // reserve and creates phantom capacity, which then explodes into
        // whole-table evictions when the kernel counter refreshes a second
        // later. Skip stale samples until the kernel counter ticks.
        if let (Some((previous_wired_bytes, _)), Some(previous_mlx_held_bytes)) = (
            self.latest_system_wired_reading,
            self.latest_system_wired_mlx_held_bytes,
        ) && reading.system_wired_bytes == previous_wired_bytes
            && reading.mlx_held_bytes != previous_mlx_held_bytes
        {
            return self.accounts();
        }
        // Both terms see the steady reading: a release's inflated readings
        // would otherwise still grow the reserve through the over-the-line
        // term.
        let steady_wired_outside_mlx_bytes = self.wired_outside_mlx_window.observe(
            reading.reading_milliseconds,
            wired_outside_mlx_bytes(reading),
        );
        let steady_reading = with_wired_outside_mlx_bytes(reading, steady_wired_outside_mlx_bytes);
        // What the limit cannot give is not carried forward, or a reserve
        // run up on a small limit would take many readings to come down.
        self.system_wired_reserve_bytes = next_system_wired_reserve_bytes(
            self.system_wired_reserve_bytes,
            steady_reading.system_wired_bytes,
            steady_reading.system_wire_limit_bytes,
        )
        .max(limit_past_system_wired_ceiling_bytes(
            self.limit_bytes,
            steady_reading,
        ))
        .min(self.limit_bytes);
        self.latest_system_wired_reading =
            Some((reading.system_wired_bytes, reading.system_wire_limit_bytes));
        self.latest_system_wired_mlx_held_bytes = Some(reading.mlx_held_bytes);
        self.accounts()
    }

    /// The last reading of the system's wired total and the kernel's wire
    /// limit, in that order.
    #[must_use]
    pub const fn latest_system_wired_reading(&self) -> Option<(u64, u64)> {
        self.latest_system_wired_reading
    }

    /// The memory wired outside MLX at the last reading, as read (before
    /// the two-reading rule); `None` before any reading.
    #[must_use]
    pub fn latest_wired_outside_mlx_bytes(&self) -> Option<u64> {
        self.wired_outside_mlx_window
            .latest_wired_outside_mlx_bytes()
    }

    /// When the last wired reading was made, in milliseconds on the
    /// reading's monotonic clock; `None` before any reading.
    #[must_use]
    pub fn latest_wired_reading_milliseconds(&self) -> Option<u64> {
        self.wired_outside_mlx_window.latest_reading_milliseconds()
    }

    /// Sets memory aside for a need outside the normal pattern.
    pub fn grant_lease(
        &mut self,
        purpose: LeasePurpose,
        lease_bytes: u64,
    ) -> (LeaseId, LedgerAccounts) {
        let lease_id = self.leases.grant(purpose, lease_bytes);
        (lease_id, self.accounts())
    }

    /// The need is over; its bytes return to the remainder.
    pub fn give_back_lease(
        &mut self,
        lease_id: LeaseId,
    ) -> Result<LedgerAccounts, MemoryLedgerError> {
        if self.leases.give_back(lease_id).is_none() {
            return Err(MemoryLedgerError::UnknownLease);
        }
        Ok(self.accounts())
    }

    /// A redone layer step fitted and was measured: its headroom lease goes
    /// back and the measurement is recorded, as one event.
    ///
    /// They are one event because the order matters. With the measurement
    /// recorded while the headroom was still held, both counted against the
    /// limit for a moment, and the first simulated redo gave back twice the
    /// weights it needed to.
    pub fn settle_redone_step(
        &mut self,
        headroom_lease: LeaseId,
        phase: LedgerPhase,
        observed_mlx_working_buffer_bytes: u64,
    ) -> Result<LedgerAccounts, MemoryLedgerError> {
        if self.leases.give_back(headroom_lease).is_none() {
            return Err(MemoryLedgerError::UnknownLease);
        }
        Ok(self.record_mlx_working_buffers(phase, observed_mlx_working_buffer_bytes))
    }

    /// Compares what the ledger expects in memory with one MLX reading.
    /// MLX working buffers are absent on purpose: at a layer boundary the step is
    /// over and its MLX working buffers have been released. A redo's headroom is
    /// absent too: it is room set aside, not memory anything holds.
    #[must_use]
    pub fn reconcile(
        &self,
        held_memory: HeldMemory,
        actual_active_bytes: u64,
    ) -> LedgerReconciliation {
        let expected_active_bytes = self
            .model_shape
            .core_weight_bytes
            .saturating_add(held_memory.context_bytes)
            .saturating_add(held_memory.kept_weight_bytes)
            .saturating_add(held_memory.stream_slot_bytes)
            .saturating_add(held_memory.prefill_workspace_bytes)
            .saturating_add(self.leases.allocated_bytes());
        LedgerReconciliation::new(
            expected_active_bytes,
            actual_active_bytes,
            held_memory.kept_weight_bytes,
            self.accounts().kept_weight_capacity_bytes,
        )
    }
}

#[cfg(test)]
#[path = "memory_ledger_tests.rs"]
mod tests;
