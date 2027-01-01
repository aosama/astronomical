//! Step-measurement, redo, and request-end reconciliation against the memory
//! governor (split from `memory_governance.rs`).

use memory_policy::ledger::{HeldMemory, LedgerPhase, MeasuredStep};
use text_generation::model::memory_breakdown::TextModelMemoryOwnership;

use crate::qwen3_5_text::MemoryPhase;
use crate::qwen3_5_text::model::Qwen3_5Model;
use crate::qwen3_5_text::model::memory_governance::CompletedForwardMemoryReadings;
use crate::qwen3_5_text::model::memory_governance_helpers::{ledger_phase_for, log_ledger_reading};

impl Qwen3_5Model {
    /// A prompt begins to be read one layer at a time: samples what is held
    /// so each layer can be measured as its own step.
    pub fn begin_prompt_layer_measurement(&self) {
        let governed_memory = &self.governed_memory;
        governed_memory.prompt_layer_boundary_active_bytes.set(None);
        if self.astro_expert_cache.is_none() || governed_memory.governor.borrow().is_none() {
            return;
        }
        let Ok(memory_snapshot) = self.runtime.memory_snapshot() else {
            return;
        };
        if self.runtime.reset_peak_memory().is_err() {
            return;
        }
        governed_memory
            .prompt_layer_boundary_active_bytes
            .set(Some(memory_snapshot.active_memory_bytes() as u64));
    }

    /// What MLX holds now, with the peak of the forward in flight.
    pub fn memory_snapshot_with_forward_peak(
        &self,
    ) -> Result<runtime_integration::MlxMemorySnapshot, runtime_integration::MlxRuntimeError> {
        Ok(self
            .runtime
            .memory_snapshot()?
            .with_peak_at_least(self.governed_memory.largest_prompt_layer_peak_bytes.get()))
    }

    /// Resets the forward peak and layer-by-layer measurement markers.
    pub fn begin_measuring_a_new_forward(&self) {
        self.governed_memory.begin_measuring_a_new_forward();
    }

    /// The prompt has stopped being read, finished or not.
    pub fn end_prompt_layer_measurement(&self) {
        self.governed_memory.end_prompt_layer_measurement();
    }

    /// One layer has finished every span of the prompt: measures it as one
    /// step, compares the ledger with MLX at this boundary, and applies the
    /// capacity the governor answers with.
    pub fn govern_completed_prompt_layer(
        &self,
        pages_in_hand: crate::qwen3_5_text::model::held_prompt_expert_layer::ExpertPagesInHandBytes,
        context_bytes: u64,
        prefill_workspace_bytes: u64,
    ) {
        let governed_memory = &self.governed_memory;
        let Some(active_bytes_before_layer) =
            governed_memory.prompt_layer_boundary_active_bytes.get()
        else {
            return;
        };
        let Ok(memory_snapshot) = self.runtime.memory_snapshot() else {
            return;
        };
        let active_bytes_after_layer = memory_snapshot.active_memory_bytes() as u64;
        let step_verdict = {
            let mut memory_governor = governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            let ledger_phase = memory_governor.phase();
            if !matches!(ledger_phase, LedgerPhase::ReadingPrompt { .. }) {
                return;
            }
            let total_context_bytes = self.total_governed_context_bytes(context_bytes);
            let context_growth_bytes =
                total_context_bytes.saturating_sub(memory_governor.accounts().context_bytes);
            if context_growth_bytes > 0 {
                let _ = memory_governor.grow_context(context_growth_bytes);
            }
            let measured_step = MeasuredStep {
                phase: ledger_phase,
                held_memory: HeldMemory {
                    context_bytes: total_context_bytes,
                    kept_weight_bytes: self.held_expert_payload_bytes(),
                    stream_slot_bytes: pages_in_hand.read_ahead_bytes,
                    prefill_workspace_bytes,
                },
                in_flight_weight_bytes: pages_in_hand
                    .held_bytes
                    .saturating_add(pages_in_hand.read_ahead_bytes)
                    .saturating_add(pages_in_hand.operation_local_streamed_bytes),
                active_bytes_before_step: active_bytes_before_layer,
                active_bytes_after_step: active_bytes_after_layer,
                peak_bytes_during_step: memory_snapshot.peak_memory_bytes() as u64,
            };
            match governed_memory.pending_redo_attempt.borrow_mut().take() {
                Some(redo_attempt) => {
                    memory_governor.complete_redone_step(redo_attempt, measured_step)
                }
                None => memory_governor.complete_step(measured_step),
            }
        };
        governed_memory
            .prompt_layer_boundary_active_bytes
            .set(Some(active_bytes_after_layer));
        governed_memory.measured_forward_layer_by_layer.set(true);
        governed_memory.largest_prompt_layer_peak_bytes.set(
            governed_memory
                .largest_prompt_layer_peak_bytes
                .get()
                .max(memory_snapshot.peak_memory_bytes()),
        );
        let _ = self.runtime.reset_peak_memory();
        self.apply_kept_weight_capacity(step_verdict.capacity);
    }

    /// One forward completed and was measured.
    pub fn govern_completed_forward(&self, forward_readings: CompletedForwardMemoryReadings) {
        let Some(ledger_phase) = ledger_phase_for(
            forward_readings.memory_phase,
            forward_readings.forward_token_count,
        ) else {
            return;
        };
        if self
            .governed_memory
            .measured_forward_layer_by_layer
            .replace(false)
        {
            self.give_back_publication_workspace_after_forward();
            return;
        }
        let held_dense_stream_slot_bytes = 0_u64;
        let total_context_bytes =
            self.total_governed_context_bytes(forward_readings.live_context_state_payload_bytes);
        let measured_step = MeasuredStep {
            phase: ledger_phase,
            held_memory: HeldMemory {
                context_bytes: total_context_bytes,
                kept_weight_bytes: self.held_expert_payload_bytes(),
                stream_slot_bytes: held_dense_stream_slot_bytes,
                prefill_workspace_bytes: 0,
            },
            in_flight_weight_bytes: self
                .memory_ledger_shape()
                .stream_slot_bytes_for(ledger_phase)
                .saturating_sub(held_dense_stream_slot_bytes),
            active_bytes_before_step: forward_readings.active_bytes_before_forward,
            active_bytes_after_step: forward_readings.active_bytes_after_forward,
            peak_bytes_during_step: forward_readings.peak_bytes_during_forward,
        };
        let pending_redo_attempt = self
            .governed_memory
            .pending_redo_attempt
            .borrow_mut()
            .take();
        let step_verdict = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            self.give_back_publication_workspace(memory_governor);
            let context_growth_bytes =
                total_context_bytes.saturating_sub(memory_governor.accounts().context_bytes);
            if context_growth_bytes > 0 {
                let _ = memory_governor.grow_context(context_growth_bytes);
            }
            match pending_redo_attempt {
                Some(redo_attempt) => {
                    memory_governor.complete_redone_step(redo_attempt, measured_step)
                }
                None => memory_governor.complete_step(measured_step),
            }
        };
        log_ledger_reading(ledger_phase, &step_verdict.reading);
        self.apply_kept_weight_capacity(step_verdict.capacity);
    }

    /// A forward hit the limit. Leases room for another attempt, or returns
    /// `false` once the attempts are spent.
    pub fn govern_redo_after_memory_failure(
        &self,
        memory_phase: MemoryPhase,
        known_shortfall_bytes: u64,
    ) -> bool {
        let Some(ledger_phase) = self.current_ledger_phase(memory_phase) else {
            return false;
        };
        let failed_attempt = self
            .governed_memory
            .pending_redo_attempt
            .borrow_mut()
            .take();
        let redo = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return false;
            };
            memory_governor.begin_redo(ledger_phase, failed_attempt, known_shortfall_bytes)
        };
        let Some((redo_attempt, capacity)) = redo else {
            return false;
        };
        tracing::warn!(
            attempt_number = redo_attempt.attempt_number(),
            leased_room_bytes = redo_attempt.headroom_bytes(),
            kept_weight_capacity_bytes = capacity.bytes(),
            "a forward hit the memory limit; redoing it with more room"
        );
        *self.governed_memory.pending_redo_attempt.borrow_mut() = Some(redo_attempt);
        self.apply_kept_weight_capacity(capacity);
        true
    }

    /// The phase the governor is in, when it matches `memory_phase`.
    pub(in crate::qwen3_5_text::model) fn current_ledger_phase(
        &self,
        memory_phase: MemoryPhase,
    ) -> Option<LedgerPhase> {
        self.governed_memory.current_ledger_phase(memory_phase)
    }

    /// The request is over. A redo left unsettled gives its room back; any
    /// retained live turn session context stays accounted in the ledger.
    pub fn govern_request_end(&self, request_id: u64, retained_context_bytes: u64) {
        let abandoned_redo_attempt = self
            .governed_memory
            .pending_redo_attempt
            .borrow_mut()
            .take();
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            if let Some(redo_attempt) = abandoned_redo_attempt {
                let _ = memory_governor.abandon_redo(redo_attempt);
            }
            self.governed_memory
                .give_back_all_request_leases(memory_governor);
            self.set_retained_idle_context_bytes(retained_context_bytes);
            let _ = memory_governor
                .set_neural_engine_wired_bytes(self.base.active_neural_engine_wired_bytes());
            if let Some(ledger_reading) = memory_governor.latest_reading() {
                tracing::info!(
                    request_id,
                    retained_context_bytes,
                    observed_step_count = ledger_reading.observed_step_count,
                    largest_unaccounted_bytes = ledger_reading.largest_unaccounted_bytes,
                    largest_overcounted_bytes = ledger_reading.largest_overcounted_bytes,
                    lowest_kept_share_while_reading_permille =
                        ?ledger_reading.lowest_kept_share_while_reading_permille,
                    overflow_count = ledger_reading.overflow_count,
                    redo_attempt_count = ledger_reading.redo_attempt_count,
                    "the memory governor closed one request"
                );
            }
            memory_governor.finish_request(retained_context_bytes)
        };
        self.apply_kept_weight_capacity(capacity);
    }
}
