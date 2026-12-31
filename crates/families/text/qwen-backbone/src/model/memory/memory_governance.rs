//! This engine's side of the memory governor lifecycle (issue #2221).
//!
//! Generic state and policy helpers live in `astro_expert_cache::governance`;
//! step measurement and redo reconciliation live in `memory_reconciliation`.

pub use ::astro_expert_cache::governance::{CompletedForwardMemoryReadings, GovernedMemory};
use memory_policy::ledger::{
    KeptWeightCapacity, LedgerPhase, LedgerReading, MemoryGovernor, ModelMemoryShape,
};

use crate::model::Qwen3_5Model;
use crate::model::memory_governance_helpers::{ExpertTableTrim, larger_of_what_was_measured};
use crate::model::model_memory_shape::{dense_model_memory_shape, sparse_model_memory_shape};

impl Qwen3_5Model {
    /// What this model occupies and could keep, from the geometry measured
    /// at load.
    pub(in crate::model) fn memory_ledger_shape(&self) -> ModelMemoryShape {
        let model_geometry = self.geometry_with_drafting_head(self.memory_facts().model_geometry());
        match self.dense_layer_streamer.as_ref() {
            Some(dense_layer_streamer) => dense_model_memory_shape(
                model_geometry.model_core_payload_bytes,
                dense_layer_streamer.layer_payload_bytes(),
                dense_layer_streamer.streaming_slot_bytes(),
            ),
            None => sparse_model_memory_shape(model_geometry, self.reply_forward_row_count()),
        }
    }

    fn reply_forward_row_count(&self) -> u64 {
        let drafted_row_count = match self.optional_accelerators.draft_runtime.as_deref() {
            Some(draft_runtime) => draft_runtime.tree_options.node_budget as u64,
            None => u64::from(self.mtp_draft_token_count()),
        };
        drafted_row_count.saturating_add(1)
    }

    /// Opens the governor once loading has measured what it can, and gives
    /// the `astro_expert_cache` its first capacity.
    pub fn open_memory_governor(&self) {
        let limit_bytes = self.memory_facts().mlx_active_memory_ceiling_bytes();
        let Ok(mut memory_governor) = MemoryGovernor::new(limit_bytes, self.memory_ledger_shape())
        else {
            tracing::warn!("the memory governor could not open under a zero limit");
            return;
        };
        if let Some(probed_mlx_working_buffers) = self.probed_prompt_layer_mlx_working_buffers.get()
        {
            let _ = memory_governor.record_probe(
                LedgerPhase::ReadingPrompt {
                    span_token_count: probed_mlx_working_buffers.span_token_count,
                },
                probed_mlx_working_buffers.mlx_working_buffer_bytes,
            );
            let _ = memory_governor.record_probe(
                LedgerPhase::WritingReply,
                probed_mlx_working_buffers.reply_token_mlx_working_buffer_bytes,
            );
        }
        let idle_capacity = memory_governor
            .set_neural_engine_wired_bytes(self.base.active_neural_engine_wired_bytes());
        *self.governed_memory.governor.borrow_mut() = Some(memory_governor);
        self.apply_kept_weight_capacity(idle_capacity);
        self.govern_system_wired_memory();
        if let Err(keep_error) = self.keep_dense_layers_the_governor_has_room_for() {
            tracing::warn!(error = %keep_error, "could not keep dense layers at load");
        }
    }

    /// The room a holder that pays to fill itself may fill while no request
    /// runs.
    pub(in crate::model) fn idle_kept_weight_room_bytes(&self) -> Option<u64> {
        let memory_governor = self.governed_memory.governor.borrow();
        let memory_governor = memory_governor.as_ref()?;
        if !matches!(memory_governor.phase(), LedgerPhase::Idle) {
            return None;
        }
        let probed_mlx_working_buffers = self.probed_prompt_layer_mlx_working_buffers.get()?;
        let capacity_while_reading = memory_governor.capacity_while(LedgerPhase::ReadingPrompt {
            span_token_count: probed_mlx_working_buffers.span_token_count,
        });
        Some(
            memory_governor
                .kept_weight_capacity()
                .bytes()
                .min(capacity_while_reading.bytes()),
        )
    }

    /// Tells the `astro_expert_cache` how much it may keep, for every capacity
    /// move the governor makes on its own.
    pub(in crate::model) fn apply_kept_weight_capacity(&self, capacity: KeptWeightCapacity) {
        let is_writing_reply = self.governed_memory.is_writing_reply();
        let trim_mode = if is_writing_reply {
            ExpertTableTrim::PreserveDecodeTables
        } else {
            ExpertTableTrim::WholeTables
        };
        if is_writing_reply
            && self
                .reply_measurement
                .draft_round_costs
                .note_writing_reply_expert_cache_capacity(capacity.bytes())
        {
            self.reply_measurement.draft_policy.borrow_mut().take();
        }
        self.apply_kept_weight_capacity_by(capacity, trim_mode);
    }

    /// The one place the `astro_expert_cache` is told how much it may keep.
    pub(in crate::model) fn apply_kept_weight_capacity_by(
        &self,
        capacity: KeptWeightCapacity,
        expert_table_trim: ExpertTableTrim,
    ) {
        self.give_back_kept_dense_layers_beyond(capacity);
        let Some(astro_expert_cache) = self.astro_expert_cache.as_ref() else {
            return;
        };
        let minimum_decode_slots = crate::minimum_decode_warm_slot_count(
            usize::try_from(self.config.experts_per_token()).unwrap_or(1),
        );
        let released_expert_bytes = match expert_table_trim {
            ExpertTableTrim::WholeTables => astro_expert_cache
                .borrow_mut()
                .set_capacity(capacity.bytes()),
            ExpertTableTrim::PreserveDecodeTables => astro_expert_cache
                .borrow_mut()
                .set_capacity_preserving_decode_tables(
                    &self.runtime,
                    capacity.bytes(),
                    minimum_decode_slots,
                ),
            ExpertTableTrim::KeepEachLayersHotExperts => astro_expert_cache
                .borrow_mut()
                .set_capacity_keeping_hot_experts(&self.runtime, capacity.bytes()),
        }
        .released_payload_bytes();
        if released_expert_bytes > 0 {
            self.report_released_experts(capacity, released_expert_bytes);
        }
        self.sync_ngram_macos_file_cache_policy();
        self.note_capacity_moment(capacity, released_expert_bytes);
    }

    /// The capacity the `astro_expert_cache` has now.
    pub fn kept_expert_capacity_bytes(&self) -> u64 {
        self.astro_expert_cache
            .as_ref()
            .map_or(0, |astro_expert_cache| {
                astro_expert_cache.borrow().capacity_bytes()
            })
    }

    /// A request starts reading a prompt of `prompt_token_count` tokens in
    /// spans of at most `span_token_count`.
    pub fn govern_request_start(&self, prompt_token_count: u64, span_token_count: u32) {
        self.begin_measuring_a_new_forward();
        let model_geometry = self.memory_facts().model_geometry();
        let prompt_context_bytes = self.total_governed_context_bytes(
            prompt_token_count.saturating_mul(model_geometry.sequence_state_bytes_per_token),
        );
        let prompt_stream_slot_bytes =
            self.short_prompt_stream_slot_bytes(prompt_token_count, model_geometry);
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            self.follow_installed_limit(memory_governor);
            let _ = memory_governor
                .set_neural_engine_wired_bytes(self.base.active_neural_engine_wired_bytes());
            self.give_back_prompt_mlx_buffer_cache_headroom_lease(memory_governor);
            let initial_capacity = memory_governor.start_request_with_prompt_stream_slot_bytes(
                LedgerPhase::ReadingPrompt { span_token_count },
                prompt_context_bytes,
                prompt_stream_slot_bytes,
            );
            if prompt_stream_slot_bytes.is_none() {
                self.lease_prompt_read_ahead_mlx_buffer_cache_headroom(
                    memory_governor,
                    initial_capacity,
                    model_geometry.largest_complete_expert_layer_bytes,
                )
            } else {
                initial_capacity
            }
        };
        self.apply_kept_weight_capacity(capacity);
    }

    /// The prompt is read and the reply begins.
    pub fn govern_reply_start(&self) {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            self.give_back_prompt_mlx_buffer_cache_headroom_lease(memory_governor);
            memory_governor.enter_phase(LedgerPhase::WritingReply)
        };
        self.apply_kept_weight_capacity(capacity);
    }

    /// The limit moved while the model is loaded.
    pub fn govern_limit_change(&self) {
        let capacity = {
            let mut memory_governor = self.governed_memory.governor.borrow_mut();
            let Some(memory_governor) = memory_governor.as_mut() else {
                return;
            };
            self.follow_installed_limit(memory_governor);
            memory_governor.kept_weight_capacity()
        };
        self.apply_kept_weight_capacity_by(capacity, ExpertTableTrim::KeepEachLayersHotExperts);
    }

    pub(in crate::model) fn follow_installed_limit(&self, memory_governor: &mut MemoryGovernor) {
        let installed_limit_bytes = self.memory_facts().mlx_active_memory_ceiling_bytes();
        if installed_limit_bytes != memory_governor.accounts().limit_bytes {
            let _ = memory_governor.change_limit(installed_limit_bytes);
        }
    }

    /// The governor's accounts in the shape the status breakdown composes
    /// against.
    pub fn memory_reserve_snapshot_from_governor(
        &self,
        held_expert_payload_bytes: u64,
    ) -> Option<crate::memory::MemoryReserveSnapshot> {
        let memory_governor = self.governed_memory.governor.borrow();
        let accounts = memory_governor.as_ref()?.accounts();
        let kept_core_layer_bytes = self
            .reclaimable_retained_payload_bytes()
            .saturating_sub(held_expert_payload_bytes);
        let mut budget_snapshot =
            crate::memory::MemoryReserveSnapshot::from_ledger_accounts(&accounts);
        budget_snapshot.model_core_payload_bytes = budget_snapshot
            .model_core_payload_bytes
            .saturating_add(kept_core_layer_bytes);
        budget_snapshot.retained_expert_budget_bytes = budget_snapshot
            .retained_expert_budget_bytes
            .saturating_sub(kept_core_layer_bytes);
        Some(budget_snapshot)
    }

    /// The `mlx_working_buffers` one prompt step needs, as far as measured.
    pub fn measured_prompt_mlx_working_buffer_bytes(&self) -> Option<u64> {
        let probed_mlx_working_buffer_bytes = self
            .probed_prompt_layer_mlx_working_buffers
            .get()
            .map(|probed_mlx_working_buffers| probed_mlx_working_buffers.mlx_working_buffer_bytes);
        let largest_measured_step_bytes = self
            .latest_memory_ledger_reading()
            .map(|ledger_reading| ledger_reading.largest_reading_step_peak_beyond_held_bytes)
            .filter(|largest_step_bytes| *largest_step_bytes > 0);
        larger_of_what_was_measured(probed_mlx_working_buffer_bytes, largest_measured_step_bytes)
    }

    /// Steps that hit the limit and redo attempts made since load.
    pub fn memory_redo_counts(&self) -> (u64, u64) {
        self.governed_memory.memory_redo_counts()
    }

    pub fn latest_memory_ledger_reading(&self) -> Option<LedgerReading> {
        self.governed_memory.latest_memory_ledger_reading()
    }
}

#[cfg(test)]
#[path = "memory_governance_tests.rs"]
mod tests;
