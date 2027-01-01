//! What the engine says about each capacity it applies to the
//! `astro_expert_cache`: which account took room back when experts are given
//! back, and, while a reply is recorded, the capacity moment the replay lab
//! serves the reply under.

use memory_policy::ledger::{KeptWeightCapacity, MemoryGovernor};

use crate::qwen3_5_text::model::Qwen3_5Model;

impl Qwen3_5Model {
    /// Says which account took the room back when the `astro_expert_cache`
    /// gives experts back. The capacity is the limit less every need, so
    /// comparing two of these lines names the need that grew; without them a
    /// table dropped and read again a few tokens later cannot be explained.
    pub(in crate::qwen3_5_text::model) fn report_released_experts(
        &self,
        capacity: KeptWeightCapacity,
        released_expert_bytes: u64,
    ) {
        let accounts = self
            .governed_memory
            .governor
            .try_borrow()
            .ok()
            .and_then(|memory_governor| memory_governor.as_ref().map(MemoryGovernor::accounts));
        let Some(accounts) = accounts else {
            tracing::info!(
                kept_weight_capacity_bytes = capacity.bytes(),
                released_expert_bytes,
                "the astro_expert_cache gave back what its new capacity no longer holds"
            );
            return;
        };
        tracing::info!(
            kept_weight_capacity_bytes = capacity.bytes(),
            released_expert_bytes,
            limit_bytes = accounts.limit_bytes,
            core_weight_bytes = accounts.core_weight_bytes,
            context_bytes = accounts.context_bytes,
            mlx_working_buffer_bytes = accounts.mlx_working_buffer_bytes,
            mlx_buffer_cache_bytes = accounts.mlx_buffer_cache_bytes,
            system_wired_reserve_bytes = accounts.system_wired_reserve_bytes,
            stream_slot_bytes = accounts.stream_slot_bytes,
            lease_bytes = accounts.lease_bytes,
            margin_bytes = accounts.margin_bytes,
            "the astro_expert_cache gave back what its new capacity no longer holds"
        );
    }

    /// Keeps this capacity for a reply being recorded, with what the reserve
    /// for macOS's wired line was computed from.
    pub(in crate::qwen3_5_text::model) fn note_capacity_moment(
        &self,
        capacity: KeptWeightCapacity,
        released_expert_bytes: u64,
    ) {
        let Ok(memory_governor) = self.governed_memory.governor.try_borrow() else {
            return;
        };
        let Some(memory_governor) = memory_governor.as_ref() else {
            return;
        };
        let accounts = memory_governor.accounts();
        let capacity_moment = memory_policy::astro_expert_cache_model::CapacityMoment {
            reply_token_index: 0,
            kept_expert_capacity_bytes: capacity.bytes(),
            system_wired_reserve_bytes: accounts.system_wired_reserve_bytes,
            wired_outside_mlx_bytes: memory_governor
                .latest_wired_outside_mlx_bytes()
                .unwrap_or(0),
            wired_reading_milliseconds: memory_governor
                .latest_wired_reading_milliseconds()
                .unwrap_or(0),
            limit_bytes: accounts.limit_bytes,
            system_wire_limit_bytes: match memory_governor.latest_system_wired_reading() {
                Some((_, system_wire_limit_bytes)) => system_wire_limit_bytes,
                None => 0,
            },
            released_expert_bytes,
        };
        if let Ok(mut route_observation) = self.route_observation.try_borrow_mut() {
            route_observation.note_capacity_moment(capacity_moment);
        }
    }

    /// Startup placement derived directly from this model's open memory
    /// governor accounts across both prompt reading and reply writing
    /// (issue #2679). Returns `None` before the governor has opened.
    #[must_use]
    pub fn startup_engine_placement(
        &self,
        prompt_span_token_count: u32,
    ) -> Option<crate::qwen3_5_text::EnginePlacement> {
        let memory_governor = self.governed_memory.governor.borrow();
        memory_governor
            .as_ref()
            .map(|governor| governor.startup_engine_placement(prompt_span_token_count))
    }

    /// The prompt chunk token span last probed at load for MLX working
    /// buffers, if any probe succeeded.
    #[must_use]
    pub fn probed_prompt_layer_span_token_count(&self) -> Option<u32> {
        self.probed_prompt_layer_mlx_working_buffers
            .get()
            .map(|probed| probed.span_token_count)
    }

    /// Evaluates how many parallel serving slots (`1..=8`) this model's
    /// `MemoryGovernor` can admit without starving `astro_expert_cache` (#3093).
    #[must_use]
    pub fn evaluate_parallel_slot_budget(
        &self,
        requested_parallel_slots: Option<u8>,
        per_slot_decoder_state_bytes: u64,
    ) -> Option<memory_policy::parallel_slots::ParallelSlotBudgetDecision> {
        let memory_governor = self.governed_memory.governor.borrow();
        let governor = memory_governor.as_ref()?;
        let model_shape = self.memory_ledger_shape();
        let writing_reply_accounts =
            governor.accounts_while(memory_policy::ledger::LedgerPhase::WritingReply, 0);
        // Protect at least 80% of the streaming `astro_expert_cache` capacity
        // when the model is not fully resident.
        let minimum_astro_expert_cache_bytes = if self.astro_expert_cache.is_some()
            && !writing_reply_accounts.keeps_every_weight(&model_shape)
        {
            writing_reply_accounts
                .kept_weight_capacity_bytes
                .saturating_mul(4)
                / 5
        } else {
            0
        };
        Some(
            memory_policy::parallel_slots::evaluate_parallel_slot_budget(
                memory_policy::parallel_slots::ParallelSlotBudgetInputs {
                    requested_parallel_slots,
                    model_shape,
                    writing_reply_accounts,
                    per_slot_decoder_state_bytes,
                    minimum_astro_expert_cache_bytes,
                },
            ),
        )
    }

    /// Maximum total `astro_decoder_state_cache` bytes the idle retained turn
    /// session pool may hold under the current memory ceiling (#3093).
    #[must_use]
    pub fn maximum_retained_idle_context_bytes(&self) -> u64 {
        let memory_governor = self.governed_memory.governor.borrow();
        let Some(governor) = memory_governor.as_ref() else {
            return 0;
        };
        let idle_accounts = governor.accounts_while(memory_policy::ledger::LedgerPhase::Idle, 0);
        if idle_accounts.shortfall_bytes > 0 {
            return 0;
        }
        if self.astro_expert_cache.is_some() {
            idle_accounts.kept_weight_capacity_bytes / 2
        } else {
            let model_shape = self.memory_ledger_shape();
            if idle_accounts.keeps_every_weight(&model_shape) {
                idle_accounts.unassigned_bytes / 2
            } else {
                idle_accounts.kept_weight_capacity_bytes / 2
            }
        }
    }

    /// Whether retaining `retained_context_bytes` of idle live decoder state
    /// leaves enough room under the active ceiling without starving expert
    /// streaming. When the model is sparse, we check against the measured idle
    /// kept-weight room (so retaining context never drops below the streaming
    /// floor); resident models check directly against the governor ceiling.
    #[must_use]
    pub fn can_retain_idle_context_bytes(&self, retained_context_bytes: u64) -> bool {
        if retained_context_bytes == 0 {
            return false;
        }
        let memory_governor = self.governed_memory.governor.borrow();
        let Some(memory_governor) = memory_governor.as_ref() else {
            return false;
        };
        // Evaluated before `finish_request` transitions the ledger back to
        // `LedgerPhase::Idle`, so query hypothetical idle accounts directly.
        let idle_accounts = memory_governor.accounts_while(
            memory_policy::ledger::LedgerPhase::Idle,
            retained_context_bytes,
        );
        if idle_accounts.shortfall_bytes > 0 {
            return false;
        }
        if self.astro_expert_cache.is_some() {
            let zero_context_room = memory_governor
                .accounts_while(memory_policy::ledger::LedgerPhase::Idle, 0)
                .kept_weight_capacity_bytes;
            return retained_context_bytes <= zero_context_room / 2;
        }
        let reading_accounts = memory_governor.accounts_while(
            memory_policy::ledger::LedgerPhase::ReadingPrompt {
                span_token_count: 1,
            },
            retained_context_bytes,
        );
        reading_accounts.shortfall_bytes == 0
    }
}
