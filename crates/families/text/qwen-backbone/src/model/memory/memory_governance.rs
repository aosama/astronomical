//! This engine's side of the memory governor (issue #2221).
//!
//! The governor in the policy crate owns the ledger. This file tells it what
//! the engine does (a request starts, the reply begins, a forward was
//! measured, a forward hit the limit, the limit moved, the request ended)
//! and applies the capacity each answer carries. `apply_kept_weight_capacity`
//! is the only place the astro expert cache is told how much it may keep.

use memory_policy::ledger::{
    HeldMemory, KeptWeightCapacity, LedgerPhase, LedgerReading, MeasuredStep, MemoryGovernor,
    ModelMemoryShape,
};

use crate::MemoryPhase;
use crate::model::Qwen3_5Model;
use crate::model::model_memory_shape::{dense_model_memory_shape, sparse_model_memory_shape};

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

/// The memory governor and what this engine holds from it between events.
#[derive(Debug, Default)]
pub struct GovernedMemory {
    /// Room set aside for a drafter while it loads; zero once it is hosted
    /// and its own measured weights are counted instead.
    pub(in crate::model) drafter_load_reserve_bytes: std::cell::Cell<u64>,
    /// The owner of this model's memory ledger, opened once loading has
    /// measured what it can.
    pub(in crate::model) governor: std::cell::RefCell<Option<MemoryGovernor>>,
    /// The redo a forward that hit the limit is being retried under, until
    /// the retried forward is measured or the request ends.
    pub(in crate::model) pending_redo_attempt:
        std::cell::RefCell<Option<memory_policy::ledger::RedoAttempt>>,
    /// Room leased for publishing astro SSD prompt cache blocks, until the next
    /// forward completes.
    pub(in crate::model) publication_workspace_lease:
        std::cell::Cell<Option<memory_policy::ledger::LeaseId>>,
    /// Room leased for blocks read back from the `astro_ssd_prompt_cache`, until they
    /// have joined the request's stored state.
    pub(in crate::model) restore_workspace_lease:
        std::cell::Cell<Option<memory_policy::ledger::LeaseId>>,
    /// Room leased for bounded offloaded sparse KV pool slabs while full-history
    /// slabs are drained to SSD and released (#3604).
    pub(in crate::model) sparse_kv_offload_workspace_lease:
        std::cell::Cell<Option<memory_policy::ledger::LeaseId>>,
    /// Peak buffered span hidden states and `astro_ssd_prompt_cache` boundary
    /// checkpoints reserved upfront for the in-flight layer-major prefill group.
    pub(in crate::model) layer_major_prefill_workspace_lease:
        std::cell::Cell<Option<memory_policy::ledger::LeaseId>>,
    /// Live visual embedding rows held by active multimodal requests during prefill.
    pub(in crate::model) visual_embeddings_workspace_lease:
        std::cell::Cell<Option<memory_policy::ledger::LeaseId>>,
    /// Resident `astro_decoder_state_cache` bytes held in idle pooled turn
    /// sessions alongside the active request (#3604).
    pub(in crate::model) retained_idle_context_bytes: std::cell::Cell<u64>,
    /// Room leased for `mlx_buffer_cache` during a streamed complete-layer
    /// prompt so async read-ahead does not hit `ClearMlxBufferCacheThenAdmit`
    /// synchronous GPU drains; returned as soon as the reply begins or the
    /// request ends.
    pub(in crate::model) prompt_mlx_buffer_cache_headroom_lease:
        std::cell::Cell<Option<memory_policy::ledger::LeaseId>>,
    /// What MLX held at the last layer boundary of a prompt that is being
    /// measured one layer at a time; `None` outside such a prompt.
    pub(in crate::model) prompt_layer_boundary_active_bytes: std::cell::Cell<Option<u64>>,
    /// Whether the forward in flight was measured one layer at a time, so
    /// it is not measured again as one large step when it completes.
    pub(in crate::model) measured_forward_layer_by_layer: std::cell::Cell<bool>,
    /// The largest peak of the prompt layers measured since the forward in
    /// flight began. Measuring each layer resets MLX's peak counter, so the
    /// forward's own peak has to be kept here.
    pub(in crate::model) largest_prompt_layer_peak_bytes: std::cell::Cell<usize>,
}

impl Qwen3_5Model {
    /// What this model occupies and could keep, from the geometry measured
    /// at load.
    pub(in crate::model) fn memory_ledger_shape(&self) -> ModelMemoryShape {
        // A drafting head and a hosted drafter are core weights of either
        // kind of model. Counted for sparse models only, a dense model's
        // drafter (about 1 GB) was in no account and its kept layers were
        // given that room too.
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

    /// Rows one reply forward routes: one token, or a drafted block checked
    /// together (a draft tree's nodes and its anchor, or the prediction
    /// head's drafts and the token before them).
    fn reply_forward_row_count(&self) -> u64 {
        let drafted_row_count = match self.optional_accelerators.draft_runtime.as_deref() {
            Some(draft_runtime) => draft_runtime.tree_options.node_budget as u64,
            None => u64::from(self.mtp_draft_token_count()),
        };
        drafted_row_count.saturating_add(1)
    }

    /// Opens the governor once loading has measured what it can, and gives
    /// the astro expert cache its first capacity.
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
        // The first request's prompt must already fit under macOS's wired
        // line; without a reading it would find out only after crossing it.
        self.govern_system_wired_memory();
        if let Err(keep_error) = self.keep_dense_layers_the_governor_has_room_for() {
            // The layers stream instead, which is still correct.
            tracing::warn!(error = %keep_error, "could not keep dense layers at load");
        }
    }

    /// The room a holder that pays to fill itself may fill while no request
    /// runs: the smaller of the capacity now and the capacity a prompt with
    /// no stored state would leave. `None` during a request, before the
    /// governor opens, and while no prompt step has been measured, since
    /// room nobody measured is not room.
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

    /// Tells the astro expert cache how much it may keep, for every capacity
    /// move the governor makes on its own. Prompt reading and idle handoffs
    /// drop whole layer tables for zero GPU cost; reply writing trims surplus
    /// slots from the widest tables so every layer keeps its warm table for
    /// `in_graph_table_serving`.
    ///
    /// A dense model's kept layers are its kept weights: trailing layers
    /// are given back until what is kept fits.
    pub(in crate::model) fn apply_kept_weight_capacity(&self, capacity: KeptWeightCapacity) {
        let is_writing_reply = self
            .governed_memory
            .governor
            .try_borrow()
            .ok()
            .and_then(|governor| governor.as_ref().map(MemoryGovernor::phase))
            .is_some_and(|phase| matches!(phase, LedgerPhase::WritingReply));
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

    /// The one place the astro expert cache is told how much it may keep.
    fn apply_kept_weight_capacity_by(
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

    /// The capacity the astro expert cache has now.
    pub fn kept_expert_capacity_bytes(&self) -> u64 {
        self.astro_expert_cache
            .as_ref()
            .map_or(0, |astro_expert_cache| {
                astro_expert_cache.borrow().capacity_bytes()
            })
    }

    /// A request starts reading a prompt of `prompt_token_count` tokens in
    /// spans of at most `span_token_count`. The stored state the whole
    /// prompt will occupy is set aside now, so the capacity does not move
    /// again while the prompt is read.
    pub fn govern_request_start(&self, prompt_token_count: u64, span_token_count: u32) {
        // The peak kept for the last request's prompt would otherwise be
        // reported as this request's until its first forward begins.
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

    /// The prompt is read and the reply begins: one token per step needs far
    /// fewer MLX working buffers, so the capacity rises.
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

    /// A prompt begins to be read one layer at a time: samples what is held
    /// so each layer can be measured as its own step. Only an expert model
    /// is measured this way; it waits for each layer anyway.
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
    ///
    /// Measuring a prompt one layer at a time resets MLX's peak counter at
    /// every layer, so a plain snapshot afterwards shows only the last
    /// layer's peak. Every sample the engine reports goes through here, so
    /// what it reports is the forward's peak.
    pub fn memory_snapshot_with_forward_peak(
        &self,
    ) -> Result<runtime_integration::MlxMemorySnapshot, runtime_integration::MlxRuntimeError> {
        Ok(self
            .runtime
            .memory_snapshot()?
            .with_peak_at_least(self.governed_memory.largest_prompt_layer_peak_bytes.get()))
    }

    /// A forward begins: the peak kept from the last one's layers is spent,
    /// and so is the mark that it was measured layer by layer. A prompt that
    /// failed after its first layer otherwise leaves the mark set, and the
    /// next forward, measured as one step, would be skipped.
    pub fn begin_measuring_a_new_forward(&self) {
        self.governed_memory.largest_prompt_layer_peak_bytes.set(0);
        self.governed_memory
            .measured_forward_layer_by_layer
            .set(false);
    }

    /// The prompt has stopped being read, finished or not.
    pub fn end_prompt_layer_measurement(&self) {
        self.governed_memory
            .prompt_layer_boundary_active_bytes
            .set(None);
    }

    /// One layer has finished every span of the prompt: measures it as one
    /// step, compares the ledger with MLX at this boundary, and applies the
    /// capacity the governor answers with. `pages_in_hand` is what the layer
    /// had in flight and what is still being read ahead.
    pub fn govern_completed_prompt_layer(
        &self,
        pages_in_hand: crate::model::held_prompt_expert_layer::ExpertPagesInHandBytes,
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
            // The prompt's stored state was set aside from a per-token
            // figure when the request began. Attention state is allocated a
            // growth step at a time, so what is really held can run a
            // little ahead of that; the account follows what is held.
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
                    kept_weight_bytes: self.reclaimable_retained_payload_bytes(),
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
            // Taken only now: a layer that is not measured must leave the
            // redo waiting for the step that settles it.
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
        // A failed reset only makes the next layer's peak include this one's.
        let _ = self.runtime.reset_peak_memory();
        self.apply_kept_weight_capacity(step_verdict.capacity);
    }

    /// One forward completed and was measured. A forward that follows a
    /// redo settles it. A prompt already measured one layer at a time is
    /// not measured again as one large step.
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
        let held_dense_stream_slot_bytes = self.held_dense_streaming_slot_bytes();
        let total_context_bytes =
            self.total_governed_context_bytes(forward_readings.live_context_state_payload_bytes);
        let measured_step = MeasuredStep {
            phase: ledger_phase,
            held_memory: HeldMemory {
                context_bytes: total_context_bytes,
                kept_weight_bytes: self.reclaimable_retained_payload_bytes(),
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

    /// A forward hit the limit. Leases room for another attempt, at least
    /// `known_shortfall_bytes` when the failure said how far over it went,
    /// and has the astro expert cache give back just the experts that room displaces.
    /// `false` once the attempts are spent: the limit cannot hold the
    /// forward.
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

    /// The phase the governor is in, when it matches what the engine says
    /// it was doing.
    pub(in crate::model) fn current_ledger_phase(
        &self,
        memory_phase: MemoryPhase,
    ) -> Option<LedgerPhase> {
        let memory_governor = self.governed_memory.governor.borrow();
        let ledger_phase = memory_governor.as_ref()?.phase();
        match (memory_phase, ledger_phase) {
            (MemoryPhase::Prefill, LedgerPhase::ReadingPrompt { .. })
            | (MemoryPhase::Decode, LedgerPhase::WritingReply) => Some(ledger_phase),
            _ => None,
        }
    }

    /// The request is over. A redo left unsettled gives its room back; any
    /// retained live turn session context stays accounted in the ledger.
    pub fn govern_request_end(&self, request_id: u64, retained_context_bytes: u64) {
        self.release_dense_streaming_slots();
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
            self.give_back_publication_workspace(memory_governor);
            self.give_back_restore_workspace_lease(memory_governor);
            self.give_back_sparse_kv_offload_workspace_lease(memory_governor);
            self.give_back_layer_major_prefill_workspace_lease(memory_governor);
            self.give_back_visual_embeddings_workspace_lease(memory_governor);
            self.give_back_prompt_mlx_buffer_cache_headroom_lease(memory_governor);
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

    /// Tells the governor the limit MLX has installed. A zero limit is
    /// refused and the governor keeps the one it had.
    fn follow_installed_limit(&self, memory_governor: &mut MemoryGovernor) {
        let installed_limit_bytes = self.memory_facts().mlx_active_memory_ceiling_bytes();
        if installed_limit_bytes != memory_governor.accounts().limit_bytes {
            let _ = memory_governor.change_limit(installed_limit_bytes);
        }
    }

    /// The governor's reading of the most recent completed forward.
    /// The governor's accounts in the shape the status breakdown composes
    /// against, so what the status page shows as reserved is what is really
    /// set aside.
    ///
    /// A dense model's kept layers count as
    /// model core in the breakdown, so they move from the kept-weight
    /// budget to the core here.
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

    /// The MLX working buffers one prompt step needs, as far as it has been
    /// measured: the larger of the probe at load and the largest prompt step
    /// of the latest request. `None` until either exists.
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

    /// Steps that hit the limit and redo attempts made since the model
    /// loaded, in that order.
    pub fn memory_redo_counts(&self) -> (u64, u64) {
        self.governed_memory
            .governor
            .borrow()
            .as_ref()
            .map_or((0, 0), |memory_governor| {
                (
                    memory_governor.overflow_count(),
                    memory_governor.redo_attempt_count(),
                )
            })
    }

    pub fn latest_memory_ledger_reading(&self) -> Option<LedgerReading> {
        self.governed_memory
            .governor
            .borrow()
            .as_ref()
            .and_then(MemoryGovernor::latest_reading)
    }
}

use crate::model::memory_governance_helpers::{
    ExpertTableTrim, larger_of_what_was_measured, ledger_phase_for, log_ledger_reading,
};

#[cfg(test)]
#[path = "memory_governance_tests.rs"]
mod tests;
