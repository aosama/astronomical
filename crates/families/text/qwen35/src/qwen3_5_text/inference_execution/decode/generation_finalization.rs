//! One terminal cleanup path for success, rejection, cancellation, and failure.
//!
//! Request-owned lazy arrays are dropped before the memory governor ends the
//! request, dense layers are kept again, and allocator cleanup runs. Final
//! telemetry then reports the retained pager ownership after cleanup.

use crate::{GenerationFinalization, PerformanceAttributionOutcome};
use ipc_protocol::{ReplyMemoryRecord, RequestDraftingStatistics, RequestId};
use text_generation::generation_loop::{generation_finalization_steps, request_end};

use crate::qwen3_5_text::inference_execution::Qwen3_5EngineState;
use crate::qwen3_5_text::inference_execution::engine_request::Qwen3_5EngineRequest;

impl generation_finalization_steps::TextFinalizationHooks for Qwen3_5EngineState {
    fn retained_live_context_state_payload_bytes(&self) -> u64 {
        self.core
            .retained_live_turn_sessions
            .total_retained_payload_bytes()
    }

    fn measured_prompt_mlx_working_buffer_bytes(&self) -> Option<u64> {
        self.core.model.as_ref().and_then(
            crate::qwen3_5_text::model::Qwen3_5Model::measured_prompt_mlx_working_buffer_bytes,
        )
    }

    fn finalize_generation_request(
        &mut self,
        active_request: Qwen3_5EngineRequest,
        performance_attribution_outcome: PerformanceAttributionOutcome,
        failure_description: Option<&'static str>,
    ) -> GenerationFinalization {
        request_end::finalize_generation_request(
            self,
            active_request,
            performance_attribution_outcome,
            failure_description,
        )
    }

    /// Keeps the session's expert usage for the next load, and reports how
    /// the reply's experts were streamed.
    fn complete_generation_finalization(
        &self,
        generation_finalization: GenerationFinalization,
        expert_memory_mode: Option<ipc_protocol::ExpertMemoryMode>,
        expert_residency_telemetry: Option<
            crate::inference_engine::contract::ExpertResidencyTelemetry,
        >,
    ) -> GenerationFinalization {
        self.persist_expert_usage_history();
        let generation_finalization = generation_finalization
            .with_parallel_slots_status(Some(self.core.parallel_slots_status()));
        let Some(model) = self.core.model.as_ref() else {
            return generation_finalization;
        };
        model.attach_expert_streaming_stats(
            generation_finalization,
            self.core.model_id.as_deref(),
            expert_memory_mode,
            expert_residency_telemetry,
        )
    }
}

impl Qwen3_5EngineState {
    /// Closes the request with the memory governor: any unretained stored state
    /// is gone, and retained live turn context remains accounted in the ledger.
    fn govern_request_end_at_finalization(&self, request_id: u64, retained_context_bytes: u64) {
        if let Some(model) = self.core.model.as_ref() {
            // A request that ends while a prompt is being read one layer at
            // a time leaves that prompt's pages in hand, routes pending, and
            // possibly an armed draft tap capture holding ~134 MB of arrays.
            // Clear the tap capture here (never inside
            // `discard_expert_state_of_an_unfinished_prompt`, which also runs
            // on live prefill starts and OOM span retries).
            model.clear_draft_tap_capture();
            model.discard_expert_state_of_an_unfinished_prompt();
            model.govern_request_end(request_id, retained_context_bytes);
        }
    }

    /// Reads back the dense layers this request gave up for its context, now
    /// that its state is gone and the memory governor is idle again (issue
    /// #1985). Without this one long prompt left every later request
    /// streaming more layers than there is room to keep. It costs at most a
    /// few layer reads per request, while decode already reads every
    /// streamed layer for every token. A failure leaves the layers
    /// streaming, which is still correct, so it is only logged.
    fn keep_dense_layers_again_at_finalization(&self, request_id: u64) {
        let Some(model) = self.core.model.as_ref() else {
            return;
        };
        if let Err(keep_error) = model.keep_dense_layers_the_governor_has_room_for() {
            tracing::warn!(
                request_id,
                error = %keep_error,
                "could not keep the dense layers again after the request"
            );
        }
    }

    /// Persists the phase-split expert demand records beside the artifact so
    /// the next session's warm tables start hot instead of at the
    /// first-touch floor (colibri's `.coli_usage` analog). The snapshot ages
    /// both records in place — prior evidence halves, the current generation
    /// is added — so heat must be re-earned to survive. Best-effort by
    /// contract: the store logs write failures and serving continues
    /// unchanged.
    fn persist_expert_usage_history(&self) {
        let Some(model) = self.core.model.as_ref() else {
            return;
        };
        let Some(astro_expert_cache) = model.astro_expert_cache.as_ref() else {
            return;
        };
        let usage_file_path = crate::qwen3_5_text::expert_streaming::expert_usage_file_path(
            &self.core.model_directory,
        );
        let persisted_usage = astro_expert_cache
            .borrow_mut()
            .take_persisted_expert_usage();
        crate::qwen3_5_text::expert_streaming::write_expert_usage(
            &usage_file_path,
            self.core.model_id.as_deref(),
            &persisted_usage,
        );
    }
}

/// One line per reply with how well the `astro_expert_cache` chose what to
/// keep: per reply token, the routed experts it held, the ones it missed, the
/// bytes those misses read and the time spent waiting on them. Always on, so a
/// person's own logs show the figure without performance attribution.
fn log_astro_expert_cache_over_the_reply(
    request_id: u64,
    reply_memory_record: &ipc_protocol::ReplyMemoryRecord,
) {
    let reply_token_count = reply_memory_record
        .storage_read_expert_counts_by_token
        .len();
    if reply_token_count == 0 || reply_memory_record.routed_expert_count_per_token == 0 {
        return;
    }
    tracing::info!(
        request_id,
        reply_token_count,
        expert_hits_per_token = format_args!(
            "{:.2}",
            per_reply_token(reply_token_count, reply_memory_record.expert_hit_count)
        ),
        expert_misses_per_token = format_args!(
            "{:.2}",
            per_reply_token(reply_token_count, reply_memory_record.expert_miss_count)
        ),
        storage_read_megabytes_per_token = format_args!(
            "{:.2}",
            per_reply_token(reply_token_count, reply_memory_record.storage_read_bytes)
                / 1_048_576.0
        ),
        storage_read_wait_milliseconds_per_token = format_args!(
            "{:.2}",
            per_reply_token(
                reply_token_count,
                reply_memory_record.storage_read_wait_nanoseconds
            ) / 1_000_000.0
        ),
        "the astro_expert_cache over the reply"
    );
}

/// One line per reply with where its time went inside the engine: the
/// forwards it ran, the in-graph lookups' reads and bookkeeping, a drafted
/// round's stages, and the hand-offs MLX made. Always on, like the line
/// above, so a slow reply names its own stage before anyone adds a timer.
fn log_stages_over_the_reply(
    request_id: u64,
    stages: &crate::qwen3_5_text::model::reply_stage_tally::ReplyStageCounts,
) {
    if stages.reply_forward_count == 0 {
        return;
    }
    let forward_count = usize::try_from(stages.reply_forward_count).unwrap_or(usize::MAX);
    let hand_offs = stages.hand_offs;
    tracing::info!(
        request_id,
        reply_forward_count = stages.reply_forward_count,
        reply_row_count = stages.reply_row_count,
        lookups_per_forward =
            format_args!("{:.1}", per_reply_token(forward_count, stages.lookup_count)),
        lookup_read_milliseconds_per_forward = format_args!(
            "{:.3}",
            per_reply_token(forward_count, stages.lookup_storage_read_nanoseconds) / 1_000_000.0
        ),
        lookup_bookkeeping_milliseconds_per_forward = format_args!(
            "{:.3}",
            per_reply_token(forward_count, stages.lookup_bookkeeping_nanoseconds()) / 1_000_000.0
        ),
        draft_round_count = stages.draft_round_count,
        draft_milliseconds = stages.draft_nanoseconds / 1_000_000,
        verify_milliseconds = stages.verify_nanoseconds / 1_000_000,
        pick_milliseconds = stages.pick_nanoseconds / 1_000_000,
        keep_milliseconds = stages.keep_nanoseconds / 1_000_000,
        blocking_evaluations_per_forward = format_args!(
            "{:.2}",
            per_reply_token(forward_count, hand_offs.blocking_evaluations)
        ),
        asynchronous_evaluations_per_forward = format_args!(
            "{:.2}",
            per_reply_token(forward_count, hand_offs.asynchronous_evaluations)
        ),
        cross_stream_waits_per_forward = format_args!(
            "{:.1}",
            per_reply_token(forward_count, hand_offs.cross_stream_waits)
        ),
        gpu_primitives_per_forward = format_args!(
            "{:.0}",
            per_reply_token(forward_count, hand_offs.gpu_primitives)
        ),
        "the reply's stages"
    );
}

/// Cumulative in-graph lookup counts since model load: surfaces whether a
/// slow reply refused in-graph lookups (and why) or dropped tables.
fn log_in_graph_serving_counts(request_id: u64, counts: crate::InGraphServingCounts) {
    if counts.attempted_token_count == 0 {
        return;
    }
    tracing::info!(
        request_id,
        attempted_token_count = counts.attempted_token_count,
        refused_token_count = counts.refused_token_count,
        would_grow_refusal_count = counts.would_grow_refusal_count,
        cannot_seat_refusal_count = counts.cannot_seat_refusal_count,
        tables_grown_ahead_count = counts.tables_grown_ahead_count,
        served_layer_count = counts.served_layer_count,
        fetching_layer_count = counts.fetching_layer_count,
        layers_without_a_table = counts.layers_without_a_table,
        layers_held_whole = counts.layers_held_whole,
        "in-graph lookup counts"
    );
}

/// `total` shared out over the reply's tokens.
fn per_reply_token(reply_token_count: usize, total: u64) -> f64 {
    total as f64 / reply_token_count as f64
}

/// Says how full the `mlx_buffer_cache` was after each token of the reply.
/// Tokens after which it was empty allocated every buffer afresh, which is
/// what made replies at the top of the memory range a third as fast.
fn log_mlx_buffer_cache_over_the_reply(
    request_id: u64,
    mlx_buffer_cache_reply_record: crate::memory::mlx_buffer_cache_reply_record::MlxBufferCacheReplyRecord,
) {
    if mlx_buffer_cache_reply_record.sampled_token_count() == 0 {
        return;
    }
    tracing::info!(
        request_id,
        sampled_token_count = mlx_buffer_cache_reply_record.sampled_token_count(),
        empty_token_count = mlx_buffer_cache_reply_record.empty_token_count(),
        smallest_mlx_buffer_cache_bytes = mlx_buffer_cache_reply_record.smallest_bytes(),
        mean_mlx_buffer_cache_bytes = mlx_buffer_cache_reply_record.mean_bytes(),
        largest_mlx_buffer_cache_bytes = mlx_buffer_cache_reply_record.largest_bytes(),
        "the MLX buffer cache over the reply"
    );
}

/// What a finished reply reports beside its text: where its memory went and
/// what drafting did for it.
pub struct StreamingReplyRecord {
    reply_memory_record: ReplyMemoryRecord,
    drafting_statistics: RequestDraftingStatistics,
}

impl request_end::TextRequestEndHooks for Qwen3_5EngineState {
    type ReplyRecord = StreamingReplyRecord;

    fn take_reply_record(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
    ) -> StreamingReplyRecord {
        let request_id = active_request.request_id;
        let mlx_buffer_cache_reply_record = active_request
            .engine_extension
            .mlx_buffer_cache_reply_record;
        log_mlx_buffer_cache_over_the_reply(request_id.value(), mlx_buffer_cache_reply_record);
        let reply_memory_record = mlx_buffer_cache_reply_record.reply_memory_record(
            std::mem::take(&mut active_request.engine_extension.reply_expert_route_record),
        );
        log_astro_expert_cache_over_the_reply(request_id.value(), &reply_memory_record);
        if let Some(model) = self.core.model.as_ref()
            && let Some(reply_stages) = model.reply_measurement.stage_tally.end_reply()
        {
            log_stages_over_the_reply(request_id.value(), &reply_stages);
            log_in_graph_serving_counts(
                request_id.value(),
                model.in_graph_table_serving().counts(),
            );
        }
        StreamingReplyRecord {
            reply_memory_record,
            drafting_statistics: crate::qwen3_5_text::inference_execution::reply_drafting_record::reply_drafting_statistics(
                active_request,
                self.core.model.as_ref(),
            ),
        }
    }

    /// Request-owned lazy arrays are gone by now. Hot-expert warmed tables
    /// stay: the routed-expert distribution is model-and-domain knowledge,
    /// not request state, so an identical or similar next ask serves from
    /// RAM instead of re-reading its experts (issue #955). The next
    /// request's start gives the astro expert cache its capacity for that
    /// prompt, and the astro expert cache gives back only what no longer
    /// fits.
    fn maybe_retain_live_turn_session(
        &mut self,
        active_request: &mut Qwen3_5EngineRequest,
        outcome: PerformanceAttributionOutcome,
    ) -> u64 {
        // Processed multimodal conversations bind every image digest and token
        // position into `astro_ssd_prompt_cache_block_causal_inputs`, while
        // unhashed precomputed visual embeddings already set
        // `can_use_astro_ssd_prompt_cache = false` (#3699).
        let can_retain = matches!(outcome, PerformanceAttributionOutcome::Success)
            && self.core.astro_ssd_prompt_cache.is_some()
            && self
                .core
                .chunking
                .experimental_in_memory_prefix_adoption_enabled
            && active_request.can_use_astro_ssd_prompt_cache
            && active_request.next_position_tokens > 0
            && active_request.turn_checkpoints.committed_token_ids.len()
                == active_request.next_position_tokens as usize;
        if !can_retain {
            if self.core.retained_live_turn_sessions.capacity() <= 1 {
                self.core.retained_live_turn_sessions.clear();
            }
            return self
                .core
                .retained_live_turn_sessions
                .total_retained_payload_bytes();
        }
        let retained_payload_bytes = active_request.request_decoder_state.payload_byte_count();
        let Some(model) = self.core.model.as_ref() else {
            self.core.retained_live_turn_sessions.clear();
            return 0;
        };
        if !model.can_retain_idle_context_bytes(retained_payload_bytes) {
            if self.core.retained_live_turn_sessions.capacity() <= 1 {
                self.core.retained_live_turn_sessions.clear();
            }
            return self
                .core
                .retained_live_turn_sessions
                .total_retained_payload_bytes();
        }
        let max_total_retained_bytes = model.maximum_retained_idle_context_bytes();
        let committed_len = active_request.turn_checkpoints.committed_token_ids.len();
        let Ok(Some(decode_end_checkpoint)) = active_request
            .request_decoder_state
            .capture_turn_checkpoint(committed_len)
        else {
            if self.core.retained_live_turn_sessions.capacity() <= 1 {
                self.core.retained_live_turn_sessions.clear();
            }
            return self
                .core
                .retained_live_turn_sessions
                .total_retained_payload_bytes();
        };
        let decoder_state = std::mem::replace(
            &mut active_request.request_decoder_state,
            text_generation::decoder_state::RequestDecoderStateStack::empty_placeholder(),
        );
        let turn_checkpoints = std::mem::take(&mut active_request.turn_checkpoints);
        let (committed_token_ids, durable_complete_block_keys, checkpoints) =
            turn_checkpoints.into_retained_checkpoints(decode_end_checkpoint);
        let committed_block_causal_inputs = active_request
            .astro_ssd_prompt_cache_block_causal_inputs
            .clone();
        self.core.retained_live_turn_sessions.retain(
            text_generation::decoder_state::RetainedLiveTurnSession {
                decoder_state,
                committed_token_ids,
                committed_block_causal_inputs,
                durable_complete_block_keys,
                checkpoints,
                retained_payload_bytes,
            },
            Some(max_total_retained_bytes),
        );
        self.core
            .retained_live_turn_sessions
            .total_retained_payload_bytes()
    }

    fn end_governed_request_before_memory_release(
        &mut self,
        request_id: RequestId,
        retained_context_bytes: u64,
    ) {
        if self.core.has_active_requests() {
            if let Some(model) = self.core.model.as_ref() {
                model.set_retained_idle_context_bytes(retained_context_bytes);
                model.govern_settle_context_bytes(self.core.total_context_payload_bytes());
                model.govern_visual_embeddings_workspace(
                    self.core.total_visual_embeddings_payload_bytes(),
                );
            }
            return;
        }
        self.govern_request_end_at_finalization(request_id.value(), retained_context_bytes);
        self.keep_dense_layers_again_at_finalization(request_id.value());
        if let Some(model) = self.core.model.as_ref() {
            let astro_expert_cache_statistics = model.astro_expert_cache_statistics();
            tracing::info!(
                request_id = request_id.value(),
                expert_memory_mode = ?model.expert_memory_mode(),
                retained_expert_payload_bytes =
                    astro_expert_cache_statistics.resident_payload_byte_count,
                maximum_retained_expert_payload_bytes =
                    astro_expert_cache_statistics.maximum_resident_payload_byte_count,
                "kept the astro expert cache for the next request"
            );
        }
    }

    fn attach_reply_record(
        generation_finalization: GenerationFinalization,
        reply_record: StreamingReplyRecord,
    ) -> GenerationFinalization {
        generation_finalization
            .with_reply_memory_record(reply_record.reply_memory_record)
            .with_drafting_statistics(reply_record.drafting_statistics)
    }
}
