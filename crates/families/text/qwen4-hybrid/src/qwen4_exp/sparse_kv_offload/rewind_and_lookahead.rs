//! Drafted-row rewind and bounded lookahead prefetch ring (`LookaheadSparseReadRing`,
//! Design 3) for [`OffloadedSparseKvSession`] (issue #3102).

use std::time::Instant;

use engine_core::astro_decoder_state_cache::sparse_kv_pool::{
    LookaheadLayerRequest, LookaheadReadRingError,
};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::execution_error::TextExecutionError;

use super::block_packing::{pool_err_to_exec, slice_evaluated_tail_pair};
use super::session::{HydratedPagedSdpaInputs, OffloadedSparseKvSession, StepTailWindow};

impl OffloadedSparseKvSession {
    /// Configured lookahead depth (`0` = zero-overhead bypass).
    #[must_use]
    pub const fn lookahead_layers(&self) -> u8 {
        self.lookahead_ring.lookahead_layers()
    }

    /// Cancels any in-flight lookahead ring entries and releases their pool pins.
    pub fn clear_lookahead_ring(&mut self) {
        self.lookahead_ring.clear(&mut self.pool_index);
    }

    /// Drops retained drafted-row tail windows across all offloaded layers once
    /// a drafted verification round keeps all forwarded rows.
    pub fn clear_drafted_tail_windows(&mut self) {
        for layer_tail in self.tail_by_layer.values_mut() {
            layer_tail.last_drafted_tail_window = None;
        }
    }

    /// Rewinds every offloaded sparse layer back to `kept_token_count` after a
    /// drafted verification round rejects trailing rows, mirroring
    /// `rewind_indexer_layer` so greedy and drafted decode stay bit-exact.
    pub fn rewind_to_kept_tokens(
        &mut self,
        runtime: &MlxRuntime,
        kept_token_count: i32,
    ) -> Result<(), TextExecutionError> {
        if kept_token_count < 0 {
            return Err(TextExecutionError::InvalidInput {
                description: "rewound offloaded sparse KV token count must not be negative",
            });
        }
        self.clear_lookahead_ring();
        let compress_ratio = self.config.tokens_per_block.max(1);
        let kept_complete_tokens = (kept_token_count / compress_ratio) * compress_ratio;
        let kept_tail_len = kept_token_count - kept_complete_tokens;
        let config = self.config;
        for layer_tail in self.tail_by_layer.values_mut() {
            let drafted_window = layer_tail.last_drafted_tail_window.take();
            if layer_tail.total_tokens <= kept_token_count {
                continue;
            }
            if kept_tail_len == 0 {
                layer_tail.tail_keys = None;
                layer_tail.tail_values = None;
                layer_tail.tail_len = 0;
                layer_tail.total_tokens = kept_token_count;
                continue;
            }
            let window = drafted_window.ok_or(TextExecutionError::InvalidInput {
                description: "missing retained offloaded sparse KV tail window for drafted rewind",
            })?;
            let local_start = kept_complete_tokens - window.window_start_token;
            let local_end = local_start + kept_tail_len;
            let combined_len = window.combined_keys.shape()[2];
            if local_start < 0 || local_end > combined_len {
                return Err(TextExecutionError::InvalidInput {
                    description: "rewound offloaded sparse KV tail range exceeds retained window",
                });
            }
            let (rewound_keys, rewound_values) = slice_evaluated_tail_pair(
                runtime,
                &window.combined_keys,
                &window.combined_values,
                local_start,
                local_end,
                config,
            )?;
            layer_tail.tail_keys = rewound_keys;
            layer_tail.tail_values = rewound_values;
            layer_tail.tail_len = kept_tail_len;
            layer_tail.total_tokens = kept_token_count;
        }
        Ok(())
    }

    /// Schedules asynchronous lookahead prefetch for `target_layer_index` when
    /// `lookahead_layers > 0`; returns `Ok(0)` immediately with zero overhead
    /// when `lookahead_layers == 0`.
    pub fn issue_lookahead_layer_if_enabled(
        &mut self,
        target_layer_index: u16,
        selected_blocks_by_query_row: &[&[u32]],
        pinned_blocks: &[u32],
    ) -> Result<usize, TextExecutionError> {
        if self.lookahead_ring.lookahead_layers() == 0 {
            return Ok(0);
        }
        let request = LookaheadLayerRequest {
            target_layer_index,
            request_generation: self.request_generation,
            selected_blocks_by_query_row,
            pinned_blocks,
        };
        self.lookahead_ring
            .issue_lookahead_layer(
                &request,
                &mut self.pool_index,
                &self.paged_store,
                self.reader.as_ref(),
            )
            .map_err(lookahead_err_to_exec)
    }

    /// Consumes a pre-issued lookahead read set for `layer_index` when one was
    /// scheduled (`lookahead_layers > 0`), or falls back directly to
    /// `plan_and_hydrate_layer_step` with zero overhead when `lookahead_layers == 0`.
    pub fn plan_or_finish_lookahead_layer_step(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        kept_blocks: &MlxArray,
        query_ends: &MlxArray,
        complete_counts: &MlxArray,
        tail_window: &StepTailWindow,
    ) -> Result<HydratedPagedSdpaInputs, TextExecutionError> {
        if self.lookahead_ring.lookahead_layers() == 0
            || self.lookahead_ring.is_layer_pinned(layer_index)
            || self.lookahead_ring.is_empty()
        {
            return self.plan_and_hydrate_layer_step(
                runtime,
                layer_index,
                kept_blocks,
                query_ends,
                complete_counts,
                tail_window,
            );
        }
        let hydrate_start = Instant::now();
        let completion = self
            .lookahead_ring
            .finish_target_layer(
                layer_index,
                &mut self.pool_index,
                &self.paged_store,
                self.reader.as_ref(),
            )
            .map_err(lookahead_err_to_exec)?;
        let miss_count = completion.planned_slots.misses.len();
        if let Some(completed_read) = completion.completed_read.as_ref() {
            self.install_hydrated_misses_and_record(
                runtime,
                completed_read,
                miss_count,
                hydrate_start,
            )?;
        }
        self.metrics.layer_steps_executed += 1;

        let kept_shape = kept_blocks.shape();
        let query_count = kept_shape[1] as usize;
        let kept_per_row = kept_shape[2] as usize;
        runtime.evaluate_arrays(&[query_ends, complete_counts])?;
        let ends_host = query_ends.to_vec_i32()?;
        let completes_host = complete_counts.to_vec_i32()?;
        self.finalize_hydrated_sdpa_inputs(
            runtime,
            &ends_host,
            &completes_host,
            tail_window,
            HydratedSlotSummary {
                physical_slot_table: &completion.planned_slots.physical_slot_table,
                query_count,
                kept_per_row,
                miss_count,
                unique_hit_count: completion.planned_slots.unique_hit_count,
                deduplicated_selection_count: completion.planned_slots.deduplicated_selection_count,
            },
        )
    }

    pub(super) fn finalize_hydrated_sdpa_inputs(
        &self,
        runtime: &MlxRuntime,
        ends_host: &[i32],
        completes_host: &[i32],
        tail_window: &StepTailWindow,
        slot_summary: HydratedSlotSummary<'_>,
    ) -> Result<HydratedPagedSdpaInputs, TextExecutionError> {
        let (tail_counts, tail_offsets) =
            self.build_tail_window_arrays(runtime, ends_host, completes_host, tail_window)?;
        let kept_physical_slots = runtime.array_from_u32(
            slot_summary.physical_slot_table,
            &[
                1,
                slot_summary.query_count as i32,
                slot_summary.kept_per_row as i32,
            ],
        )?;
        Ok(HydratedPagedSdpaInputs {
            kept_physical_slots,
            tail_counts,
            tail_offsets,
            miss_count: slot_summary.miss_count,
            unique_hit_count: slot_summary.unique_hit_count,
            deduplicated_selection_count: slot_summary.deduplicated_selection_count,
        })
    }

    pub(super) fn install_hydrated_misses_and_record(
        &mut self,
        runtime: &MlxRuntime,
        completed_read: &engine_core::astro_ssd_prompt_cache::paged_kv_store::CompletedPagedKvRead,
        miss_count: usize,
        hydrate_start: Instant,
    ) -> Result<(), TextExecutionError> {
        self.pool_slabs
            .install_completed_misses(
                runtime,
                completed_read.fetches(),
                &completed_read.payload_slices(),
            )
            .map_err(pool_err_to_exec)?;
        self.metrics.ssd_miss_batches += 1;
        self.metrics.ssd_hydrated_blocks += miss_count as u64;
        self.metrics.total_ssd_hydration_micros += hydrate_start.elapsed().as_micros() as u64;
        Ok(())
    }

    pub(super) fn build_tail_window_arrays(
        &self,
        runtime: &MlxRuntime,
        ends_host: &[i32],
        completes_host: &[i32],
        tail_window: &StepTailWindow,
    ) -> Result<(MlxArray, MlxArray), TextExecutionError> {
        let query_count = ends_host.len();
        let compress_ratio = self.config.tokens_per_block;
        let mut tail_counts_host = Vec::with_capacity(query_count);
        let mut tail_offsets_host = Vec::with_capacity(query_count);
        for row_index in 0..query_count {
            let tail_start_token = completes_host[row_index] * compress_ratio;
            let tail_count = (ends_host[row_index] - tail_start_token).clamp(0, compress_ratio);
            let tail_offset = (tail_start_token - tail_window.window_start_token).max(0);
            tail_counts_host.push(tail_count);
            tail_offsets_host.push(tail_offset);
        }
        let tail_counts = runtime.array_from_i32(&tail_counts_host, &[query_count as i32])?;
        let tail_offsets = runtime.array_from_i32(&tail_offsets_host, &[query_count as i32])?;
        Ok((tail_counts, tail_offsets))
    }
}

pub(super) struct HydratedSlotSummary<'a> {
    pub(super) physical_slot_table: &'a [u32],
    pub(super) query_count: usize,
    pub(super) kept_per_row: usize,
    pub(super) miss_count: usize,
    pub(super) unique_hit_count: usize,
    pub(super) deduplicated_selection_count: usize,
}

fn lookahead_err_to_exec(err: LookaheadReadRingError) -> TextExecutionError {
    TextExecutionError::Runtime(MlxRuntimeError::RuntimeOperation {
        operation: "sparse KV lookahead ring operation",
        description: err.to_string(),
    })
}
