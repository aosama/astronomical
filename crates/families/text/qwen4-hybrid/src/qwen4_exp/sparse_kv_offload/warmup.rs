//! Prefill-tail Top-k warm-up tracker for offloaded sparse
//! `astro_decoder_state_cache` pools (Design 2, issue #3076).
//!
//! Tracks the most recent selecting token position per block across the final
//! `min(prompt_len, 512)` prefill tokens of each sparse full-attention layer.
//! Seeding `SparseKvPool` with these warm-up blocks before decode step 1 lifts
//! step-1 hit rate from cold start without retaining the entire KV history.

use std::collections::HashMap;

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

/// Number of trailing prefill tokens whose Top-k block selections warm the
/// global sparse KV pool before decode step 1 (matching MFlashKV Pillar 3).
pub const PREFILL_TAIL_WARMUP_WINDOW_TOKENS: u32 = 512;

/// Tracks `latest_selecting_token_by_block` per sparse full-attention layer.
#[derive(Clone, Debug, Default)]
pub struct PrefillTailWarmupTracker {
    latest_token_by_layer_and_block: HashMap<u16, HashMap<u32, u32>>,
    window_tokens: u32,
}

impl PrefillTailWarmupTracker {
    #[must_use]
    pub fn new(window_tokens: u32) -> Self {
        Self {
            latest_token_by_layer_and_block: HashMap::new(),
            window_tokens,
        }
    }

    #[must_use]
    pub fn with_default_window() -> Self {
        Self::new(PREFILL_TAIL_WARMUP_WINDOW_TOKENS)
    }

    #[must_use]
    pub const fn window_tokens(&self) -> u32 {
        self.window_tokens
    }

    /// Records the blocks selected by one prefill token at `token_position`
    /// when it falls within the trailing `window_tokens` of `total_prompt_tokens`.
    pub fn record_token_selections(
        &mut self,
        layer_index: u16,
        token_position: u32,
        total_prompt_tokens: u32,
        selected_block_ids: &[u32],
    ) {
        if self.window_tokens == 0 || total_prompt_tokens == 0 {
            return;
        }
        let window_start = total_prompt_tokens.saturating_sub(self.window_tokens);
        if token_position < window_start || token_position >= total_prompt_tokens {
            return;
        }
        let layer_map = self
            .latest_token_by_layer_and_block
            .entry(layer_index)
            .or_default();
        for &block_id in selected_block_ids {
            layer_map
                .entry(block_id)
                .and_modify(|latest| {
                    if token_position > *latest {
                        *latest = token_position;
                    }
                })
                .or_insert(token_position);
        }
    }

    /// Records GPU-selected `kept_blocks` (`[1, Q, KEPT]`) for a prefill
    /// sub-block covering `[first_query_pos .. first_query_pos + Q)`, skipping
    /// any readback completely if the sub-block ends before the tail window.
    pub fn record_sub_block_from_gpu(
        &mut self,
        runtime: &MlxRuntime,
        layer_index: u16,
        first_query_pos: u32,
        total_prompt_tokens: u32,
        kept_blocks: &MlxArray,
        complete_counts: &MlxArray,
    ) -> Result<(), TextExecutionError> {
        let shape = kept_blocks.shape();
        if shape.len() != 3 || shape[1] <= 0 || shape[2] <= 0 || self.window_tokens == 0 {
            return Ok(());
        }
        let query_count = shape[1] as u32;
        let kept_per_row = shape[2] as usize;
        let window_start = total_prompt_tokens.saturating_sub(self.window_tokens);
        let sub_block_end = first_query_pos.saturating_add(query_count);
        if sub_block_end <= window_start || first_query_pos >= total_prompt_tokens {
            return Ok(());
        }
        let kept_i32 = runtime.astype(kept_blocks, MlxDtype::Int32)?;
        runtime.evaluate_arrays(&[&kept_i32, complete_counts])?;
        let flat_kept = kept_i32.to_vec_i32()?;
        let counts = complete_counts.to_vec_i32()?;
        self.record_host_rows(
            layer_index,
            first_query_pos,
            total_prompt_tokens,
            kept_per_row,
            &flat_kept,
            &counts,
        );
        Ok(())
    }

    fn record_host_rows(
        &mut self,
        layer_index: u16,
        first_query_pos: u32,
        total_prompt_tokens: u32,
        kept_per_row: usize,
        flat_kept: &[i32],
        complete_counts: &[i32],
    ) {
        let window_start = total_prompt_tokens.saturating_sub(self.window_tokens);
        let mut valid_row_blocks = Vec::with_capacity(kept_per_row);
        for (row_index, &row_complete) in complete_counts.iter().enumerate() {
            let token_position = first_query_pos + row_index as u32;
            if token_position < window_start || token_position >= total_prompt_tokens {
                continue;
            }
            let row_slice = &flat_kept[row_index * kept_per_row..(row_index + 1) * kept_per_row];
            valid_row_blocks.clear();
            for &block_id in row_slice {
                if block_id >= 0 && block_id < row_complete {
                    valid_row_blocks.push(block_id as u32);
                }
            }
            self.record_token_selections(
                layer_index,
                token_position,
                total_prompt_tokens,
                &valid_row_blocks,
            );
        }
    }

    /// Returns up to `quota` warm-up block IDs for `layer_index`, ordered by
    /// most recent selecting token descending (tie-broken by `block_id` descending).
    #[must_use]
    pub fn warmup_blocks_for_layer(&self, layer_index: u16, quota: usize) -> Vec<u32> {
        if quota == 0 {
            return Vec::new();
        }
        let Some(layer_map) = self.latest_token_by_layer_and_block.get(&layer_index) else {
            return Vec::new();
        };
        let mut ranked: Vec<(u32, u32)> = layer_map
            .iter()
            .map(|(&block_id, &latest_token)| (latest_token, block_id))
            .collect();
        ranked.sort_unstable_by(|left, right| right.cmp(left));
        ranked
            .into_iter()
            .take(quota)
            .map(|(_, block_id)| block_id)
            .collect()
    }

    /// Builds the per-layer warm-up map suitable for persisting in
    /// `astro_ssd_prompt_cache` boundary metadata.
    #[must_use]
    pub fn all_warmup_blocks(&self, quota_per_layer: usize) -> HashMap<u16, Vec<u32>> {
        let mut warmup_blocks_by_layer =
            HashMap::with_capacity(self.latest_token_by_layer_and_block.len());
        for &layer_index in self.latest_token_by_layer_and_block.keys() {
            let blocks = self.warmup_blocks_for_layer(layer_index, quota_per_layer);
            if !blocks.is_empty() {
                warmup_blocks_by_layer.insert(layer_index, blocks);
            }
        }
        warmup_blocks_by_layer
    }

    /// Clears all tracked warm-up history (for example after seeding the pool).
    pub fn clear(&mut self) {
        self.latest_token_by_layer_and_block.clear();
    }
}
