//! Deterministic prime-table and 128-shard physical layout of Qwen4's Layer-1 N-gram store.

use ngram_database_contract::NgramRowCoordinate;
use serde::{Deserialize, Serialize};

use crate::config::Qwen4CheckpointConfig;

/// Complete row-to-shard and row-to-head geometry of Qwen4's Layer-1 N-gram table.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Qwen4NgramGeometry {
    prime_moduli_by_head: Vec<u64>,
    first_row_by_head: Vec<u64>,
    first_row_by_shard: Vec<u64>,
    total_padded_rows: u64,
    heads_per_ngram_order: u32,
}

impl Qwen4NgramGeometry {
    /// Builds the exact prime-table and shard geometry declared by `config`.
    #[must_use]
    pub fn from_config(config: &Qwen4CheckpointConfig) -> Self {
        Self::from_parameters(
            config.ngram_head_count() as usize,
            config.ngram_heads_per_order,
            config.ngram_table_shard_count as usize,
            config.ngram_vocabulary_size_base,
            config.ngram_vocabulary_size_alignment,
        )
    }

    /// Builds geometry from explicit N-gram configuration scalars.
    #[must_use]
    pub fn from_parameters(
        total_heads: usize,
        heads_per_ngram_order: u32,
        total_shards: usize,
        vocabulary_base: u64,
        row_alignment: u64,
    ) -> Self {
        let mut prime_moduli_by_head = Vec::with_capacity(total_heads);
        let mut first_row_by_head = Vec::with_capacity(total_heads);
        let mut cursor_prime = vocabulary_base.saturating_sub(1);
        let mut cumulative_rows = 0_u64;
        for _ in 0..total_heads {
            cursor_prime = smallest_prime_above(cursor_prime);
            prime_moduli_by_head.push(cursor_prime);
            first_row_by_head.push(cumulative_rows);
            cumulative_rows += cursor_prime;
        }
        let alignment_unit = row_alignment.max(1);
        let total_padded_rows = cumulative_rows.div_ceil(alignment_unit) * alignment_unit;
        let first_row_by_shard =
            partition_rows_across_shards(total_padded_rows, total_shards.max(1) as u64);
        Self {
            prime_moduli_by_head,
            first_row_by_head,
            first_row_by_shard,
            total_padded_rows,
            heads_per_ngram_order: heads_per_ngram_order.max(1),
        }
    }

    #[must_use]
    pub fn head_vocabulary_sizes(&self) -> &[u64] {
        &self.prime_moduli_by_head
    }

    #[must_use]
    pub fn head_row_offsets(&self) -> &[u64] {
        &self.first_row_by_head
    }

    #[must_use]
    pub const fn padded_row_count(&self) -> u64 {
        self.total_padded_rows
    }

    #[must_use]
    pub fn unpadded_row_count(&self) -> u64 {
        self.prime_moduli_by_head.iter().sum()
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.first_row_by_shard.len()
    }

    #[must_use]
    pub fn shard_first_row(&self, shard_index: usize) -> Option<u64> {
        self.first_row_by_shard.get(shard_index).copied()
    }

    #[must_use]
    pub fn shard_row_count(&self, shard_index: usize) -> u64 {
        let stop_row = self
            .first_row_by_shard
            .get(shard_index + 1)
            .copied()
            .unwrap_or(self.total_padded_rows);
        stop_row - self.first_row_by_shard[shard_index]
    }

    /// Maps `global_row_id` to `(shard_index, shard_local_row)`.
    #[must_use]
    pub fn shard_and_local_row(&self, global_row_id: u64) -> Option<(usize, u64)> {
        if global_row_id >= self.total_padded_rows {
            return None;
        }
        let shard_index = self
            .first_row_by_shard
            .partition_point(|&start_row| start_row <= global_row_id)
            - 1;
        Some((
            shard_index,
            global_row_id - self.first_row_by_shard[shard_index],
        ))
    }

    /// Resolves full shard and head coordinates (including whether a row sits in alignment padding).
    #[must_use]
    pub fn describe_global_row(&self, global_row_id: u64) -> Option<NgramRowCoordinate> {
        let (shard_index, shard_local_row) = self.shard_and_local_row(global_row_id)?;
        if global_row_id >= self.unpadded_row_count() {
            return Some(NgramRowCoordinate {
                global_row_id,
                shard_index,
                shard_local_row,
                head_index: None,
                head_local_row: None,
                ngram_order: None,
            });
        }
        let head_index = self
            .first_row_by_head
            .partition_point(|&head_start| head_start <= global_row_id)
            - 1;
        let head_local_row = global_row_id - self.first_row_by_head[head_index];
        let ngram_order = 2 + (head_index as u32 / self.heads_per_ngram_order);
        Some(NgramRowCoordinate {
            global_row_id,
            shard_index,
            shard_local_row,
            head_index: Some(head_index),
            head_local_row: Some(head_local_row),
            ngram_order: Some(ngram_order),
        })
    }
}

fn partition_rows_across_shards(total_rows: u64, shard_count: u64) -> Vec<u64> {
    let quotient_rows = total_rows / shard_count;
    let remainder_shards = total_rows % shard_count;
    let mut shard_starts = Vec::with_capacity(shard_count as usize);
    let mut running_start = 0_u64;
    for shard_slot in 0..shard_count {
        shard_starts.push(running_start);
        running_start += quotient_rows + u64::from(shard_slot < remainder_shards);
    }
    shard_starts
}

fn smallest_prime_above(lower_bound: u64) -> u64 {
    let mut probe = lower_bound + 1;
    while !check_odd_trial_primality(probe) {
        probe += 1;
    }
    probe
}

fn check_odd_trial_primality(number: u64) -> bool {
    if number < 2 {
        return false;
    }
    if number.is_multiple_of(2) {
        return number == 2;
    }
    let mut factor = 3_u64;
    while factor * factor <= number {
        if number.is_multiple_of(factor) {
            return false;
        }
        factor += 2;
    }
    true
}
