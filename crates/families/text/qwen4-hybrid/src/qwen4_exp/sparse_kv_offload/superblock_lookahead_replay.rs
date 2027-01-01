//! Offline trace-replay evaluator for cross-layer super-block `L2`-ball
//! lookahead prefetching in [`super::OffloadedSparseKvSession`] (#3592).
//!
//! Follows Astronomical's replay-first discipline: before enabling speculative
//! SSD read-ahead across the 3-GDN-layer gap between adjacent QSA full-attention
//! layers (`3 -> 7 -> 11 -> ...`), evaluate recorded or synthetic multi-layer
//! traces (`proxy_queries`, target `superblock_centroids` / `superblock_radii`,
//! and ground-truth `actual_kept_blocks`) against an LRU `SparseKvPool` model to
//! measure net SSD block misses saved, wasted read blocks, and useful pool
//! evictions caused by false-positive prefetches.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::qwen4_exp::sparse_attention_superblocks::QSA_SUPERBLOCK_BLOCKS;

const INDEXER_HEADS: usize = 4;
const INDEXER_HEAD_DIM: usize = 128;

/// One QSA layer step in an offline lookahead trace.
#[derive(Clone, Debug)]
pub struct LayerSuperblockTrace {
    pub layer_index: u16,
    /// Proxy `[4, 128]` query vectors available before the 3 intervening GDN layers run.
    pub proxy_queries: [[f32; INDEXER_HEAD_DIM]; INDEXER_HEADS],
    /// Target layer's completed super-block centroids (`[G, 128]`).
    pub superblock_centroids: Vec<[f32; INDEXER_HEAD_DIM]>,
    /// Target layer's conservative super-block Euclidean radii (`[G]`).
    pub superblock_radii: Vec<f32>,
    /// Ground-truth deduplicated block indices (`0 .. G * 32`) selected when the
    /// target layer actually executes.
    pub actual_kept_blocks: Vec<u32>,
}

/// Replay parameters matching [`super::OffloadedSparseKvConfig`] and prefetch cap.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SuperblockLookaheadReplayConfig {
    /// Total 4-token KV block slots across the shared DRAM `SparseKvPool`.
    pub pool_slot_capacity: usize,
    /// Maximum 32-block super-blocks prefetched per target layer step.
    pub prefetch_superblock_budget: usize,
    /// Bytes per 4-token KV block (`2 * kv_heads * 4 * head_dim * elem_bytes`).
    pub bytes_per_kv_block: u64,
}

/// Quantitative verdict produced by [`evaluate_superblock_lookahead_replay`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SuperblockLookaheadReplayVerdict {
    pub evaluated_layer_steps: usize,
    pub baseline_ssd_miss_blocks: u64,
    pub lookahead_ssd_miss_blocks: u64,
    pub prefetched_blocks_total: u64,
    pub prefetched_hit_blocks: u64,
    pub wasted_prefetch_blocks: u64,
    pub wasted_prefetch_read_bytes: u64,
    pub useful_blocks_evicted_by_prefetch: u64,
    pub superblock_recall: f64,
}

impl SuperblockLookaheadReplayVerdict {
    /// Fraction of prefetched blocks that were genuinely demanded by the target layer.
    #[must_use]
    pub fn prefetch_precision(&self) -> f64 {
        if self.prefetched_blocks_total == 0 {
            return 0.0;
        }
        self.prefetched_hit_blocks as f64 / self.prefetched_blocks_total as f64
    }

    /// True only when offline replay proves lookahead reduces synchronous SSD
    /// demand misses by at least 15%, achieves >= 25% block-level precision
    /// within 32-block super-blocks, and does not cause net eviction regression.
    #[must_use]
    pub fn recommends_enabling_lookahead(&self) -> bool {
        if self.baseline_ssd_miss_blocks == 0 || self.prefetched_blocks_total == 0 {
            return false;
        }
        let required_ceiling = (self.baseline_ssd_miss_blocks * 85) / 100;
        self.lookahead_ssd_miss_blocks <= required_ceiling
            && self.prefetch_precision() >= 0.25
            && self.useful_blocks_evicted_by_prefetch * 2 <= self.prefetched_hit_blocks
    }
}

/// Simulates baseline demand-only LRU paging vs cross-layer super-block
/// `L2`-ball lookahead prefetching over `traces`.
#[must_use]
pub fn evaluate_superblock_lookahead_replay(
    traces: &[LayerSuperblockTrace],
    config: SuperblockLookaheadReplayConfig,
) -> SuperblockLookaheadReplayVerdict {
    if traces.is_empty() || config.pool_slot_capacity == 0 {
        return SuperblockLookaheadReplayVerdict::default();
    }
    let baseline_misses = simulate_demand_only_lru(traces, config.pool_slot_capacity);
    simulate_lookahead_lru(traces, config, baseline_misses)
}

fn simulate_demand_only_lru(traces: &[LayerSuperblockTrace], capacity: usize) -> u64 {
    let mut lru = LruBlockPool::new(capacity);
    let mut misses = 0_u64;
    for step in traces {
        for &block_id in &step.actual_kept_blocks {
            if !lru.access_or_insert((step.layer_index, block_id)).was_hit {
                misses += 1;
            }
        }
    }
    misses
}

fn simulate_lookahead_lru(
    traces: &[LayerSuperblockTrace],
    config: SuperblockLookaheadReplayConfig,
    baseline_ssd_miss_blocks: u64,
) -> SuperblockLookaheadReplayVerdict {
    let mut lru = LruBlockPool::new(config.pool_slot_capacity);
    let mut future_demand_counts: HashMap<(u16, u32), usize> = HashMap::new();
    for step in traces {
        for &block_id in &step.actual_kept_blocks {
            *future_demand_counts
                .entry((step.layer_index, block_id))
                .or_insert(0) += 1;
        }
    }
    let mut verdict = SuperblockLookaheadReplayVerdict {
        evaluated_layer_steps: traces.len(),
        baseline_ssd_miss_blocks,
        ..SuperblockLookaheadReplayVerdict::default()
    };
    let mut total_actual_blocks = 0_u64;
    let mut covered_actual_blocks = 0_u64;

    for step in traces {
        let ranked_sbs = rank_superblocks_by_upper_bound(step, config.prefetch_superblock_budget);
        let actual_set: HashSet<u32> = step.actual_kept_blocks.iter().copied().collect();
        apply_step_prefetch(
            step.layer_index,
            &ranked_sbs,
            &actual_set,
            &future_demand_counts,
            &mut lru,
            &mut verdict,
        );
        for &block_id in &step.actual_kept_blocks {
            total_actual_blocks += 1;
            let key = (step.layer_index, block_id);
            if lru.contains(key) {
                covered_actual_blocks += 1;
            }
            if !lru.access_or_insert(key).was_hit {
                verdict.lookahead_ssd_miss_blocks += 1;
            }
            if let Some(remaining) = future_demand_counts.get_mut(&key) {
                *remaining = remaining.saturating_sub(1);
            }
        }
    }
    verdict.wasted_prefetch_read_bytes = verdict
        .wasted_prefetch_blocks
        .saturating_mul(config.bytes_per_kv_block);
    if total_actual_blocks > 0 {
        verdict.superblock_recall = covered_actual_blocks as f64 / total_actual_blocks as f64;
    }
    verdict
}

fn apply_step_prefetch(
    layer_index: u16,
    ranked_superblocks: &[u32],
    actual_blocks: &HashSet<u32>,
    future_demand_counts: &HashMap<(u16, u32), usize>,
    lru: &mut LruBlockPool,
    verdict: &mut SuperblockLookaheadReplayVerdict,
) {
    let blocks_per_sb = QSA_SUPERBLOCK_BLOCKS as u32;
    for &sb_id in ranked_superblocks {
        let base_block = sb_id * blocks_per_sb;
        for local_offset in 0..blocks_per_sb {
            let block_id = base_block + local_offset;
            let key = (layer_index, block_id);
            if lru.contains(key) {
                continue;
            }
            let insert_outcome = lru.access_or_insert(key);
            verdict.prefetched_blocks_total += 1;
            if actual_blocks.contains(&block_id) {
                verdict.prefetched_hit_blocks += 1;
            } else {
                verdict.wasted_prefetch_blocks += 1;
            }
            if let Some(evicted_key) = insert_outcome.evicted
                && future_demand_counts.get(&evicted_key).copied().unwrap_or(0) > 0
            {
                verdict.useful_blocks_evicted_by_prefetch += 1;
            }
        }
    }
}

fn rank_superblocks_by_upper_bound(step: &LayerSuperblockTrace, budget: usize) -> Vec<u32> {
    let sb_count = step
        .superblock_centroids
        .len()
        .min(step.superblock_radii.len());
    if budget == 0 || sb_count == 0 {
        return Vec::new();
    }
    let inv_sqrt_d = (INDEXER_HEAD_DIM as f32).sqrt().recip();
    let query_norms: [f32; INDEXER_HEADS] = step
        .proxy_queries
        .map(|q_vec| q_vec.iter().map(|&val| val * val).sum::<f32>().sqrt());
    let mut scored: Vec<(u32, f32)> = (0..sb_count)
        .map(|sb_index| {
            let centroid = &step.superblock_centroids[sb_index];
            let radius = step.superblock_radii[sb_index];
            let mut upper_sum = 0.0_f32;
            for head_index in 0..INDEXER_HEADS {
                let dot: f32 = step.proxy_queries[head_index]
                    .iter()
                    .zip(centroid)
                    .map(|(&q_val, &c_val)| q_val * c_val)
                    .sum();
                let head_upper = inv_sqrt_d * (dot + query_norms[head_index] * radius);
                if head_upper > 0.0 {
                    upper_sum += head_upper;
                }
            }
            (sb_index as u32, upper_sum)
        })
        .collect();
    scored.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
    scored
        .into_iter()
        .take(budget)
        .map(|(sb_id, _)| sb_id)
        .collect()
}

struct PoolInsertOutcome {
    was_hit: bool,
    evicted: Option<(u16, u32)>,
}

struct LruBlockPool {
    capacity: usize,
    order: VecDeque<(u16, u32)>,
}

impl LruBlockPool {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            order: VecDeque::with_capacity(capacity),
        }
    }

    fn contains(&self, key: (u16, u32)) -> bool {
        self.order.contains(&key)
    }

    fn access_or_insert(&mut self, key: (u16, u32)) -> PoolInsertOutcome {
        if let Some(pos) = self.order.iter().position(|&existing| existing == key) {
            self.order.remove(pos);
            self.order.push_back(key);
            return PoolInsertOutcome {
                was_hit: true,
                evicted: None,
            };
        }
        let mut evicted = None;
        if self.order.len() >= self.capacity {
            evicted = self.order.pop_front();
        }
        self.order.push_back(key);
        PoolInsertOutcome {
            was_hit: false,
            evicted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_coherent_trace_step(
        layer_index: u16,
        target_sb: usize,
        sb_count: usize,
    ) -> LayerSuperblockTrace {
        let mut centroids = vec![[0.0_f32; INDEXER_HEAD_DIM]; sb_count];
        for (sb_idx, centroid) in centroids.iter_mut().enumerate() {
            centroid[sb_idx % INDEXER_HEAD_DIM] = if sb_idx == target_sb { 4.0 } else { -1.0 };
        }
        let radii = vec![0.15_f32; sb_count];
        let mut proxy_queries = [[0.0_f32; INDEXER_HEAD_DIM]; INDEXER_HEADS];
        for q_head in &mut proxy_queries {
            q_head[target_sb % INDEXER_HEAD_DIM] = 2.5;
        }
        let base = (target_sb as u32) * (QSA_SUPERBLOCK_BLOCKS as u32);
        let actual_kept_blocks: Vec<u32> = (0..16).map(|offset| base + offset).collect();
        LayerSuperblockTrace {
            layer_index,
            proxy_queries,
            superblock_centroids: centroids,
            superblock_radii: radii,
            actual_kept_blocks,
        }
    }

    #[test]
    fn should_recommend_lookahead_when_adjacent_layers_share_clustered_superblocks() {
        let traces = vec![
            build_coherent_trace_step(3, 5, 32),
            build_coherent_trace_step(7, 11, 32),
        ];
        let verdict = evaluate_superblock_lookahead_replay(
            &traces,
            SuperblockLookaheadReplayConfig {
                pool_slot_capacity: 128,
                prefetch_superblock_budget: 1,
                bytes_per_kv_block: 8_192,
            },
        );
        assert_eq!(verdict.baseline_ssd_miss_blocks, 32);
        assert_eq!(verdict.lookahead_ssd_miss_blocks, 0);
        assert_eq!(verdict.prefetched_hit_blocks, 32);
        assert!(verdict.recommends_enabling_lookahead());
    }

    #[test]
    fn should_reject_lookahead_when_uncorrelated_queries_miss_and_evict_useful_pool_slots() {
        let mut step_a = build_coherent_trace_step(3, 2, 16);
        let mut step_b = build_coherent_trace_step(3, 2, 16);
        // Corrupt step_b's proxy query to point at unrelated superblock 9 while
        // ground truth still demands superblock 2 (already warm from step_a in a tight pool).
        step_b.proxy_queries = [[0.0_f32; INDEXER_HEAD_DIM]; INDEXER_HEADS];
        for q_head in &mut step_b.proxy_queries {
            q_head[9] = 3.0;
        }
        step_a.actual_kept_blocks = (64..96).collect();
        step_b.actual_kept_blocks = (64..96).collect();
        let verdict = evaluate_superblock_lookahead_replay(
            &[step_a, step_b],
            SuperblockLookaheadReplayConfig {
                pool_slot_capacity: 32,
                prefetch_superblock_budget: 1,
                bytes_per_kv_block: 8_192,
            },
        );
        assert!(!verdict.recommends_enabling_lookahead());
        assert!(verdict.useful_blocks_evicted_by_prefetch > 0);
    }

    #[test]
    fn should_handle_empty_and_zero_budget_boundary_traces_cleanly() {
        let empty = evaluate_superblock_lookahead_replay(
            &[],
            SuperblockLookaheadReplayConfig {
                pool_slot_capacity: 64,
                prefetch_superblock_budget: 2,
                bytes_per_kv_block: 4_096,
            },
        );
        assert_eq!(empty.evaluated_layer_steps, 0);
        assert!(!empty.recommends_enabling_lookahead());

        let zero_budget = evaluate_superblock_lookahead_replay(
            &[build_coherent_trace_step(3, 1, 8)],
            SuperblockLookaheadReplayConfig {
                pool_slot_capacity: 64,
                prefetch_superblock_budget: 0,
                bytes_per_kv_block: 4_096,
            },
        );
        assert_eq!(zero_budget.prefetched_blocks_total, 0);
        assert!(!zero_budget.recommends_enabling_lookahead());
    }
}
