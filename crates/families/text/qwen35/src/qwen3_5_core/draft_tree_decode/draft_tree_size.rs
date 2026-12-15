//! How many nodes a draft tree verifies past its anchor, chosen once per
//! target when its drafter loads.
//!
//! One DFlash2 forward serves every target. The tree size is a separate
//! policy, because a round pays the target's forward over every tree row and
//! the tokens it keeps grow more slowly than the rows. The policy is a short
//! list of measured shapes, not one budget for every model with experts:
//!
//! - A dense target reads every weight once a forward whatever its rows,
//!   so a plain step is already expensive and extra rows are nearly free.
//!   TensorFold's 15-node tree serves the 27B.
//! - A mixture-of-experts target whose full attention has 6 or 8 query heads
//!   per key-value head was priced on the 35B-A3B across 8 GB, 16 GB and 24 GB
//!   under cold `macos_file_cache` streaming and held-in-memory serving. The
//!   row-exact tree attention kernel supports up to `MAXIMUM_ROW_TILE_COUNT * 16`
//!   vectors (16 rows for query group 8). While a 4-node tree (5 rows) slightly
//!   helps 8–10 GB cold short prompts, it expands the per-round routed expert
//!   union by ~25% and increases verify cost, regressing 16 GB short decode by
//!   13% (60.2 vs 69.5 tok/s), 16 GB long decode by 11% (52.4 vs 58.6 tok/s),
//!   and 24 GB held-in-memory long decode by 11% (82.1 vs 92.1 tok/s). On
//!   `Qwen4-35B-A3B` (query group 8 with 10 Qwen Sparse Attention layers),
//!   widening from 3 nodes (4 rows) to 5 nodes (6 rows) also crosses
//!   `INDEXER_DIRECT_MAX_QUERY_ROWS = 4`, dropping 5,000-token `measure-speed`
//!   decode from 89.9 tok/s to 72.9 tok/s. That shape therefore keeps a 3-node
//!   tree: a 4-row round.
//! - Any other query group keeps that same 3-node budget and names the
//!   35B-A3B as the shape it is borrowing. The Ornith 122B is in this set:
//!   32 query heads over 2 key-value heads (a group of 16, which the row-exact
//!   kernel verifies up to 8 rows) and a drafter block of 16. Its block can keep
//!   more tokens than 4 rows, but a larger tree is not chosen from the block
//!   size alone. It waits on a priced round for that query group (#2962).
//!
//! What a larger tree keeps on code at temperature 0.7, on the 35B-A3B
//! OptiQ 4-bit pair (`cargo measure dflash2-tree-rounds`, the 3- to 6-node
//! comparison; tokens a round, the bonus token included):
//!
//! | Nodes | After a short prompt | After a long prompt |
//! |---|---|---|
//! | 3 (priced budget) | 2.92 | 2.78 |
//! | 4 | 3.28 | 3.25 |
//! | 5 | 3.79 | 3.49 |
//! | 6 | 3.94 | 3.76 |
//!
//! Code keeps more with every node than the 3-node budget was chosen on, so a
//! 4- or 5-node tree may pay for coders. That is not settled: it needs what
//! a round costs at each size from the profiler, and that journey's own
//! timings wait on the GPU at every stage, so they are not the served
//! round's. Until a shape has that price, it keeps the closest priced budget.
//!
//! The nodes stay free to branch rather than forming a chain: a chain
//! wastes its later nodes whenever its first guess is rejected, where a
//! tree spends them on alternatives for the next token.

use engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions;

/// Nodes past the anchor for a priced mixture-of-experts target: a 4-row round.
pub const MIXTURE_OF_EXPERTS_NODE_BUDGET: usize = 3;

/// Query groups whose mixture-of-experts tree was priced on the 35B-A3B.
const PRICED_MIXTURE_OF_EXPERTS_QUERY_GROUPS: [u32; 2] = [6, 8];

/// The facts the tree budget is allowed to see. A new budget is a new match
/// on these facts after that shape's round has been priced, not a new drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftTreeTargetShape {
    /// Routed experts in one layer. Zero is a dense target.
    pub expert_count: u32,
    /// Full-attention query heads that share one key-value head.
    pub query_heads_per_key_value_head: u32,
    /// Tokens the drafter fills in one block, including the anchor row.
    pub drafter_block_size: u32,
}

/// Query heads that share one key-value head. A target with no key-value
/// heads reports zero so the policy can still name an unpriced group.
#[must_use]
pub fn query_heads_per_key_value_head(query_head_count: u32, key_value_head_count: u32) -> u32 {
    if key_value_head_count == 0 {
        return 0;
    }
    query_head_count / key_value_head_count
}

/// The tree options a target drafts with.
#[must_use]
pub fn draft_tree_options_for_target(shape: DraftTreeTargetShape) -> DraftTreeOptions {
    let default_options = DraftTreeOptions::default();
    if shape.expert_count == 0 {
        return default_options;
    }
    DraftTreeOptions {
        node_budget: mixture_of_experts_node_budget(shape),
        ..default_options
    }
}

/// The priced 35B-A3B budget for query groups 6 and 8. Every other group,
/// including the 122B's group of 16, keeps that budget. A longer block does
/// not raise it: on that model one short round spent 7.9 ms in the drafter
/// and 440 ms verifying the block, and the visible GPU work was the expert
/// gather, so another row is another gather. The result is also capped at
/// the proposals in the drafter block.
fn mixture_of_experts_node_budget(shape: DraftTreeTargetShape) -> usize {
    let priced_budget =
        if PRICED_MIXTURE_OF_EXPERTS_QUERY_GROUPS.contains(&shape.query_heads_per_key_value_head) {
            MIXTURE_OF_EXPERTS_NODE_BUDGET
        } else {
            unpriced_query_group_node_budget()
        };
    priced_budget.min(proposals_in_drafter_block(shape.drafter_block_size))
}

/// Budget for a query group whose round has not been priced. It stays on the
/// 35B-A3B figure until a profiler comparison names a replacement.
fn unpriced_query_group_node_budget() -> usize {
    MIXTURE_OF_EXPERTS_NODE_BUDGET
}

/// Proposal rows in one drafter block, after its anchor row.
fn proposals_in_drafter_block(drafter_block_size: u32) -> usize {
    drafter_block_size.saturating_sub(1) as usize
}
