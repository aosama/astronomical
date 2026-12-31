//! How many nodes and branching factor a draft tree verifies past its anchor,
//! chosen once per target when its drafter loads.
//!
//! One DFlash2 forward serves every target. The tree shape is a separate
//! policy, because a round pays the target's forward over every tree row and
//! the tokens it keeps grow more slowly than the rows:
//!
//! - A dense target reads every weight once a forward whatever its rows,
//!   so a plain step is already expensive and extra rows are nearly free.
//!   TensorFold's 15-node branching tree serves large dense targets
//!   (`hidden_size >= COMPACT_DENSE_HIDDEN_SIZE_THRESHOLD`), with
//!   `DenseBlockWidener` (`8 <-> 16`) and single-path collapse optimizing
//!   low-acceptance and nearly-linear rounds. Compact dense targets
//!   (`hidden_size < COMPACT_DENSE_HIDDEN_SIZE_THRESHOLD`, e.g. 2B/4B) have
//!   fast enough plain steps that 16-row verification outweighs extra accepted
//!   tokens, so they cap at `COMPACT_DENSE_NODE_BUDGET = 7` (8 verify rows).
//! - A mixture-of-experts target serves DFlash2 as a **linear causal chain**
//!   (`children_per_node = 1`, up to `MIXTURE_OF_EXPERTS_NODE_BUDGET = 7`
//!   proposals = 8 verify rows, capped by the drafter block). Coherent
//!   single-path continuations reuse routed experts across adjacent tokens,
//!   require zero post-verify `astro_decoder_state_cache` compaction, and keep
//!   Flash-Next / Qwen 4 100% on the fast `is_linear_chain` `sparse_block_sdpa`
//!   and `NQ = 1..=8` sparse indexer kernels at all context lengths (#3173,
//!   #3175). `DraftPolicy` then dynamically selects the throughput-maximizing
//!   verify width `T*` from discrete buckets (`&[1, 2, 4, 6, 8]`) bounded by
//!   calibrated acceptance, factored latency `s * b(T)`, and `MemoryLedger`
//!   headroom.

use engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions;

/// Maximum linear proposals past the anchor for a sparse mixture-of-experts
/// target: an 8-row causal-chain verify ceiling (`anchor + 7 proposals`),
/// dynamically pruned per round by `DraftPolicy` (`&[1, 2, 4, 6, 8]`).
pub const MIXTURE_OF_EXPERTS_NODE_BUDGET: usize = 7;

/// Linear causal-chain branching factor for sparse mixture-of-experts targets.
pub const MIXTURE_OF_EXPERTS_CHILDREN_PER_NODE: usize = 1;

/// Hidden width below which a dense target is considered compact (e.g. 2B/4B
/// models with `hidden_size <= 2560`): plain decode is fast enough that 16-row
/// verification outweighs the extra accepted tokens, so the branching tree caps
/// at `COMPACT_DENSE_NODE_BUDGET` (8 verify rows; paired benchmarks on 2-bit
/// Bonsai 4B measured 203.8 vs 178.2 tok/s at 8 vs 16 rows, and on 2B measured
/// 181.8–207.0 vs 145.8 tok/s).
pub const COMPACT_DENSE_HIDDEN_SIZE_THRESHOLD: u32 = 4_096;

/// Maximum branching proposals past the anchor for a compact dense target
/// (`anchor + 7 proposals = 8` verify rows; `DraftPolicy` selects `[1, 4, 8]`).
pub const COMPACT_DENSE_NODE_BUDGET: usize = 7;

/// The facts the tree budget is allowed to see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftTreeTargetShape {
    /// Routed experts in one layer. Zero is a dense target.
    pub expert_count: u32,
    /// Target model hidden width. Zero when unspecified (keeps the default
    /// 15-node dense branching tree).
    pub hidden_size: u32,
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
    if shape.expert_count == 0 {
        if shape.hidden_size > 0 && shape.hidden_size < COMPACT_DENSE_HIDDEN_SIZE_THRESHOLD {
            return DraftTreeOptions::dense_branching_tree_with_budget(COMPACT_DENSE_NODE_BUDGET);
        }
        return DraftTreeOptions::dense_branching_tree();
    }
    let options = DraftTreeOptions::linear_causal_chain(mixture_of_experts_node_budget(shape));
    debug_assert_eq!(
        options.children_per_node,
        MIXTURE_OF_EXPERTS_CHILDREN_PER_NODE
    );
    options
}

/// Linear causal-chain node budget for sparse mixture-of-experts targets: up to
/// `MIXTURE_OF_EXPERTS_NODE_BUDGET` (7 proposals = 8 verify rows), capped at
/// the proposals in the drafter block and at the row-exact attention tile
/// limit when a query group cannot verify 8 rows.
fn mixture_of_experts_node_budget(shape: DraftTreeTargetShape) -> usize {
    let attention_tile_proposal_cap = if shape.query_heads_per_key_value_head == 0 {
        MIXTURE_OF_EXPERTS_NODE_BUDGET
    } else {
        let max_rows = (128 / shape.query_heads_per_key_value_head as usize).max(1);
        max_rows.saturating_sub(1).max(1)
    };
    MIXTURE_OF_EXPERTS_NODE_BUDGET
        .min(attention_tile_proposal_cap)
        .min(proposals_in_drafter_block(shape.drafter_block_size))
}

/// Proposal rows in one drafter block, after its anchor row.
fn proposals_in_drafter_block(drafter_block_size: u32) -> usize {
    drafter_block_size.saturating_sub(1) as usize
}
