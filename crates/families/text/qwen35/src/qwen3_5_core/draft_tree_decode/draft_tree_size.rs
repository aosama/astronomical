//! How many nodes a draft tree verifies past its anchor, chosen once per
//! target when its drafter loads.
//!
//! A round pays the target's forward over every tree row, and the tokens
//! it keeps grow more slowly with every row, so the best size is where one more row
//! costs more than the tokens it adds. The two target kinds land far apart:
//!
//! - A dense target reads every weight once a forward whatever its rows,
//!   so a plain step is already expensive and extra rows are nearly free.
//!   TensorFold's 15-node tree serves the 27B.
//! - A mixture-of-experts target reads each row's own experts, so every row
//!   adds about 1.6 ms of expert reads to a plain step of about 14 ms on the
//!   35B-A3B, and a fifth row passes the four the row-exact tree attention
//!   kernel verifies. It drafts a 3-node tree: a 4-row round.
//!
//! What a larger tree keeps on code at temperature 0.7, on the 35B-A3B
//! OptiQ 4-bit pair (`cargo measure-dflash2-tree-rounds`, the 3- to 6-node
//! comparison; tokens a round, the bonus token included):
//!
//! | Nodes | After a short prompt | After a long prompt |
//! |---|---|---|
//! | 3 (this rule) | 2.92 | 2.78 |
//! | 4 | 3.28 | 3.25 |
//! | 5 | 3.79 | 3.49 |
//! | 6 | 3.94 | 3.76 |
//!
//! Code keeps more with every node than the 3-node rule was chosen on, so a
//! 4- or 5-node tree may pay for coders. That is not settled: it needs what
//! a round costs at each size from the profiler, and that journey's own
//! timings wait on the GPU at every stage, so they are not the served
//! round's. Until then the rule stays at 3.
//!
//! The nodes stay free to branch rather than forming a chain: a chain
//! wastes its later nodes whenever its first guess is rejected, where a
//! tree spends them on alternatives for the next token.

use engine_core::speculative_decoding::dflash_drafter::DraftTreeOptions;

/// Nodes past the anchor for a mixture-of-experts target: a 4-row round.
pub const MIXTURE_OF_EXPERTS_NODE_BUDGET: usize = 3;

/// The tree options a target drafts with: the default (TensorFold's 15-node
/// tree) for a dense target, and the small tree for a target with experts.
#[must_use]
pub fn draft_tree_options_for_target(expert_count: u32) -> DraftTreeOptions {
    let default_options = DraftTreeOptions::default();
    if expert_count == 0 {
        return default_options;
    }
    DraftTreeOptions {
        node_budget: MIXTURE_OF_EXPERTS_NODE_BUDGET,
        ..default_options
    }
}
