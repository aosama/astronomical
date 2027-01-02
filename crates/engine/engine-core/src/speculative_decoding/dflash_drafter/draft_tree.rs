//! The draft tree: a best-first search over the drafter's candidate lattice
//! for the branches most likely to match what the target emits.
//!
//! Ported from TensorFold's DFlash tree selector (release 1.2.0,
//! `zig/src/families/qwen27/dflash/selector.zig`, Apache-2.0, Copyright 2026
//! TensorFold contributors). One drafter pass scores `topk` candidates at each
//! of `depth` slots; the tree conditions each candidate on its parent through
//! the selector's low-rank edge term, so different branches rank the same
//! slot's candidates differently. Every node's score is a log-probability
//! over its slot's candidates, a path's score their sum, and the search keeps
//! the `node_budget` best paths, expanding each node's `children_per_node`
//! best children. Verifying a whole tree costs about what one path does (16
//! rows against 8 measured 62 against 59 ms of projections on the 27B), and a
//! branch that misses still leaves its siblings to match.

use super::drafter_configuration::DrafterGeneration;

/// The candidate lattice of one drafted block, read back from the GPU once.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftLattice {
    /// Slots in the block after the anchor.
    pub depth: usize,
    /// Candidates kept at each slot.
    pub candidate_count: usize,
    /// `[depth][candidate_count]` token ids.
    pub candidate_ids: Vec<u32>,
    /// `[depth][candidate_count]` the drafter head's logit for each candidate.
    pub unary_scores: Vec<f32>,
    /// `[candidate_count]` edge score of each first-slot candidate after the anchor.
    pub anchor_edge_scores: Vec<f32>,
    /// `[depth - 1][candidate_count][candidate_count]`: the edge score of slot
    /// `s + 1`'s candidate `j` after slot `s`'s candidate `i`, at `[s][i][j]`.
    pub edge_scores: Vec<f32>,
}

impl DraftLattice {
    /// The lattice of a drafter without a candidate selector: each slot's
    /// candidates and head logits, with every edge zero, so the tree ranks a
    /// slot's candidates the same under every parent.
    pub fn without_edges(
        depth: usize,
        candidate_count: usize,
        candidate_ids: Vec<u32>,
        unary_scores: Vec<f32>,
    ) -> Self {
        Self {
            depth,
            candidate_count,
            candidate_ids,
            unary_scores,
            anchor_edge_scores: vec![0.0; candidate_count],
            edge_scores: vec![0.0; depth.saturating_sub(1) * candidate_count * candidate_count],
        }
    }
}

/// TensorFold's selector settings; `Default` gives the values its serial
/// loop uses on chips with matrix units (`loneSelection`: 16 children a node,
/// so an uncertain slot can spend the whole budget on siblings).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftTreeOptions {
    /// Nodes in the tree besides its root (the anchor): rows verified past it.
    pub node_budget: usize,
    pub children_per_node: usize,
    /// Divides every candidate's score before its slot's normalization:
    /// above 1 it flattens the slot, so deep paths are not starved.
    pub score_temperature: f64,
    /// Weight of the parent-conditioned edge term against the head's logit.
    pub edge_weight: f64,
    /// Weight of the keyed noise added to each score when sampling.
    pub noise_weight: f64,
    /// The request's sampling temperature, applied only with noise.
    pub sampling_temperature: f64,
    /// Optional positive logit softcap (`cap * tanh(score / cap)`) applied
    /// after adding the selector edge correction (`selector_softcap_mode ==
    /// "after_correction"`).
    pub post_edge_logit_softcap: Option<f64>,
    /// When true (`temet_v8_config.bypass_slot0_selector`), slot 0 uses raw
    /// unary head logits without adding the bilinear selector edge correction.
    pub bypass_slot0_selector: bool,
}

/// Default selector parameters for dense branching trees (`children = 16`).
pub const DENSE_BRANCHING_TREE_SCORE_TEMPERATURE: f64 = 1.5;
pub const DENSE_BRANCHING_TREE_EDGE_WEIGHT: f64 = 0.6;
pub const DENSE_BRANCHING_TREE_NOISE_WEIGHT: f64 = 0.7;

/// Selector parameters for linear causal chains (`children = 1`), matching
/// TensorFold's linear-chain DFlash2 selector (`edge = 1.0`,
/// `noise_weight = 1.0`) with unflattened slot probabilities
/// (`score_temperature = 1.0`) so `DraftPolicy` reliability bins see calibrated
/// step confidences instead of `tau = 1.5`-compressed probabilities.
pub const LINEAR_CAUSAL_CHAIN_SCORE_TEMPERATURE: f64 = 1.0;
pub const LINEAR_CAUSAL_CHAIN_EDGE_WEIGHT: f64 = 1.0;
pub const LINEAR_CAUSAL_CHAIN_NOISE_WEIGHT: f64 = 1.0;

impl DraftTreeOptions {
    /// Branching-tree selector settings for dense targets where extra sibling
    /// rows share one weight read (`children_per_node = 16`).
    #[must_use]
    pub const fn dense_branching_tree() -> Self {
        Self::dense_branching_tree_with_budget(15)
    }

    /// Branching-tree selector settings with an explicit proposal budget, used
    /// by compact dense targets (e.g. 2B/4B) where 16-row verification costs
    /// substantially more than 8-row verification relative to a plain step.
    #[must_use]
    pub const fn dense_branching_tree_with_budget(node_budget: usize) -> Self {
        Self {
            node_budget,
            children_per_node: 16,
            score_temperature: DENSE_BRANCHING_TREE_SCORE_TEMPERATURE,
            edge_weight: DENSE_BRANCHING_TREE_EDGE_WEIGHT,
            noise_weight: DENSE_BRANCHING_TREE_NOISE_WEIGHT,
            sampling_temperature: 1.0,
            post_edge_logit_softcap: None,
            bypass_slot0_selector: false,
        }
    }

    /// Linear causal-chain selector settings for MoE and Qwen 4 targets where
    /// every slot commits to a single continuation (`children_per_node = 1`).
    /// Full edge and keyed-noise weights align the single greedy/sampled chain
    /// with the target's parent-conditioned and keyed-Gumbel choices without
    /// sibling hedging.
    #[must_use]
    pub const fn linear_causal_chain(node_budget: usize) -> Self {
        Self {
            node_budget,
            children_per_node: 1,
            score_temperature: LINEAR_CAUSAL_CHAIN_SCORE_TEMPERATURE,
            edge_weight: LINEAR_CAUSAL_CHAIN_EDGE_WEIGHT,
            noise_weight: LINEAR_CAUSAL_CHAIN_NOISE_WEIGHT,
            sampling_temperature: 1.0,
            post_edge_logit_softcap: None,
            bypass_slot0_selector: false,
        }
    }

    /// Compact branching-tree selector settings for resident sparse MoE targets
    /// (`children_per_node = 3`, default `node_budget = 7` -> 8 verify rows, #3778),
    /// paired with `collapse_to_linear_chain_if_nearly_single_path` so confident
    /// rounds stay linear while uncertain rounds hedge with siblings.
    #[must_use]
    pub const fn moe_branching_tree(node_budget: usize) -> Self {
        Self {
            node_budget,
            children_per_node: 3,
            score_temperature: DENSE_BRANCHING_TREE_SCORE_TEMPERATURE,
            edge_weight: DENSE_BRANCHING_TREE_EDGE_WEIGHT,
            noise_weight: DENSE_BRANCHING_TREE_NOISE_WEIGHT,
            sampling_temperature: 1.0,
            post_edge_logit_softcap: None,
            bypass_slot0_selector: false,
        }
    }

    /// Converts these options to the linear causal-chain search profile while
    /// preserving the current `node_budget`, `sampling_temperature`,
    /// `post_edge_logit_softcap`, and `bypass_slot0_selector`.
    #[must_use]
    pub const fn as_linear_causal_chain(self) -> Self {
        Self {
            sampling_temperature: self.sampling_temperature,
            post_edge_logit_softcap: self.post_edge_logit_softcap,
            bypass_slot0_selector: self.bypass_slot0_selector,
            ..Self::linear_causal_chain(self.node_budget)
        }
    }

    /// Returns `true` when tree expansion produces a single linear causal chain.
    #[must_use]
    pub const fn is_linear_chain(&self) -> bool {
        self.children_per_node <= 1
    }
}

impl Default for DraftTreeOptions {
    fn default() -> Self {
        Self::dense_branching_tree()
    }
}

/// The keyed noise the target samples with, drawn for a token at an absolute
/// position; the tree adds the same draws so its branches lean toward what
/// the keyed sampler will pick.
pub trait KeyedNoise {
    fn draw(&self, absolute_position: u64, token_id: u32) -> f64;
}

/// Rows of the block TensorFold drafts for a tree, the anchor included: its
/// `tree_block`, twice the 8 rows the 27B's drafter trained on.
pub const TENSORFOLD_TREE_BLOCK_ROW_COUNT: usize = 16;

/// Rows a tree round's drafted block holds, the anchor included: as deep as
/// a tree of `node_budget` nodes can reach, up to `longest_block_row_count`.
///
/// DFlash2 serves up to `TENSORFOLD_TREE_BLOCK_ROW_COUNT` (16 rows, masking
/// rows past the trained block from the trained rows in
/// `block_attention_visibility`). With row-exact dense verification (#2599),
/// 8-row and 16-row blocks emit identical text for the same keyed seed; on
/// dense Qwen 27B 16-row blocks gain +5% to +26% tokens/s across short code,
/// long code, and 10K prose (#2272), while MoE targets with `node_budget = 3`
/// stay capped at 4 rows.
#[must_use]
pub fn tree_block_row_count(node_budget: usize, longest_block_row_count: usize) -> usize {
    longest_block_row_count.min(node_budget + 1)
}

/// Longest draft block a serving tree round fills for `generation`: DFlash2
/// extrapolates checkpoints shorter than `TENSORFOLD_TREE_BLOCK_ROW_COUNT` to
/// 16 rows (keeping trained rows masked from later ones) while preserving
/// checkpoints trained on more than 16 rows; first-generation DFlash keeps its
/// checkpoint's trained block length.
#[must_use]
pub fn served_longest_block_row_count(
    generation: DrafterGeneration,
    trained_block_row_count: usize,
) -> usize {
    match generation {
        DrafterGeneration::DFlash2 => TENSORFOLD_TREE_BLOCK_ROW_COUNT.max(trained_block_row_count),
        DrafterGeneration::DFlash => trained_block_row_count,
    }
}

/// A tree of drafted tokens in the order they were chosen: every node comes
/// after its parent, so the rows can be verified in this order. Because
/// best-first search pops nodes in non-increasing cumulative reachability
/// (`reach_probabilities`), every prefix `0..t` forms the globally optimal
/// rooted subtree of size `t`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DraftTree {
    pub token_ids: Vec<u32>,
    /// Each node's parent index, or `None` when its parent is the anchor.
    pub parent_indices: Vec<Option<usize>>,
    /// Each node's slot: 0 for the anchor's children.
    pub depths: Vec<usize>,
    /// Cumulative path reachability probability (`exp(path_score)`) for each
    /// node in `(0.0, 1.0]`, non-increasing across the tree.
    pub reach_probabilities: Vec<f32>,
}

/// Piecewise linear cost model for Dinkelbach renewal-reward prefix pruning.
///
/// A verification pass over `1 + t` rows (anchor + `t` draft nodes) costs
/// `base_step_cost` for the anchor plus `low_row_marginal_cost` for rows
/// `2..=4` and `high_row_marginal_cost` for rows `>= 5`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenewalRewardCostModel {
    /// Latency (e.g. milliseconds) of a 1-row anchor forward.
    pub base_step_cost: f64,
    /// Marginal latency per additional row for rows `2..=4`.
    pub low_row_marginal_cost: f64,
    /// Marginal latency per additional row for rows `>= 5`.
    pub high_row_marginal_cost: f64,
    /// Observed session throughput (`tokens / cost_unit`), providing a floor on
    /// the renewal-reward ratio `lambda` so slow speculative steps prune harder.
    pub session_token_rate: f64,
    /// Upper clamp on the per-node admission threshold so high-probability
    /// drafts are never rejected by noisy short-window rate spikes.
    pub maximum_admission_threshold: f64,
}

impl RenewalRewardCostModel {
    #[must_use]
    pub fn marginal_cost_for_total_rows(&self, total_rows: usize) -> f64 {
        if total_rows <= 4 {
            self.low_row_marginal_cost
        } else {
            self.high_row_marginal_cost
        }
    }
}

impl DraftTree {
    /// Expected accepted tokens (including the guaranteed anchor bonus token)
    /// when verifying the first `node_count` draft nodes of this tree.
    #[must_use]
    pub fn expected_accepted_tokens(&self, node_count: usize) -> f64 {
        let clamped_count = node_count.min(self.reach_probabilities.len());
        let mut expected = 1.0;
        for &reach in &self.reach_probabilities[..clamped_count] {
            expected += f64::from(reach);
        }
        expected
    }

    /// Optimal prefix node count (`0..=max_nodes`) maximizing expected
    /// throughput `E[accepted_tokens] / cost(t)` via Dinkelbach renewal-reward
    /// pruning. Because nodes are ordered in non-increasing `reach_probabilities`,
    /// keeping the first `k` nodes yields the globally optimal rooted subtree.
    #[must_use]
    pub fn prefix_for_renewal_reward(
        &self,
        max_nodes: usize,
        cost_model: RenewalRewardCostModel,
    ) -> usize {
        let limit = max_nodes.min(self.reach_probabilities.len());
        if limit == 0 {
            return 0;
        }
        let base_cost = cost_model.base_step_cost.max(1e-6);
        let mut peak_rate = 1.0 / base_cost;
        let mut expected_tokens = 1.0;
        let mut cumulative_cost = base_cost;
        for (node_index, &reach) in self.reach_probabilities.iter().enumerate().take(limit) {
            let total_rows = node_index + 2;
            expected_tokens += f64::from(reach);
            cumulative_cost += cost_model.marginal_cost_for_total_rows(total_rows).max(0.0);
            let candidate_rate = expected_tokens / cumulative_cost.max(1e-6);
            if candidate_rate > peak_rate {
                peak_rate = candidate_rate;
            }
        }
        let lambda = peak_rate.max(cost_model.session_token_rate);
        let max_threshold = cost_model.maximum_admission_threshold.clamp(0.0, 1.0);
        let mut kept_nodes = 0usize;
        while kept_nodes < limit {
            let total_rows = kept_nodes + 2;
            let marginal_cost = cost_model.marginal_cost_for_total_rows(total_rows).max(0.0);
            let threshold = (lambda * marginal_cost).min(max_threshold);
            if f64::from(self.reach_probabilities[kept_nodes]) < threshold {
                break;
            }
            kept_nodes += 1;
        }
        kept_nodes
    }

    /// Truncates the tree in place to its first `kept_nodes` entries.
    pub fn truncate_to(&mut self, kept_nodes: usize) {
        self.token_ids.truncate(kept_nodes);
        self.parent_indices.truncate(kept_nodes);
        self.depths.truncate(kept_nodes);
        self.reach_probabilities.truncate(kept_nodes);
    }

    /// True when every node forms one linear chain (`parent[0] == None`,
    /// `parent[k] == Some(k - 1)`).
    #[must_use]
    pub fn is_linear_chain(&self) -> bool {
        self.parent_indices
            .iter()
            .enumerate()
            .all(|(node_index, parent_index)| {
                let expected = if node_index == 0 {
                    None
                } else {
                    Some(node_index - 1)
                };
                *parent_index == expected
            })
    }

    /// Per-node conditional confidence `reach[node] / reach[parent]` in `[0, 1]`.
    #[must_use]
    pub fn conditional_step_confidences(&self) -> Vec<f32> {
        let mut step_confidences = Vec::with_capacity(self.reach_probabilities.len());
        for (node_index, &reach) in self.reach_probabilities.iter().enumerate() {
            let parent_reach = match self.parent_indices.get(node_index).copied().flatten() {
                Some(parent_index) => self
                    .reach_probabilities
                    .get(parent_index)
                    .copied()
                    .unwrap_or(0.0),
                None => 1.0,
            };
            let conditional =
                if reach.is_finite() && parent_reach.is_finite() && parent_reach > 1e-6 {
                    (reach / parent_reach).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            step_confidences.push(conditional);
        }
        step_confidences
    }

    /// Collapses a nearly single-path tree (at least 80% of selected nodes on
    /// the deepest path and all off-path siblings totaling `<= 0.10` expected
    /// reach) into a plain linear chain so targets with linear-chain fast paths
    /// avoid branching masks and `astro_decoder_state_cache` compaction with
    /// negligible acceptance loss.
    ///
    /// Returns `true` when the tree is a linear chain after this call.
    pub fn collapse_to_linear_chain_if_nearly_single_path(&mut self) -> bool {
        const MINIMUM_PRIMARY_PATH_SHARE: f64 = 0.80;
        const MAXIMUM_OFF_PATH_REACH_SUM: f64 = 0.10;
        let total_nodes = self.token_ids.len();
        if total_nodes <= 1 || self.is_linear_chain() {
            return true;
        }
        let primary_path = self.deepest_primary_path_indices();
        let primary_share = primary_path.len() as f64 / total_nodes as f64;
        if primary_share < MINIMUM_PRIMARY_PATH_SHARE {
            return false;
        }
        let mut on_primary_path = vec![false; total_nodes];
        for &node_index in &primary_path {
            on_primary_path[node_index] = true;
        }
        let mut off_path_reach = 0.0f64;
        for (node_index, &is_primary) in on_primary_path.iter().enumerate() {
            if !is_primary {
                let reach = self
                    .reach_probabilities
                    .get(node_index)
                    .copied()
                    .unwrap_or(0.0);
                if reach.is_finite() && reach > 0.0 {
                    off_path_reach += f64::from(reach);
                }
            }
        }
        if off_path_reach > MAXIMUM_OFF_PATH_REACH_SUM {
            return false;
        }
        self.retain_linear_path(&primary_path);
        true
    }

    fn deepest_primary_path_indices(&self) -> Vec<usize> {
        let mut best_leaf_index = 0usize;
        for node_index in 1..self.token_ids.len() {
            let candidate_depth = self.depths[node_index];
            let best_depth = self.depths[best_leaf_index];
            let candidate_reach = self.reach_probabilities[node_index];
            let best_reach = self.reach_probabilities[best_leaf_index];
            if candidate_depth > best_depth
                || (candidate_depth == best_depth && candidate_reach > best_reach)
            {
                best_leaf_index = node_index;
            }
        }
        let mut path_reversed = Vec::with_capacity(self.depths[best_leaf_index] + 1);
        let mut cursor = Some(best_leaf_index);
        while let Some(node_index) = cursor {
            path_reversed.push(node_index);
            cursor = self.parent_indices.get(node_index).copied().flatten();
        }
        path_reversed.reverse();
        path_reversed
    }

    fn retain_linear_path(&mut self, primary_path: &[usize]) {
        let mut token_ids = Vec::with_capacity(primary_path.len());
        let mut parent_indices = Vec::with_capacity(primary_path.len());
        let mut depths = Vec::with_capacity(primary_path.len());
        let mut reach_probabilities = Vec::with_capacity(primary_path.len());
        for (chain_index, &old_index) in primary_path.iter().enumerate() {
            token_ids.push(self.token_ids[old_index]);
            parent_indices.push(if chain_index == 0 {
                None
            } else {
                Some(chain_index - 1)
            });
            depths.push(chain_index);
            reach_probabilities.push(self.reach_probabilities[old_index]);
        }
        self.token_ids = token_ids;
        self.parent_indices = parent_indices;
        self.depths = depths;
        self.reach_probabilities = reach_probabilities;
    }

    pub(super) fn push_frontier_node(&mut self, chosen: FrontierNode) -> usize {
        let chosen_index = self.token_ids.len();
        self.token_ids.push(chosen.token_id);
        self.parent_indices.push(chosen.parent_index);
        self.depths.push(chosen.depth);
        self.reach_probabilities
            .push(chosen.path_score.exp().clamp(0.0, 1.0) as f32);
        chosen_index
    }
}

/// A candidate waiting on the search frontier.
#[derive(Debug, Clone, Copy)]
pub(super) struct FrontierNode {
    pub(super) path_score: f64,
    pub(super) parent_index: Option<usize>,
    pub(super) candidate_index: usize,
    pub(super) token_id: u32,
    pub(super) depth: usize,
}

/// Where the next slot's candidates hang: under the anchor or a chosen node.
#[derive(Debug, Clone, Copy)]
struct ExpansionPoint {
    parent_index: Option<usize>,
    /// The parent's candidate index at its slot; None for the anchor.
    parent_candidate_index: Option<usize>,
    depth: usize,
    path_score: f64,
}

/// Searches `lattice` for the best `options.node_budget` nodes under the
/// anchor at `anchor_position`. With `keyed_noise`, slot `s` adds the draw at
/// `anchor_position + 1 + s`, the position the candidate would take.
pub fn best_first_draft_tree(
    lattice: &DraftLattice,
    anchor_position: u64,
    options: &DraftTreeOptions,
    keyed_noise: Option<&dyn KeyedNoise>,
) -> DraftTree {
    let scorer = SlotScorer {
        lattice,
        options,
        keyed_noise,
        anchor_position,
    };
    let mut frontier = Vec::new();
    let mut tree = DraftTree::default();
    if options.node_budget == 0 || lattice.depth == 0 {
        return tree;
    }
    scorer.expand(
        ExpansionPoint {
            parent_index: None,
            parent_candidate_index: None,
            depth: 0,
            path_score: 0.0,
        },
        &mut frontier,
    );
    while !frontier.is_empty() && tree.token_ids.len() < options.node_budget {
        let chosen = frontier.swap_remove(best_frontier_index(&frontier));
        let chosen_index = tree.push_frontier_node(chosen);
        if chosen.depth + 1 < lattice.depth {
            scorer.expand(
                ExpansionPoint {
                    parent_index: Some(chosen_index),
                    parent_candidate_index: Some(chosen.candidate_index),
                    depth: chosen.depth + 1,
                    path_score: chosen.path_score,
                },
                &mut frontier,
            );
        }
    }
    tree
}

/// The best frontier node: highest path score, ties to the earlier parent
/// (the anchor first), then the lower token id, as TensorFold orders them.
pub(super) fn best_frontier_index(frontier: &[FrontierNode]) -> usize {
    let mut best_index = 0;
    for (candidate_index, candidate) in frontier.iter().enumerate().skip(1) {
        if ranks_before(candidate, &frontier[best_index]) {
            best_index = candidate_index;
        }
    }
    best_index
}

fn ranks_before(left: &FrontierNode, right: &FrontierNode) -> bool {
    if left.path_score != right.path_score {
        return left.path_score > right.path_score;
    }
    let (left_parent, right_parent) = (parent_order(left), parent_order(right));
    if left_parent != right_parent {
        return left_parent < right_parent;
    }
    left.token_id < right.token_id
}

/// The anchor sorts before every chosen node.
fn parent_order(node: &FrontierNode) -> i64 {
    match node.parent_index {
        Some(parent_index) => parent_index as i64,
        None => -1,
    }
}

/// The indices of the `count` highest scores, best first, ties to the lower
/// index. A slot holds 16 candidates, so a selection pass per pick is cheap.
pub(super) fn best_candidates(slot_scores: &[f64], count: usize) -> Vec<usize> {
    let mut is_taken = vec![false; slot_scores.len()];
    let mut picked = Vec::with_capacity(count.min(slot_scores.len()));
    while picked.len() < count.min(slot_scores.len()) {
        let mut best: Option<usize> = None;
        for (candidate_index, score) in slot_scores.iter().enumerate() {
            let beats_best = match best {
                None => true,
                Some(best_index) => *score > slot_scores[best_index],
            };
            if !is_taken[candidate_index] && beats_best {
                best = Some(candidate_index);
            }
        }
        let Some(best_index) = best else { break };
        is_taken[best_index] = true;
        picked.push(best_index);
    }
    picked
}

struct SlotScorer<'search> {
    lattice: &'search DraftLattice,
    options: &'search DraftTreeOptions,
    keyed_noise: Option<&'search dyn KeyedNoise>,
    anchor_position: u64,
}

impl SlotScorer<'_> {
    /// Adds the best `children_per_node` candidates of the point's slot to
    /// the frontier, each scored as a log-probability over its slot.
    fn expand(&self, point: ExpansionPoint, frontier: &mut Vec<FrontierNode>) {
        let slot_scores = self.normalized_slot_scores(point);
        let row_start = point.depth * self.lattice.candidate_count;
        for candidate_index in best_candidates(&slot_scores, self.options.children_per_node) {
            frontier.push(FrontierNode {
                path_score: point.path_score + slot_scores[candidate_index],
                parent_index: point.parent_index,
                candidate_index,
                token_id: self.lattice.candidate_ids[row_start + candidate_index],
                depth: point.depth,
            });
        }
    }

    /// `(unary + edge_weight * edge) / temperature + noise_weight * noise`,
    /// over `score_temperature`, then log-softmax over the slot.
    fn normalized_slot_scores(&self, point: ExpansionPoint) -> Vec<f64> {
        let candidate_count = self.lattice.candidate_count;
        let temperature = match self.keyed_noise {
            Some(_) => self.options.sampling_temperature.max(1e-6),
            None => 1.0,
        };
        let row_start = point.depth * candidate_count;
        let mut scores = Vec::with_capacity(candidate_count);
        for candidate_index in 0..candidate_count {
            let unary = f64::from(self.lattice.unary_scores[row_start + candidate_index]);
            let edge = self.edge_score(point, candidate_index);
            let combined = unary + self.options.edge_weight * edge;
            let capped = apply_optional_softcap(combined, self.options.post_edge_logit_softcap);
            let mut score = capped / temperature;
            if let Some(keyed_noise) = self.keyed_noise {
                let candidate_position = self.anchor_position + 1 + point.depth as u64;
                let token_id = self.lattice.candidate_ids[row_start + candidate_index];
                score += self.options.noise_weight * keyed_noise.draw(candidate_position, token_id);
            }
            scores.push(score / self.options.score_temperature);
        }
        log_softmax_in_place(&mut scores);
        scores
    }

    fn edge_score(&self, point: ExpansionPoint, candidate_index: usize) -> f64 {
        if point.depth == 0 && self.options.bypass_slot0_selector {
            return 0.0;
        }
        let candidate_count = self.lattice.candidate_count;
        let edge = match point.parent_candidate_index {
            None => self.lattice.anchor_edge_scores[candidate_index],
            Some(parent_candidate_index) => {
                let table_start = (point.depth - 1) * candidate_count * candidate_count;
                self.lattice.edge_scores
                    [table_start + parent_candidate_index * candidate_count + candidate_index]
            }
        };
        f64::from(edge)
    }
}

pub(super) fn apply_optional_softcap(score: f64, cap: Option<f64>) -> f64 {
    match cap {
        Some(cap) => cap * (score / cap).tanh(),
        None => score,
    }
}

fn log_softmax_in_place(scores: &mut [f64]) {
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exponential_sum = 0.0;
    for score in scores.iter_mut() {
        *score -= maximum;
        exponential_sum += score.exp();
    }
    let normalizer = exponential_sum.ln();
    for score in scores.iter_mut() {
        *score -= normalizer;
    }
}
