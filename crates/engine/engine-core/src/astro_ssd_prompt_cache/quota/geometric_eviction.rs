//! Doubly-geometric `BoundaryStateSnapshot` thinning with landmark floors for
//! hybrid `astro_ssd_prompt_cache` chains.
//!
//! Deleting an interior boundary snapshot trades SSD space for recomputing
//! only the linear sequence interval between its surviving neighbor snapshots.
//! Thinning is split into two phases:
//! 1. **Redundant boundaries:** single-child interior blocks whose removal keeps
//!    the surviving gap within a doubly-geometric envelope from both root and
//!    tip (`min(MAX_LANDMARK_GAP_BLOCKS, max(MIN_LANDMARK_GAP_BLOCKS, min(i, tip - i)))`),
//!    preserving roots, pinned blocks, leaves, near-tail blocks, fork points
//!    (`children >= 2`), and $O(\log N + N / 16)$ restore landmarks.
//! 2. **Emergency landmarks:** the surviving landmark and fork-point boundaries,
//!    ordered tip-weighted only as a last-resort fallback when all stale
//!    subtrees and redundant boundaries have already been reclaimed.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// Number of complete blocks immediately behind a chain tip whose boundary
/// snapshots remain protected from interior thinning.
pub const NEAR_TAIL_RETAINED_BOUNDARY_BLOCKS: u32 = 2;

/// Minimum allowed neighbor gap (in blocks) before an interior boundary close
/// to the root or tip is treated as a protected landmark.
pub const MIN_LANDMARK_GAP_BLOCKS: u64 = 2;

/// Maximum allowed neighbor gap (in blocks) anywhere along a thinned chain
/// before emergency Tier-6 landmark eviction is required. On 4,096-token blocks
/// this bounds worst-case mid-chain fork recompute to at most 15 blocks while
/// retaining ~15 landmarks (~0.90 GB) on a 475K-token hybrid chain.
pub const MAX_LANDMARK_GAP_BLOCKS: u64 = 16;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundaryThinningNode {
    pub block_hash: [u8; 32],
    pub parent_block_hash: Option<[u8; 32]>,
    pub block_index: u32,
    pub has_sequence_state: bool,
    pub has_boundary_state: bool,
    pub has_boundary_file: bool,
    pub is_pinned: bool,
}

/// Interior boundary thinning order partitioned into safe redundant removals
/// (which preserve the doubly-geometric landmark floor and fork points) and
/// emergency landmark removals.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct InteriorBoundaryThinningPlan {
    pub redundant_node_indices: Vec<usize>,
    pub landmark_node_indices: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BoundaryThinningScore {
    fork_protection_rank: u8,
    neighbor_gap_blocks: u64,
    anchor_distance_blocks: u64,
    block_index: u32,
    block_hash: [u8; 32],
}

impl BoundaryThinningScore {
    fn cmp_eviction_priority(&self, other: &Self) -> Ordering {
        // Non-fork nodes always evict before fork points (`children >= 2`).
        // Compare gap_a / dist_a against gap_b / dist_b in exact integers so
        // thinning order is deterministic without floating-point rounding drift.
        let left_cross =
            u128::from(self.neighbor_gap_blocks) * u128::from(other.anchor_distance_blocks);
        let right_cross =
            u128::from(other.neighbor_gap_blocks) * u128::from(self.anchor_distance_blocks);
        self.fork_protection_rank
            .cmp(&other.fork_protection_rank)
            .then_with(|| left_cross.cmp(&right_cross))
            .then_with(|| self.block_index.cmp(&other.block_index))
            .then_with(|| self.block_hash.cmp(&other.block_hash))
    }
}

/// Returns the combined lowest-eviction-cost-first order across all eligible
/// interior boundaries: redundant boundaries first, emergency landmarks last.
#[must_use]
pub fn plan_interior_boundary_thinning_order(nodes: &[BoundaryThinningNode]) -> Vec<usize> {
    let plan = plan_interior_boundary_thinning(nodes);
    let mut combined =
        Vec::with_capacity(plan.redundant_node_indices.len() + plan.landmark_node_indices.len());
    combined.extend(plan.redundant_node_indices);
    combined.extend(plan.landmark_node_indices);
    combined
}

/// Partitions eligible interior boundary snapshots into `redundant_node_indices`
/// (safe to thin while preserving fork points and the doubly-geometric landmark
/// floor) and `landmark_node_indices` (emergency-only fallback).
#[must_use]
pub fn plan_interior_boundary_thinning(
    nodes: &[BoundaryThinningNode],
) -> InteriorBoundaryThinningPlan {
    if nodes.is_empty() {
        return InteriorBoundaryThinningPlan::default();
    }
    let index_by_hash: HashMap<[u8; 32], usize> = nodes
        .iter()
        .enumerate()
        .map(|(node_index, node)| (node.block_hash, node_index))
        .collect();
    let (parent_indices, children_by_index) = build_topology_adjacency(nodes, &index_by_hash);
    let max_descendant_indices = compute_max_descendant_block_indices(nodes, &children_by_index);
    let mut has_surviving_boundary: Vec<bool> =
        nodes.iter().map(|node| node.has_boundary_file).collect();
    let eligible_indices: Vec<usize> = nodes
        .iter()
        .enumerate()
        .filter_map(|(node_index, node)| {
            let is_eligible = is_eligible_interior_boundary(
                node,
                !children_by_index[node_index].is_empty(),
                max_descendant_indices[node_index],
            );
            is_eligible.then_some(node_index)
        })
        .collect();

    let redundant_node_indices = select_redundant_interior_boundaries(
        &eligible_indices,
        nodes,
        &parent_indices,
        &children_by_index,
        &mut has_surviving_boundary,
        &max_descendant_indices,
    );
    let landmark_node_indices = select_emergency_landmark_boundaries(
        &eligible_indices,
        nodes,
        &parent_indices,
        &children_by_index,
        &mut has_surviving_boundary,
        &max_descendant_indices,
    );
    InteriorBoundaryThinningPlan {
        redundant_node_indices,
        landmark_node_indices,
    }
}

fn select_redundant_interior_boundaries(
    eligible_indices: &[usize],
    nodes: &[BoundaryThinningNode],
    parent_indices: &[Option<usize>],
    children_by_index: &[Vec<usize>],
    has_surviving_boundary: &mut [bool],
    max_descendant_indices: &[u32],
) -> Vec<usize> {
    // Fork points (`children.len() >= 2`) are shared prefix roots and stay
    // protected in the landmark set rather than thinning as redundant.
    let mut remaining_single_child_indices: Vec<usize> = eligible_indices
        .iter()
        .copied()
        .filter(|&node_index| children_by_index[node_index].len() == 1)
        .collect();
    let mut redundant_order = Vec::new();
    while let Some(best_position) = best_redundant_candidate_position(
        &remaining_single_child_indices,
        nodes,
        parent_indices,
        children_by_index,
        has_surviving_boundary,
        max_descendant_indices,
    ) {
        let chosen_node_index = remaining_single_child_indices.swap_remove(best_position);
        has_surviving_boundary[chosen_node_index] = false;
        redundant_order.push(chosen_node_index);
    }
    redundant_order
}

fn best_redundant_candidate_position(
    remaining_indices: &[usize],
    nodes: &[BoundaryThinningNode],
    parent_indices: &[Option<usize>],
    children_by_index: &[Vec<usize>],
    has_surviving_boundary: &[bool],
    max_descendant_indices: &[u32],
) -> Option<usize> {
    let mut best_choice: Option<(usize, BoundaryThinningScore)> = None;
    for (candidate_position, &candidate_index) in remaining_indices.iter().enumerate() {
        let candidate_score = score_interior_boundary(
            candidate_index,
            nodes,
            parent_indices,
            children_by_index,
            has_surviving_boundary,
            max_descendant_indices,
            true,
        );
        let max_allowed_gap = allowed_landmark_gap_blocks(
            nodes[candidate_index].block_index,
            max_descendant_indices[candidate_index],
        );
        if candidate_score.neighbor_gap_blocks > max_allowed_gap {
            continue;
        }
        let is_better = best_choice.is_none_or(|(_, best_score)| {
            candidate_score.cmp_eviction_priority(&best_score) == Ordering::Less
        });
        if is_better {
            best_choice = Some((candidate_position, candidate_score));
        }
    }
    best_choice.map(|(position, _)| position)
}

fn select_emergency_landmark_boundaries(
    eligible_indices: &[usize],
    nodes: &[BoundaryThinningNode],
    parent_indices: &[Option<usize>],
    children_by_index: &[Vec<usize>],
    has_surviving_boundary: &mut [bool],
    max_descendant_indices: &[u32],
) -> Vec<usize> {
    let mut remaining_landmarks: Vec<usize> = eligible_indices
        .iter()
        .copied()
        .filter(|&node_index| has_surviving_boundary[node_index])
        .collect();
    let mut landmark_order = Vec::with_capacity(remaining_landmarks.len());
    while !remaining_landmarks.is_empty() {
        let mut best_position = 0_usize;
        let mut best_score = score_interior_boundary(
            remaining_landmarks[0],
            nodes,
            parent_indices,
            children_by_index,
            has_surviving_boundary,
            max_descendant_indices,
            false,
        );
        for (candidate_position, &candidate_index) in remaining_landmarks.iter().enumerate().skip(1)
        {
            let candidate_score = score_interior_boundary(
                candidate_index,
                nodes,
                parent_indices,
                children_by_index,
                has_surviving_boundary,
                max_descendant_indices,
                false,
            );
            if candidate_score.cmp_eviction_priority(&best_score) == Ordering::Less {
                best_position = candidate_position;
                best_score = candidate_score;
            }
        }
        let chosen_node_index = remaining_landmarks.swap_remove(best_position);
        has_surviving_boundary[chosen_node_index] = false;
        landmark_order.push(chosen_node_index);
    }
    landmark_order
}

/// Doubly-geometric gap cap: stays dense near both the root (where client
/// tool-output pruning mutates early history) and the tip (where recent turns
/// branch), widening smoothly up to `MAX_LANDMARK_GAP_BLOCKS` in the interior.
fn allowed_landmark_gap_blocks(block_index: u32, max_descendant_block_index: u32) -> u64 {
    let distance_from_root = u64::from(block_index);
    let distance_from_tip = u64::from(max_descendant_block_index.saturating_sub(block_index));
    let edge_distance = distance_from_root.min(distance_from_tip);
    edge_distance.clamp(MIN_LANDMARK_GAP_BLOCKS, MAX_LANDMARK_GAP_BLOCKS)
}

fn is_eligible_interior_boundary(
    node: &BoundaryThinningNode,
    has_children: bool,
    max_descendant_block_index: u32,
) -> bool {
    node.has_sequence_state
        && node.has_boundary_state
        && node.has_boundary_file
        && node.block_index > 0
        && !node.is_pinned
        && has_children
        && max_descendant_block_index.saturating_sub(node.block_index)
            > NEAR_TAIL_RETAINED_BOUNDARY_BLOCKS
}

fn build_topology_adjacency(
    nodes: &[BoundaryThinningNode],
    index_by_hash: &HashMap<[u8; 32], usize>,
) -> (Vec<Option<usize>>, Vec<Vec<usize>>) {
    let mut parent_indices = vec![None; nodes.len()];
    let mut children_by_index = vec![Vec::new(); nodes.len()];
    for (node_index, node) in nodes.iter().enumerate() {
        let Some(parent_hash) = node.parent_block_hash else {
            continue;
        };
        let Some(&parent_index) = index_by_hash.get(&parent_hash) else {
            continue;
        };
        if parent_index == node_index {
            continue;
        }
        parent_indices[node_index] = Some(parent_index);
        children_by_index[parent_index].push(node_index);
    }
    (parent_indices, children_by_index)
}

fn compute_max_descendant_block_indices(
    nodes: &[BoundaryThinningNode],
    children_by_index: &[Vec<usize>],
) -> Vec<u32> {
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|&left_index, &right_index| {
        nodes[right_index]
            .block_index
            .cmp(&nodes[left_index].block_index)
    });
    let mut max_descendant_indices: Vec<u32> = nodes.iter().map(|node| node.block_index).collect();
    for node_index in order {
        let mut furthest_index = nodes[node_index].block_index;
        for &child_index in &children_by_index[node_index] {
            furthest_index = furthest_index.max(max_descendant_indices[child_index]);
        }
        max_descendant_indices[node_index] = furthest_index;
    }
    max_descendant_indices
}

fn score_interior_boundary(
    node_index: usize,
    nodes: &[BoundaryThinningNode],
    parent_indices: &[Option<usize>],
    children_by_index: &[Vec<usize>],
    has_surviving_boundary: &[bool],
    max_descendant_indices: &[u32],
    use_two_sided_anchor_distance: bool,
) -> BoundaryThinningScore {
    let previous_boundary_index =
        nearest_ancestor_boundary_index(node_index, nodes, parent_indices, has_surviving_boundary);
    let next_boundary_index = nearest_descendant_boundary_index(
        node_index,
        nodes,
        children_by_index,
        has_surviving_boundary,
        max_descendant_indices[node_index],
    );
    let node = &nodes[node_index];
    let distance_from_tip = u64::from(
        max_descendant_indices[node_index]
            .saturating_sub(node.block_index)
            .max(1),
    );
    let anchor_distance_blocks = if use_two_sided_anchor_distance {
        distance_from_tip.min(u64::from(node.block_index).max(1))
    } else {
        distance_from_tip
    };
    BoundaryThinningScore {
        fork_protection_rank: u8::from(children_by_index[node_index].len() >= 2),
        neighbor_gap_blocks: u64::from(next_boundary_index.saturating_sub(previous_boundary_index)),
        anchor_distance_blocks,
        block_index: node.block_index,
        block_hash: node.block_hash,
    }
}

fn nearest_ancestor_boundary_index(
    node_index: usize,
    nodes: &[BoundaryThinningNode],
    parent_indices: &[Option<usize>],
    has_surviving_boundary: &[bool],
) -> u32 {
    let mut visited_indices = HashSet::new();
    let mut next_parent = parent_indices[node_index];
    while let Some(ancestor_index) = next_parent {
        if !visited_indices.insert(ancestor_index) {
            break;
        }
        if has_surviving_boundary[ancestor_index] {
            return nodes[ancestor_index].block_index;
        }
        next_parent = parent_indices[ancestor_index];
    }
    0
}

fn nearest_descendant_boundary_index(
    node_index: usize,
    nodes: &[BoundaryThinningNode],
    children_by_index: &[Vec<usize>],
    has_surviving_boundary: &[bool],
    fallback_tip_index: u32,
) -> u32 {
    let mut pending_indices = children_by_index[node_index].clone();
    let mut visited_indices = HashSet::new();
    let mut furthest_first_boundary: Option<u32> = None;
    while let Some(descendant_index) = pending_indices.pop() {
        if !visited_indices.insert(descendant_index) {
            continue;
        }
        if has_surviving_boundary[descendant_index] {
            let descendant_block_index = nodes[descendant_index].block_index;
            furthest_first_boundary = Some(
                furthest_first_boundary.map_or(descendant_block_index, |current| {
                    current.max(descendant_block_index)
                }),
            );
            continue;
        }
        pending_indices.extend(children_by_index[descendant_index].iter().copied());
    }
    furthest_first_boundary.unwrap_or(fallback_tip_index)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        BoundaryThinningNode, MAX_LANDMARK_GAP_BLOCKS, plan_interior_boundary_thinning,
        plan_interior_boundary_thinning_order,
    };

    fn synthetic_chain(block_count: u32) -> Vec<BoundaryThinningNode> {
        let mut nodes = Vec::with_capacity(block_count as usize + 1);
        let mut previous_hash: Option<[u8; 32]> = None;
        for block_index in 0..=block_count {
            let mut block_hash = [0_u8; 32];
            block_hash[..4].copy_from_slice(&block_index.to_be_bytes());
            nodes.push(BoundaryThinningNode {
                block_hash,
                parent_block_hash: previous_hash,
                block_index,
                has_sequence_state: true,
                has_boundary_state: true,
                has_boundary_file: true,
                is_pinned: false,
            });
            previous_hash = Some(block_hash);
        }
        nodes
    }

    #[test]
    fn should_converge_to_geometric_power_of_two_boundary_spacing_on_32_block_chain() {
        let nodes = synthetic_chain(32);
        let thinning_order = plan_interior_boundary_thinning_order(&nodes);
        // Protect root (0), tip (32), and near-tail (30, 31): 29 eligible blocks.
        assert_eq!(thinning_order.len(), 29);

        // Keep the last 3 eligible blocks (plus the 4 protected ones = 7 total).
        let mut surviving_indices: BTreeSet<u32> = (0..=32).collect();
        for &evicted_node_index in &thinning_order[..thinning_order.len() - 3] {
            surviving_indices.remove(&nodes[evicted_node_index].block_index);
        }
        assert!(surviving_indices.contains(&0));
        assert!(surviving_indices.contains(&30));
        assert!(surviving_indices.contains(&31));
        assert!(surviving_indices.contains(&32));
        // Near-tail stays dense while early history thins aggressively.
        let early_count = surviving_indices
            .iter()
            .filter(|&&index| (1..=15).contains(&index))
            .count();
        let late_count = surviving_indices
            .iter()
            .filter(|&&index| (24..=32).contains(&index))
            .count();
        assert!(
            early_count <= 1 && late_count >= 4,
            "surviving indices should be geometrically spaced: {surviving_indices:?}"
        );
    }

    #[test]
    fn should_protect_root_pinned_leaves_and_near_tail_from_thinning() {
        let mut nodes = synthetic_chain(10);
        nodes[4].is_pinned = true;

        let thinning_order = plan_interior_boundary_thinning_order(&nodes);
        let evicted_block_indices: BTreeSet<u32> = thinning_order
            .into_iter()
            .map(|node_index| nodes[node_index].block_index)
            .collect();

        assert!(!evicted_block_indices.contains(&0));
        assert!(!evicted_block_indices.contains(&4));
        assert!(!evicted_block_indices.contains(&8));
        assert!(!evicted_block_indices.contains(&9));
        assert!(!evicted_block_indices.contains(&10));
        assert_eq!(evicted_block_indices, BTreeSet::from([1, 2, 3, 5, 6, 7]));
    }

    #[test]
    fn should_preserve_doubly_geometric_landmark_floor_and_fork_points_during_redundant_thinning() {
        // Negative/empty boundary: empty or short chains produce no redundant or landmark cuts.
        assert!(
            plan_interior_boundary_thinning(&[])
                .redundant_node_indices
                .is_empty()
        );
        let short_plan = plan_interior_boundary_thinning(&synthetic_chain(3));
        assert!(short_plan.redundant_node_indices.is_empty());
        assert!(short_plan.landmark_node_indices.is_empty());

        // 116-block chain (475K-token scale) with a shared fork at block 21.
        let mut nodes = synthetic_chain(115);
        let mut fork_child_hash = [0xEE_u8; 32];
        fork_child_hash[..4].copy_from_slice(&22_u32.to_be_bytes());
        nodes.push(BoundaryThinningNode {
            block_hash: fork_child_hash,
            parent_block_hash: Some(nodes[21].block_hash),
            block_index: 22,
            has_sequence_state: true,
            has_boundary_state: true,
            has_boundary_file: true,
            is_pinned: false,
        });

        let plan = plan_interior_boundary_thinning(&nodes);
        let redundant_indices: BTreeSet<u32> = plan
            .redundant_node_indices
            .iter()
            .map(|&idx| nodes[idx].block_index)
            .collect();
        let landmark_indices: BTreeSet<u32> = plan
            .landmark_node_indices
            .iter()
            .map(|&idx| nodes[idx].block_index)
            .collect();

        // Fork point at block 21 must never be thinned as redundant.
        assert!(!redundant_indices.contains(&21));
        assert!(landmark_indices.contains(&21));

        // Surviving checkpoints along the main 0..=115 chain after redundant thinning
        // must keep every gap <= MAX_LANDMARK_GAP_BLOCKS and cover early history.
        let surviving: Vec<u32> = (0..=115)
            .filter(|block_index| !redundant_indices.contains(block_index))
            .collect();
        assert!(
            surviving.len() <= 20 && surviving.len() >= 10,
            "expected compact landmark skeleton, got {surviving:?}"
        );
        for pair in surviving.windows(2) {
            assert!(
                u64::from(pair[1] - pair[0]) <= MAX_LANDMARK_GAP_BLOCKS,
                "landmark gap {} -> {} exceeded cap: {surviving:?}",
                pair[0],
                pair[1]
            );
        }
        // Early fork recovery (e.g. tool prune at block 9 or 21) never collapses to block 0.
        assert!(surviving.iter().any(|&idx| (1..=9).contains(&idx)));
    }
}
