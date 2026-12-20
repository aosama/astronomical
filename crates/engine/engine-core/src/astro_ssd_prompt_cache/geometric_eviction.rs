//! Geometric `BoundaryStateSnapshot` thinning for hybrid `astro_ssd_prompt_cache` chains.
//!
//! Deleting an interior boundary snapshot trades SSD space for recomputing
//! only the linear sequence interval between its surviving neighbor snapshots.
//! Ordering interior snapshots by
//! `eviction_cost(i) = (T(i_next) - T(i_prev)) / max(1, T_tip - T(i))`
//! with neighbor gaps updated after each selection converges smoothly to
//! power-of-two spacing behind the chain tip while protecting roots, pinned
//! blocks, leaves, and the near-tail window.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

/// Number of complete blocks immediately behind a chain tip whose boundary
/// snapshots remain protected from Tier 2 interior thinning.
pub const NEAR_TAIL_RETAINED_BOUNDARY_BLOCKS: u32 = 2;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BoundaryThinningScore {
    neighbor_gap_blocks: u64,
    distance_from_tip_blocks: u64,
    block_index: u32,
    block_hash: [u8; 32],
}

impl BoundaryThinningScore {
    fn cmp_eviction_priority(&self, other: &Self) -> Ordering {
        // Compare gap_a / dist_a against gap_b / dist_b in exact integers so
        // thinning order is deterministic without floating-point rounding drift.
        let left_cross =
            u128::from(self.neighbor_gap_blocks) * u128::from(other.distance_from_tip_blocks);
        let right_cross =
            u128::from(other.neighbor_gap_blocks) * u128::from(self.distance_from_tip_blocks);
        left_cross
            .cmp(&right_cross)
            .then_with(|| self.block_index.cmp(&other.block_index))
            .then_with(|| self.block_hash.cmp(&other.block_hash))
    }
}

/// Returns indices into `nodes` identifying interior boundary snapshots in
/// lowest-eviction-cost-first order.
#[must_use]
pub fn plan_interior_boundary_thinning_order(nodes: &[BoundaryThinningNode]) -> Vec<usize> {
    if nodes.is_empty() {
        return Vec::new();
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
    let mut eligible_indices: Vec<usize> = nodes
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

    let mut thinning_order = Vec::with_capacity(eligible_indices.len());
    while !eligible_indices.is_empty() {
        let mut best_position = 0_usize;
        let mut best_score = score_interior_boundary(
            eligible_indices[0],
            nodes,
            &parent_indices,
            &children_by_index,
            &has_surviving_boundary,
            &max_descendant_indices,
        );
        for (candidate_position, &candidate_index) in eligible_indices.iter().enumerate().skip(1) {
            let candidate_score = score_interior_boundary(
                candidate_index,
                nodes,
                &parent_indices,
                &children_by_index,
                &has_surviving_boundary,
                &max_descendant_indices,
            );
            if candidate_score.cmp_eviction_priority(&best_score) == Ordering::Less {
                best_position = candidate_position;
                best_score = candidate_score;
            }
        }
        let chosen_node_index = eligible_indices.swap_remove(best_position);
        has_surviving_boundary[chosen_node_index] = false;
        thinning_order.push(chosen_node_index);
    }
    thinning_order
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
    BoundaryThinningScore {
        neighbor_gap_blocks: u64::from(next_boundary_index.saturating_sub(previous_boundary_index)),
        distance_from_tip_blocks: u64::from(
            max_descendant_indices[node_index]
                .saturating_sub(node.block_index)
                .max(1),
        ),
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

    use super::{BoundaryThinningNode, plan_interior_boundary_thinning_order};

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
}
