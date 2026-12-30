//! Block-ancestry and interior-boundary eviction-candidate construction for
//! global `astro_ssd_prompt_cache` quota scanning.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_global_quota_candidate::{
    GlobalAstroSsdPromptCacheBlockSubtree, GlobalAstroSsdPromptCacheBoundaryFile,
    GlobalAstroSsdPromptCacheEvictionCandidate, GlobalAstroSsdPromptCacheEvictionTier,
};
use crate::astro_ssd_prompt_cache::disk_store_global_quota_scan::{
    BlockDirectoryMap, ChildrenByParentMap, GlobalAstroSsdPromptCacheBlockDirectory,
    GlobalAstroSsdPromptCacheBlockIdentity, parent_identity_of,
};
use crate::astro_ssd_prompt_cache::geometric_eviction::{
    BoundaryThinningNode, plan_interior_boundary_thinning,
};

pub(in crate::astro_ssd_prompt_cache) fn build_interior_boundary_candidates(
    block_directory_by_identity: &BlockDirectoryMap,
    protected_block_directory_paths: &[PathBuf],
) -> Vec<GlobalAstroSsdPromptCacheEvictionCandidate> {
    let mut namespaces: HashMap<(PathBuf, String), Vec<&GlobalAstroSsdPromptCacheBlockDirectory>> =
        HashMap::new();
    for block_directory in block_directory_by_identity.values() {
        namespaces
            .entry((
                block_directory.identity.blocks_directory_path.clone(),
                block_directory
                    .identity
                    .storage_contract_fingerprint
                    .clone(),
            ))
            .or_default()
            .push(block_directory);
    }
    let mut candidates = Vec::new();
    for namespace_blocks in namespaces.into_values() {
        let nodes: Vec<BoundaryThinningNode> = namespace_blocks
            .iter()
            .map(|block_directory| BoundaryThinningNode {
                block_hash: block_directory.identity.block_hash,
                parent_block_hash: block_directory.topology.parent_block_hash,
                block_index: block_directory.topology.block_index,
                has_sequence_state: block_directory.topology.has_sequence_state,
                has_boundary_state: block_directory.topology.has_boundary_state,
                has_boundary_file: block_directory.boundary_file_path.is_some(),
                is_pinned: block_directory.topology.is_pinned,
            })
            .collect();
        let thinning_plan = plan_interior_boundary_thinning(&nodes);
        append_interior_boundary_candidates(
            &namespace_blocks,
            &thinning_plan.redundant_node_indices,
            false,
            protected_block_directory_paths,
            &mut candidates,
        );
        append_interior_boundary_candidates(
            &namespace_blocks,
            &thinning_plan.landmark_node_indices,
            true,
            protected_block_directory_paths,
            &mut candidates,
        );
    }
    candidates
}

fn append_interior_boundary_candidates(
    namespace_blocks: &[&GlobalAstroSsdPromptCacheBlockDirectory],
    ordered_node_indices: &[usize],
    is_landmark: bool,
    protected_block_directory_paths: &[PathBuf],
    candidates: &mut Vec<GlobalAstroSsdPromptCacheEvictionCandidate>,
) {
    for (eviction_order_rank, &node_index) in ordered_node_indices.iter().enumerate() {
        let block_directory = namespace_blocks[node_index];
        let Some(boundary_file_path) = block_directory.boundary_file_path.clone() else {
            continue;
        };
        let is_in_protected_ancestry =
            protected_block_directory_paths.contains(&block_directory.block_directory_path);
        candidates.push(
            GlobalAstroSsdPromptCacheEvictionCandidate::InteriorBoundaryFile(
                GlobalAstroSsdPromptCacheBoundaryFile {
                    boundary_file_path,
                    block_directory_path: block_directory.block_directory_path.clone(),
                    file_size_bytes: block_directory.boundary_file_size_bytes,
                    modified_at: block_directory.modified_at,
                    eviction_order_rank,
                    is_in_protected_ancestry,
                    is_landmark,
                },
            ),
        );
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct PartialTailLineageKey {
    blocks_directory_path: PathBuf,
    storage_contract_fingerprint: String,
    parent_block_hash: Option<[u8; 32]>,
    block_index: u32,
    lineage_anchor_digest: [u8; 16],
}

pub(in crate::astro_ssd_prompt_cache) fn collect_primary_unpinned_partial_tail_identities(
    block_directory_by_identity: &BlockDirectoryMap,
    children_by_parent_identity: &ChildrenByParentMap,
) -> HashSet<GlobalAstroSsdPromptCacheBlockIdentity> {
    let mut tails_by_lineage: HashMap<
        PartialTailLineageKey,
        Vec<&GlobalAstroSsdPromptCacheBlockDirectory>,
    > = HashMap::new();
    for (block_identity, block_directory) in block_directory_by_identity {
        let is_unpinned_leaf_tail = block_directory.topology.is_partial_tail
            && !block_directory.topology.is_pinned
            && children_by_parent_identity
                .get(block_identity)
                .is_none_or(Vec::is_empty);
        if !is_unpinned_leaf_tail {
            continue;
        }
        let Some(lineage_anchor_digest) = block_directory.topology.lineage_anchor_digest else {
            continue;
        };
        tails_by_lineage
            .entry(PartialTailLineageKey {
                blocks_directory_path: block_directory.identity.blocks_directory_path.clone(),
                storage_contract_fingerprint: block_directory
                    .identity
                    .storage_contract_fingerprint
                    .clone(),
                parent_block_hash: block_directory.topology.parent_block_hash,
                block_index: block_directory.topology.block_index,
                lineage_anchor_digest,
            })
            .or_default()
            .push(block_directory);
    }
    let mut primary_tails = HashSet::new();
    for mut lineage_tails in tails_by_lineage.into_values() {
        lineage_tails.sort_by(|left_tail, right_tail| {
            right_tail
                .topology
                .token_count
                .cmp(&left_tail.topology.token_count)
                .then_with(|| {
                    left_tail
                        .identity
                        .block_hash
                        .cmp(&right_tail.identity.block_hash)
                })
        });
        if let Some(primary_tail) = lineage_tails.first() {
            primary_tails.insert(primary_tail.identity.clone());
        }
    }
    primary_tails
}

pub(in crate::astro_ssd_prompt_cache) fn would_strand_single_child_boundaryless_parent(
    block_identity: &GlobalAstroSsdPromptCacheBlockIdentity,
    block_directory: &GlobalAstroSsdPromptCacheBlockDirectory,
    block_directory_by_identity: &BlockDirectoryMap,
    children_by_parent_identity: &ChildrenByParentMap,
) -> bool {
    let Some(parent_block_hash) = block_directory.topology.parent_block_hash else {
        return false;
    };
    let parent_identity = parent_identity_of(block_directory, parent_block_hash);
    let Some(parent_directory) = block_directory_by_identity.get(&parent_identity) else {
        return false;
    };
    let parent_lacks_boundary = parent_directory.topology.has_sequence_state
        && parent_directory.topology.has_boundary_state
        && parent_directory.boundary_file_path.is_none();
    let parent_has_only_this_child = children_by_parent_identity
        .get(&parent_identity)
        .is_some_and(|children| children.len() == 1 && children[0] == *block_identity);
    parent_lacks_boundary && parent_has_only_this_child
}

pub(in crate::astro_ssd_prompt_cache) fn build_single_block_subtree_candidate(
    block_identity: &GlobalAstroSsdPromptCacheBlockIdentity,
    root_block_directory: &GlobalAstroSsdPromptCacheBlockDirectory,
    block_directory_by_identity: &BlockDirectoryMap,
    children_by_parent_identity: &ChildrenByParentMap,
    primary_partial_tail_identities: &HashSet<GlobalAstroSsdPromptCacheBlockIdentity>,
) -> Result<GlobalAstroSsdPromptCacheBlockSubtree, AstroSsdPromptCacheDiskStoreError> {
    let mut subtree_block_identities = Vec::new();
    collect_subtree_block_identities(
        block_identity,
        children_by_parent_identity,
        &mut subtree_block_identities,
    );
    let mut subtree_file_size_bytes = 0_u64;
    let mut subtree_max_modified_at = root_block_directory.modified_at;
    let mut subtree_block_directory_paths = Vec::new();
    let mut subtree_tracked_file_paths = Vec::new();
    let mut has_shared_or_pinned_member = false;
    for subtree_block_identity in &subtree_block_identities {
        let Some(subtree_block_directory) = block_directory_by_identity.get(subtree_block_identity)
        else {
            continue;
        };
        if subtree_block_directory.modified_at > subtree_max_modified_at {
            subtree_max_modified_at = subtree_block_directory.modified_at;
        }
        if subtree_block_directory.topology.is_pinned
            || children_by_parent_identity
                .get(subtree_block_identity)
                .is_some_and(|children| children.len() >= 2)
        {
            has_shared_or_pinned_member = true;
        }
        subtree_file_size_bytes = subtree_file_size_bytes
            .checked_add(subtree_block_directory.file_size_bytes)
            .ok_or_else(|| {
                AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheSizeOverflow {
                    global_astro_ssd_prompt_cache_root_directory: subtree_block_directory
                        .identity
                        .blocks_directory_path
                        .clone(),
                }
            })?;
        subtree_block_directory_paths.push(subtree_block_directory.block_directory_path.clone());
        subtree_tracked_file_paths.extend(subtree_block_directory.tracked_file_paths.clone());
    }
    let is_unpinned_leaf_tail = subtree_block_identities.len() == 1
        && root_block_directory.topology.is_partial_tail
        && !root_block_directory.topology.is_pinned;
    let (tier, tier_sub_rank) = if is_unpinned_leaf_tail {
        let sub_rank = u8::from(primary_partial_tail_identities.contains(block_identity));
        (
            GlobalAstroSsdPromptCacheEvictionTier::Tier1UnpinnedPartialTailLeaf,
            sub_rank,
        )
    } else if has_shared_or_pinned_member {
        (
            GlobalAstroSsdPromptCacheEvictionTier::Tier4SharedOrPinnedBlockSubtree,
            0,
        )
    } else {
        (
            GlobalAstroSsdPromptCacheEvictionTier::Tier3UnsharedBlockSubtree,
            0,
        )
    };
    Ok(GlobalAstroSsdPromptCacheBlockSubtree {
        root_block_directory_path: root_block_directory.block_directory_path.clone(),
        root_block_index: root_block_directory.topology.block_index,
        file_size_bytes: subtree_file_size_bytes,
        modified_at: subtree_max_modified_at,
        tier,
        tier_sub_rank,
        block_directory_paths: subtree_block_directory_paths,
        tracked_file_paths: subtree_tracked_file_paths,
    })
}

fn collect_subtree_block_identities(
    root_block_identity: &GlobalAstroSsdPromptCacheBlockIdentity,
    children_by_parent_identity: &ChildrenByParentMap,
    subtree_block_identities: &mut Vec<GlobalAstroSsdPromptCacheBlockIdentity>,
) {
    // Use an explicit stack and visited set. Corrupt manifests can form cycles,
    // and quota recovery must terminate rather than recurse forever or overflow.
    let mut pending_block_identities = vec![root_block_identity.clone()];
    let mut visited_block_identities = HashSet::new();
    while let Some(block_identity) = pending_block_identities.pop() {
        if !visited_block_identities.insert(block_identity.clone()) {
            continue;
        }
        subtree_block_identities.push(block_identity.clone());
        if let Some(child_block_identities) = children_by_parent_identity.get(&block_identity) {
            pending_block_identities.extend(child_block_identities.iter().cloned());
        }
    }
}
