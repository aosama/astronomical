//! The quota arithmetic and eviction decisions, over hand-built scan
//! candidates and no disk store.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use super::{CommitQuotaDemand, GlobalQuotaTotals, eviction_candidate_was_already_removed};
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_global_quota_candidate::{
    GlobalAstroSsdPromptCacheBlockSubtree, GlobalAstroSsdPromptCacheEvictionCandidate,
    GlobalAstroSsdPromptCacheEvictionTier, GlobalAstroSsdPromptCacheFile,
    GlobalAstroSsdPromptCacheStaleDirectory, GlobalAstroSsdPromptCacheStandaloneFileClassification,
};

const ROOT_DIRECTORY: &str = "/astro_ssd_prompt_cache_root";

fn committed_block_subtree(
    root_block_directory: &str,
    file_size_bytes: u64,
) -> GlobalAstroSsdPromptCacheEvictionCandidate {
    GlobalAstroSsdPromptCacheEvictionCandidate::BlockSubtree(
        GlobalAstroSsdPromptCacheBlockSubtree {
            root_block_directory_path: PathBuf::from(root_block_directory),
            root_block_index: 0,
            file_size_bytes,
            modified_at: SystemTime::UNIX_EPOCH,
            tier: GlobalAstroSsdPromptCacheEvictionTier::Tier3UnsharedBlockSubtree,
            tier_sub_rank: 0,
            block_directory_paths: vec![PathBuf::from(root_block_directory)],
            tracked_file_paths: Vec::new(),
        },
    )
}

fn visual_embedding_file(file_size_bytes: u64) -> GlobalAstroSsdPromptCacheEvictionCandidate {
    GlobalAstroSsdPromptCacheEvictionCandidate::StandaloneFile(GlobalAstroSsdPromptCacheFile {
        file_path: PathBuf::from("/visual_embeddings/image.safetensors"),
        file_size_bytes,
        modified_at: SystemTime::UNIX_EPOCH,
        is_visual_embedding: true,
        cleanup_classification:
            GlobalAstroSsdPromptCacheStandaloneFileClassification::CommittedArtifact,
    })
}

fn stale_staging_directory() -> GlobalAstroSsdPromptCacheEvictionCandidate {
    GlobalAstroSsdPromptCacheEvictionCandidate::StaleDirectory(
        GlobalAstroSsdPromptCacheStaleDirectory {
            directory_path: PathBuf::from("/blocks/abc.staging-1-2"),
            file_size_bytes: 10,
            modified_at: SystemTime::UNIX_EPOCH,
            tracked_file_paths: Vec::new(),
        },
    )
}

fn demand<'demand>(
    additional_committed_size_bytes: u64,
    post_commit_reclaimable_size_bytes: u64,
    protected_block_directory_paths: &'demand [PathBuf],
) -> CommitQuotaDemand<'demand> {
    CommitQuotaDemand {
        additional_committed_size_bytes,
        post_commit_reclaimable_size_bytes,
        protected_block_directory_paths,
        maximum_size_bytes: 1_000,
        global_astro_ssd_prompt_cache_root_directory: Path::new(ROOT_DIRECTORY),
    }
}

#[test]
fn should_update_quota_totals_and_project_post_commit_size_with_saturation_and_overflow() {
    let mut totals = GlobalQuotaTotals {
        total_size_bytes: 1_000,
        visual_embedding_total_size_bytes: 300,
    };
    totals.subtract_candidate(&visual_embedding_file(100));
    assert_eq!(totals.total_size_bytes, 900);
    assert_eq!(totals.visual_embedding_total_size_bytes, 200);

    totals.subtract_candidate(&committed_block_subtree("/blocks/a", 250));
    assert_eq!(totals.total_size_bytes, 650);
    assert_eq!(totals.visual_embedding_total_size_bytes, 200);

    totals.subtract_candidate(&visual_embedding_file(1_000));
    assert_eq!(totals.total_size_bytes, 0);
    assert_eq!(totals.visual_embedding_total_size_bytes, 0);

    assert_eq!(
        demand(50, 30, &[]).committed_size_after(100).expect("sum"),
        120
    );
    assert_eq!(
        demand(10, 500, &[])
            .committed_size_after(100)
            .expect("saturating subtraction"),
        0
    );
    assert!(matches!(
        demand(1, 0, &[]).committed_size_after(u64::MAX),
        Err(AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheSizeOverflow {
            global_astro_ssd_prompt_cache_root_directory,
        }) if global_astro_ssd_prompt_cache_root_directory == Path::new(ROOT_DIRECTORY)
    ));
}

fn interior_boundary_candidate(
    block_directory: &str,
) -> GlobalAstroSsdPromptCacheEvictionCandidate {
    GlobalAstroSsdPromptCacheEvictionCandidate::InteriorBoundaryFile(
        crate::astro_ssd_prompt_cache::disk_store_global_quota_candidate::GlobalAstroSsdPromptCacheBoundaryFile {
            boundary_file_path: PathBuf::from(format!("{block_directory}/boundary.safetensors")),
            block_directory_path: PathBuf::from(block_directory),
            file_size_bytes: 64,
            modified_at: SystemTime::UNIX_EPOCH,
            eviction_order_rank: 0,
            is_in_protected_ancestry: false,
            is_landmark: true,
        },
    )
}

#[test]
fn should_decide_eviction_candidates_across_removed_ancestors_protected_chains_and_ceilings() {
    let overlapping_subtree = GlobalAstroSsdPromptCacheEvictionCandidate::BlockSubtree(
        GlobalAstroSsdPromptCacheBlockSubtree {
            root_block_directory_path: PathBuf::from("/blocks/root"),
            root_block_index: 0,
            file_size_bytes: 10,
            modified_at: SystemTime::UNIX_EPOCH,
            tier: GlobalAstroSsdPromptCacheEvictionTier::Tier3UnsharedBlockSubtree,
            tier_sub_rank: 0,
            block_directory_paths: vec![
                PathBuf::from("/blocks/root"),
                PathBuf::from("/blocks/child"),
            ],
            tracked_file_paths: Vec::new(),
        },
    );
    // Removing a child (e.g. a Tier-1 partial-tail leaf) must NOT mark its
    // surviving parent subtree as already removed; only removing the subtree's
    // root marks the subtree already removed.
    assert!(!eviction_candidate_was_already_removed(
        &overlapping_subtree,
        &HashSet::from([PathBuf::from("/blocks/child")]),
    ));
    assert!(eviction_candidate_was_already_removed(
        &overlapping_subtree,
        &HashSet::from([PathBuf::from("/blocks/root")]),
    ));
    assert!(!eviction_candidate_was_already_removed(
        &overlapping_subtree,
        &HashSet::new(),
    ));
    let evicted_parent_boundary = interior_boundary_candidate("/blocks/dead");
    assert!(eviction_candidate_was_already_removed(
        &evicted_parent_boundary,
        &HashSet::from([PathBuf::from("/blocks/dead")]),
    ));
    assert!(!eviction_candidate_was_already_removed(
        &evicted_parent_boundary,
        &HashSet::from([PathBuf::from("/blocks/other")]),
    ));

    let candidate_a = committed_block_subtree("/blocks/a", 10);
    assert!(
        demand(0, 0, &[])
            .keeps_eviction_candidate(
                &candidate_a,
                &HashSet::from([PathBuf::from("/blocks/a")]),
                5_000,
            )
            .expect("already-removed path is skipped")
    );
    assert!(
        !demand(0, 0, &[])
            .keeps_eviction_candidate(&stale_staging_directory(), &HashSet::new(), 10)
            .expect("stale staging directory is always removed")
    );

    let protected_paths = [PathBuf::from("/blocks/a")];
    assert!(
        demand(0, 0, &protected_paths)
            .keeps_eviction_candidate(&candidate_a, &HashSet::new(), 5_000)
            .expect("protected chain is kept over ceiling")
    );
    assert!(
        demand(0, 0, &[])
            .keeps_eviction_candidate(&candidate_a, &HashSet::new(), 1_000)
            .expect("projection at ceiling is kept")
    );
    assert!(
        !demand(0, 0, &[])
            .keeps_eviction_candidate(&candidate_a, &HashSet::new(), 1_001)
            .expect("projection over ceiling is evicted")
    );
    assert!(matches!(
        demand(1, 0, &[]).keeps_eviction_candidate(&candidate_a, &HashSet::new(), u64::MAX),
        Err(AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheSizeOverflow { .. })
    ));
}

#[test]
fn should_verify_final_quota_satisfaction_at_ceiling_with_reclaimable_bytes_and_refuse_excess() {
    assert!(demand(100, 0, &[]).ensure_satisfied_at(900).is_ok());
    assert!(demand(300, 250, &[]).ensure_satisfied_at(950).is_ok());
    assert!(matches!(
        demand(100, 0, &[]).ensure_satisfied_at(901),
        Err(
            AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheQuotaNotSatisfied {
                maximum_size_bytes: 1_000,
                remaining_size_bytes: 1_001,
            }
        )
    ));
}
