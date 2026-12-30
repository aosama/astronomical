//! Recursive global astro SSD prompt cache quota discovery.
//!
//! This module has no deletion authority. It takes one filesystem snapshot,
//! counts every owned byte, reconstructs committed block ancestry, and returns
//! deterministic eviction units. Keeping discovery separate from deletion
//! avoids rescanning and resorting the whole astro SSD prompt cache after every removed block.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use crate::astro_ssd_prompt_cache::block_manifest::{
    AstroSsdPromptCacheBlockManifest, BLOCK_MANIFEST_FILE_NAME, BOUNDARY_STATE_FILE_NAME,
};
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file;
use crate::astro_ssd_prompt_cache::disk_store_global_quota_candidate::{
    GlobalAstroSsdPromptCacheEvictionCandidate, GlobalAstroSsdPromptCacheFile,
    GlobalAstroSsdPromptCacheStaleDirectory, GlobalAstroSsdPromptCacheStandaloneFileClassification,
};
use crate::astro_ssd_prompt_cache::disk_store_global_quota_topology::{
    build_interior_boundary_candidates, build_single_block_subtree_candidate,
    collect_primary_unpinned_partial_tail_identities,
    would_strand_single_child_boundaryless_parent,
};

pub(in crate::astro_ssd_prompt_cache) struct GlobalAstroSsdPromptCacheQuotaScan {
    pub(in crate::astro_ssd_prompt_cache) eviction_candidates_oldest_written_first:
        Vec<GlobalAstroSsdPromptCacheEvictionCandidate>,
    pub(in crate::astro_ssd_prompt_cache) total_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) visual_embedding_total_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) block_strand_nodes_by_directory:
        HashMap<PathBuf, BlockStrandNode>,
}

#[derive(Clone, Debug)]
pub(in crate::astro_ssd_prompt_cache) struct BlockStrandNode {
    pub(in crate::astro_ssd_prompt_cache) parent_directory_path: Option<PathBuf>,
    pub(in crate::astro_ssd_prompt_cache) surviving_child_directories: HashSet<PathBuf>,
    pub(in crate::astro_ssd_prompt_cache) requires_child_for_boundary: bool,
    pub(in crate::astro_ssd_prompt_cache) remaining_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) tracked_file_paths: Vec<PathBuf>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(in crate::astro_ssd_prompt_cache) struct GlobalAstroSsdPromptCacheBlockIdentity {
    // A hash alone is not globally unique: separate model/revision directories
    // can contain the same token hash, and the same directory can retain stale
    // files from another tensor layout. All three fields are required before a
    // manifest parent edge may connect two blocks.
    pub(in crate::astro_ssd_prompt_cache) blocks_directory_path: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) storage_contract_fingerprint: String,
    pub(in crate::astro_ssd_prompt_cache) block_hash: [u8; 32],
}

#[derive(Debug)]
pub(in crate::astro_ssd_prompt_cache) struct GlobalAstroSsdPromptCacheBlockDirectory {
    pub(in crate::astro_ssd_prompt_cache) identity: GlobalAstroSsdPromptCacheBlockIdentity,
    pub(in crate::astro_ssd_prompt_cache) topology: ManifestTopologyFields,
    pub(in crate::astro_ssd_prompt_cache) boundary_file_path: Option<PathBuf>,
    pub(in crate::astro_ssd_prompt_cache) boundary_file_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) block_directory_path: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) file_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) modified_at: SystemTime,
    pub(in crate::astro_ssd_prompt_cache) tracked_file_paths: Vec<PathBuf>,
}

pub(in crate::astro_ssd_prompt_cache) type BlockDirectoryMap =
    HashMap<GlobalAstroSsdPromptCacheBlockIdentity, GlobalAstroSsdPromptCacheBlockDirectory>;
pub(in crate::astro_ssd_prompt_cache) type ChildrenByParentMap =
    HashMap<GlobalAstroSsdPromptCacheBlockIdentity, Vec<GlobalAstroSsdPromptCacheBlockIdentity>>;

pub(in crate::astro_ssd_prompt_cache) fn scan_global_astro_ssd_prompt_cache_quota(
    global_astro_ssd_prompt_cache_root_directory: &Path,
    excluded_directory: Option<&Path>,
) -> Result<GlobalAstroSsdPromptCacheQuotaScan, AstroSsdPromptCacheDiskStoreError> {
    scan_global_astro_ssd_prompt_cache_quota_with_protected(
        global_astro_ssd_prompt_cache_root_directory,
        excluded_directory,
        &[],
    )
}

pub(in crate::astro_ssd_prompt_cache) fn scan_global_astro_ssd_prompt_cache_quota_with_protected(
    global_astro_ssd_prompt_cache_root_directory: &Path,
    excluded_directory: Option<&Path>,
    protected_block_directory_paths: &[PathBuf],
) -> Result<GlobalAstroSsdPromptCacheQuotaScan, AstroSsdPromptCacheDiskStoreError> {
    let mut standalone_files = Vec::new();
    let mut stale_directories = Vec::new();
    let mut block_directories = Vec::new();
    scan_global_astro_ssd_prompt_cache_entries(
        global_astro_ssd_prompt_cache_root_directory,
        excluded_directory,
        &mut standalone_files,
        &mut stale_directories,
        &mut block_directories,
    )?;
    let mut total_size_bytes = 0_u64;
    let mut visual_embedding_total_size_bytes = 0_u64;
    for standalone_file in &standalone_files {
        total_size_bytes = checked_add_global_size(
            global_astro_ssd_prompt_cache_root_directory,
            total_size_bytes,
            standalone_file.file_size_bytes,
        )?;
        if standalone_file.is_visual_embedding {
            visual_embedding_total_size_bytes = checked_add_global_size(
                global_astro_ssd_prompt_cache_root_directory,
                visual_embedding_total_size_bytes,
                standalone_file.file_size_bytes,
            )?;
        }
    }
    for stale_directory in &stale_directories {
        total_size_bytes = checked_add_global_size(
            global_astro_ssd_prompt_cache_root_directory,
            total_size_bytes,
            stale_directory.file_size_bytes,
        )?;
    }
    for block_directory in &block_directories {
        total_size_bytes = checked_add_global_size(
            global_astro_ssd_prompt_cache_root_directory,
            total_size_bytes,
            block_directory.file_size_bytes,
        )?;
    }

    let mut eviction_candidates = standalone_files
        .into_iter()
        .map(GlobalAstroSsdPromptCacheEvictionCandidate::StandaloneFile)
        .chain(
            stale_directories
                .into_iter()
                .map(GlobalAstroSsdPromptCacheEvictionCandidate::StaleDirectory),
        )
        .collect::<Vec<_>>();
    let (block_eviction_candidates, block_strand_nodes_by_directory) =
        build_block_eviction_candidates(block_directories, protected_block_directory_paths)?;
    eviction_candidates.extend(block_eviction_candidates);
    // Strict tier priority first (stale -> unpinned partial tails ->
    // unprotected redundant boundaries -> unshared subtrees -> shared/pinned
    // subtrees -> active redundant boundaries -> emergency landmark boundaries).
    // Within each tier, oldest-write-first provides deterministic LRU-like relief.
    eviction_candidates.sort_by(|left_candidate, right_candidate| {
        left_candidate
            .tier_sort_key()
            .cmp(&right_candidate.tier_sort_key())
            .then_with(|| {
                left_candidate
                    .modified_at()
                    .cmp(&right_candidate.modified_at())
            })
            .then_with(|| {
                left_candidate
                    .reverse_root_block_index()
                    .cmp(&right_candidate.reverse_root_block_index())
            })
            .then_with(|| {
                left_candidate
                    .tie_breaker_path()
                    .cmp(right_candidate.tie_breaker_path())
            })
    });

    Ok(GlobalAstroSsdPromptCacheQuotaScan {
        eviction_candidates_oldest_written_first: eviction_candidates,
        total_size_bytes,
        visual_embedding_total_size_bytes,
        block_strand_nodes_by_directory,
    })
}

fn scan_global_astro_ssd_prompt_cache_entries(
    global_astro_ssd_prompt_cache_root_directory: &Path,
    excluded_directory: Option<&Path>,
    standalone_files: &mut Vec<GlobalAstroSsdPromptCacheFile>,
    stale_directories: &mut Vec<GlobalAstroSsdPromptCacheStaleDirectory>,
    block_directories: &mut Vec<GlobalAstroSsdPromptCacheBlockDirectory>,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    let mut pending_directories = vec![global_astro_ssd_prompt_cache_root_directory.to_path_buf()];
    while let Some(pending_directory) = pending_directories.pop() {
        if excluded_directory.is_some_and(|directory| pending_directory == directory) {
            continue;
        }
        for (entry_path, entry_file_type) in
            disk_store_file::read_directory_entries_with_types(&pending_directory)?
        {
            if excluded_directory.is_some_and(|directory| entry_path == directory) {
                continue;
            }
            if entry_file_type.is_dir() {
                // A valid block directory is a leaf for this traversal: its
                // contents are counted together by `scan_block_directory`.
                if is_stale_block_staging_directory(&entry_path) {
                    stale_directories.push(scan_stale_directory(&entry_path)?);
                } else if let Some(block_directory) = scan_block_directory(&entry_path)? {
                    block_directories.push(block_directory);
                } else {
                    pending_directories.push(entry_path);
                }
            } else {
                standalone_files.push(scan_standalone_file(&entry_path)?);
            }
        }
    }
    Ok(())
}

fn scan_standalone_file(
    file_path: &Path,
) -> Result<GlobalAstroSsdPromptCacheFile, AstroSsdPromptCacheDiskStoreError> {
    let file_metadata = fs::symlink_metadata(file_path).map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
            block_file_path: file_path.to_path_buf(),
            source,
        }
    })?;
    let modified_at = file_metadata.modified().map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
            block_file_path: file_path.to_path_buf(),
            source,
        }
    })?;
    let is_visual_embedding = file_path.parent().is_some_and(|parent_directory| {
        parent_directory
            .file_name()
            .is_some_and(|directory_name| directory_name == "visual_embeddings")
    });
    // `kv_blocks` and `recurrent_snapshots` are retired pre-format-11 storage
    // trees. Their files are recoverable astro SSD prompt cache artifacts, not valid committed
    // blocks, so startup may reclaim them before current-format content.
    let is_obsolete_format_artifact = file_path.ancestors().any(|ancestor_path| {
        ancestor_path.file_name().is_some_and(|directory_name| {
            directory_name == "kv_blocks"
                || directory_name == "recurrent_snapshots"
                || directory_name == "speculative_prefill_selections"
                || directory_name == "speculative_prefill_target_states"
        })
    });
    let cleanup_classification = if file_path
        .extension()
        .is_some_and(|extension| extension == "tmp")
    {
        GlobalAstroSsdPromptCacheStandaloneFileClassification::AbandonedTransaction
    } else if is_obsolete_format_artifact {
        GlobalAstroSsdPromptCacheStandaloneFileClassification::ObsoleteFormat
    } else {
        GlobalAstroSsdPromptCacheStandaloneFileClassification::CommittedArtifact
    };
    Ok(GlobalAstroSsdPromptCacheFile {
        file_path: file_path.to_path_buf(),
        file_size_bytes: file_metadata.len(),
        modified_at,
        is_visual_embedding,
        cleanup_classification,
    })
}

fn read_directory_modified_at(
    directory_path: &Path,
) -> Result<SystemTime, AstroSsdPromptCacheDiskStoreError> {
    let directory_metadata = fs::symlink_metadata(directory_path).map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
            block_file_path: directory_path.to_path_buf(),
            source,
        }
    })?;
    directory_metadata.modified().map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
            block_file_path: directory_path.to_path_buf(),
            source,
        }
    })
}

fn scan_stale_directory(
    directory_path: &Path,
) -> Result<GlobalAstroSsdPromptCacheStaleDirectory, AstroSsdPromptCacheDiskStoreError> {
    let modified_at = read_directory_modified_at(directory_path)?;
    let (file_size_bytes, tracked_file_paths) = directory_file_size_and_paths(directory_path)?;
    Ok(GlobalAstroSsdPromptCacheStaleDirectory {
        directory_path: directory_path.to_path_buf(),
        file_size_bytes,
        modified_at,
        tracked_file_paths,
    })
}

fn read_block_modified_at(
    directory_path: &Path,
) -> Result<SystemTime, AstroSsdPromptCacheDiskStoreError> {
    // Prefer `manifest.json`'s mtime over the directory's mtime: unlinking
    // `boundary.safetensors` during geometric boundary thinning bumps the
    // parent directory's POSIX/APFS mtime to "now", which would otherwise make
    // an hours-old thinned branch appear newer than the active branch.
    let manifest_path = directory_path.join(BLOCK_MANIFEST_FILE_NAME);
    if let Ok(manifest_metadata) = fs::symlink_metadata(&manifest_path)
        && let Ok(manifest_modified_at) = manifest_metadata.modified()
    {
        return Ok(manifest_modified_at);
    }
    read_directory_modified_at(directory_path)
}

fn scan_block_directory(
    directory_path: &Path,
) -> Result<Option<GlobalAstroSsdPromptCacheBlockDirectory>, AstroSsdPromptCacheDiskStoreError> {
    let Some(blocks_directory_path) = directory_path.parent().filter(|parent_directory| {
        parent_directory
            .file_name()
            .is_some_and(|directory_name| directory_name == "blocks")
    }) else {
        return Ok(None);
    };
    let Some(block_hash) =
        disk_store_file::parse_astro_ssd_prompt_cache_file_hash_from_path(directory_path)
    else {
        return Ok(None);
    };
    let modified_at = read_block_modified_at(directory_path)?;
    // Global quota scans every model and revision, so it cannot validate a
    // foreign manifest against the active model contract. It reads only the
    // topology fields needed for safe grouping. Invalid manifests receive a
    // path-unique synthetic fingerprint, preventing accidental ancestry joins.
    let (storage_contract_fingerprint, topology) =
        read_unvalidated_manifest_topology(directory_path, block_hash);
    let (boundary_file_path, boundary_file_size_bytes) =
        read_boundary_file_metadata(directory_path);
    let (file_size_bytes, tracked_file_paths) = directory_file_size_and_paths(directory_path)?;
    Ok(Some(GlobalAstroSsdPromptCacheBlockDirectory {
        identity: GlobalAstroSsdPromptCacheBlockIdentity {
            blocks_directory_path: blocks_directory_path.to_path_buf(),
            storage_contract_fingerprint,
            block_hash,
        },
        topology,
        boundary_file_path,
        boundary_file_size_bytes,
        block_directory_path: directory_path.to_path_buf(),
        file_size_bytes,
        modified_at,
        tracked_file_paths,
    }))
}

#[derive(Debug)]
pub(in crate::astro_ssd_prompt_cache) struct ManifestTopologyFields {
    pub(in crate::astro_ssd_prompt_cache) block_index: u32,
    pub(in crate::astro_ssd_prompt_cache) parent_block_hash: Option<[u8; 32]>,
    pub(in crate::astro_ssd_prompt_cache) has_sequence_state: bool,
    pub(in crate::astro_ssd_prompt_cache) has_boundary_state: bool,
    pub(in crate::astro_ssd_prompt_cache) token_count: u32,
    pub(in crate::astro_ssd_prompt_cache) is_partial_tail: bool,
    pub(in crate::astro_ssd_prompt_cache) lineage_anchor_digest: Option<[u8; 16]>,
    pub(in crate::astro_ssd_prompt_cache) is_pinned: bool,
}

fn read_unvalidated_manifest_topology(
    directory_path: &Path,
    block_hash: [u8; 32],
) -> (String, ManifestTopologyFields) {
    let block_manifest =
        AstroSsdPromptCacheBlockManifest::read_unvalidated_from_block_directory(directory_path)
            .ok()
            .filter(|manifest| manifest.block_hash().ok() == Some(block_hash));
    let Some(block_manifest) = block_manifest else {
        return (
            format!("invalid-manifest:{}", directory_path.display()),
            ManifestTopologyFields {
                block_index: 0,
                parent_block_hash: None,
                has_sequence_state: false,
                has_boundary_state: false,
                token_count: 0,
                is_partial_tail: false,
                lineage_anchor_digest: None,
                is_pinned: false,
            },
        );
    };
    (
        block_manifest.storage_contract_fingerprint().to_owned(),
        ManifestTopologyFields {
            block_index: block_manifest.block_index(),
            parent_block_hash: block_manifest.parent_block_hash(),
            has_sequence_state: block_manifest.has_sequence_state(),
            has_boundary_state: block_manifest.has_boundary_state(),
            token_count: block_manifest.token_count().unwrap_or(0),
            is_partial_tail: block_manifest.is_partial_tail(),
            lineage_anchor_digest: block_manifest.lineage_anchor_digest(),
            is_pinned: block_manifest.is_pinned(),
        },
    )
}

fn read_boundary_file_metadata(directory_path: &Path) -> (Option<PathBuf>, u64) {
    let boundary_candidate_path = directory_path.join(BOUNDARY_STATE_FILE_NAME);
    match fs::symlink_metadata(&boundary_candidate_path) {
        Ok(metadata) if metadata.is_file() => (Some(boundary_candidate_path), metadata.len()),
        _ => (None, 0),
    }
}

fn build_block_eviction_candidates(
    block_directories: Vec<GlobalAstroSsdPromptCacheBlockDirectory>,
    protected_block_directory_paths: &[PathBuf],
) -> Result<
    (
        Vec<GlobalAstroSsdPromptCacheEvictionCandidate>,
        HashMap<PathBuf, BlockStrandNode>,
    ),
    AstroSsdPromptCacheDiskStoreError,
> {
    let block_directory_by_identity = block_directories
        .into_iter()
        .map(|block_directory| (block_directory.identity.clone(), block_directory))
        .collect::<HashMap<_, _>>();
    let children_by_parent_identity = build_children_by_parent_map(&block_directory_by_identity);
    let block_strand_nodes_by_directory =
        build_block_strand_nodes(&block_directory_by_identity, &children_by_parent_identity);
    let mut eviction_candidates = build_interior_boundary_candidates(
        &block_directory_by_identity,
        protected_block_directory_paths,
    );
    let primary_partial_tail_identities = collect_primary_unpinned_partial_tail_identities(
        &block_directory_by_identity,
        &children_by_parent_identity,
    );
    for (block_identity, root_block_directory) in &block_directory_by_identity {
        if would_strand_single_child_boundaryless_parent(
            block_identity,
            root_block_directory,
            &block_directory_by_identity,
            &children_by_parent_identity,
        ) {
            continue;
        }
        let subtree_candidate = build_single_block_subtree_candidate(
            block_identity,
            root_block_directory,
            &block_directory_by_identity,
            &children_by_parent_identity,
            &primary_partial_tail_identities,
        )?;
        eviction_candidates.push(GlobalAstroSsdPromptCacheEvictionCandidate::BlockSubtree(
            subtree_candidate,
        ));
    }
    Ok((eviction_candidates, block_strand_nodes_by_directory))
}

fn build_children_by_parent_map(
    block_directory_by_identity: &BlockDirectoryMap,
) -> ChildrenByParentMap {
    // Build parent -> children edges only inside one blocks directory and one
    // storage fingerprint. This is the core guard against cross-model eviction.
    let mut children_by_parent_identity = ChildrenByParentMap::new();
    for block_directory in block_directory_by_identity.values() {
        let Some(parent_block_hash) = block_directory.topology.parent_block_hash else {
            continue;
        };
        let parent_identity = parent_identity_of(block_directory, parent_block_hash);
        children_by_parent_identity
            .entry(parent_identity)
            .or_default()
            .push(block_directory.identity.clone());
    }
    children_by_parent_identity
}

pub(in crate::astro_ssd_prompt_cache) fn parent_identity_of(
    block_directory: &GlobalAstroSsdPromptCacheBlockDirectory,
    parent_block_hash: [u8; 32],
) -> GlobalAstroSsdPromptCacheBlockIdentity {
    GlobalAstroSsdPromptCacheBlockIdentity {
        blocks_directory_path: block_directory.identity.blocks_directory_path.clone(),
        storage_contract_fingerprint: block_directory
            .identity
            .storage_contract_fingerprint
            .clone(),
        block_hash: parent_block_hash,
    }
}

fn build_block_strand_nodes(
    block_directory_by_identity: &BlockDirectoryMap,
    children_by_parent_identity: &ChildrenByParentMap,
) -> HashMap<PathBuf, BlockStrandNode> {
    block_directory_by_identity
        .iter()
        .map(|(block_identity, block_directory)| {
            let parent_directory_path =
                block_directory
                    .topology
                    .parent_block_hash
                    .and_then(|parent_hash| {
                        block_directory_by_identity
                            .get(&parent_identity_of(block_directory, parent_hash))
                            .map(|parent_dir| parent_dir.block_directory_path.clone())
                    });
            let surviving_child_directories = children_by_parent_identity
                .get(block_identity)
                .into_iter()
                .flatten()
                .filter_map(|child_identity| {
                    block_directory_by_identity
                        .get(child_identity)
                        .map(|child_dir| child_dir.block_directory_path.clone())
                })
                .collect();
            let requires_child_for_boundary = block_directory.topology.has_sequence_state
                && block_directory.topology.has_boundary_state
                && block_directory.boundary_file_path.is_none();
            (
                block_directory.block_directory_path.clone(),
                BlockStrandNode {
                    parent_directory_path,
                    surviving_child_directories,
                    requires_child_for_boundary,
                    remaining_size_bytes: block_directory.file_size_bytes,
                    tracked_file_paths: block_directory.tracked_file_paths.clone(),
                },
            )
        })
        .collect()
}

pub(in crate::astro_ssd_prompt_cache) fn directory_file_size_and_paths(
    directory_path: &Path,
) -> Result<(u64, Vec<PathBuf>), AstroSsdPromptCacheDiskStoreError> {
    let mut pending_directories = vec![directory_path.to_path_buf()];
    let mut total_size_bytes = 0_u64;
    let mut tracked_file_paths = Vec::new();
    while let Some(pending_directory) = pending_directories.pop() {
        for (entry_path, entry_file_type) in
            disk_store_file::read_directory_entries_with_types(&pending_directory)?
        {
            if entry_file_type.is_dir() {
                pending_directories.push(entry_path);
                continue;
            }
            let file_metadata = fs::symlink_metadata(&entry_path).map_err(|source| {
                AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
                    block_file_path: entry_path.clone(),
                    source,
                }
            })?;
            total_size_bytes = total_size_bytes
                .checked_add(file_metadata.len())
                .ok_or_else(|| {
                    AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheSizeOverflow {
                        global_astro_ssd_prompt_cache_root_directory: directory_path.to_path_buf(),
                    }
                })?;
            tracked_file_paths.push(entry_path);
        }
    }
    Ok((total_size_bytes, tracked_file_paths))
}

fn checked_add_global_size(
    global_astro_ssd_prompt_cache_root_directory: &Path,
    accumulated_size_bytes: u64,
    additional_size_bytes: u64,
) -> Result<u64, AstroSsdPromptCacheDiskStoreError> {
    accumulated_size_bytes
        .checked_add(additional_size_bytes)
        .ok_or_else(
            || AstroSsdPromptCacheDiskStoreError::GlobalAstroSsdPromptCacheSizeOverflow {
                global_astro_ssd_prompt_cache_root_directory:
                    global_astro_ssd_prompt_cache_root_directory.to_path_buf(),
            },
        )
}

fn is_stale_block_staging_directory(directory_path: &Path) -> bool {
    directory_path.parent().is_some_and(|parent_directory| {
        parent_directory
            .file_name()
            .is_some_and(|directory_name| directory_name == "blocks")
    }) && directory_path
        .file_name()
        .and_then(|directory_name| directory_name.to_str())
        .is_some_and(|directory_name| directory_name.contains(".staging-"))
}
