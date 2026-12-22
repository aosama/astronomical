//! Startup scan: discovers, validates, and cleans persistent astro SSD prompt cache files
//! during `AstroSsdPromptCacheDiskStore::open()`.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use crate::astro_ssd_prompt_cache::block_manifest::{
    AstroSsdPromptCacheBlockManifest, BOUNDARY_STATE_FILE_NAME, SEQUENCE_STATE_FILE_NAME,
};
use crate::astro_ssd_prompt_cache::disk_store_error::AstroSsdPromptCacheDiskStoreError;
use crate::astro_ssd_prompt_cache::disk_store_file::{
    AstroSsdPromptCacheFileKind, open_without_following_symlinks,
    parse_astro_ssd_prompt_cache_file_hash_from_path,
    remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent,
    remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent, validate_current_file_header,
};
use crate::astro_ssd_prompt_cache::disk_store_index::{
    AstroSsdPromptCacheDiskStoreIndex, TrackedAstroSsdPromptCacheBlock,
    TrackedAstroSsdPromptCacheFile,
};
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;
use crate::astro_ssd_prompt_cache::startup_cleanup_evidence::AstroSsdPromptCacheStartupCleanupEvidence;

pub fn scan_current_format_directory<HeaderValidator>(
    directory: &Path,
    file_kind: AstroSsdPromptCacheFileKind,
    tracked_files: &mut AstroSsdPromptCacheDiskStoreIndex,
    startup_cleanup_evidence: &mut AstroSsdPromptCacheStartupCleanupEvidence,
    header_validator: HeaderValidator,
) -> Result<(), AstroSsdPromptCacheDiskStoreError>
where
    HeaderValidator: Fn(&std::fs::File, &Path) -> bool,
{
    for (entry_path, entry_file_type) in
        crate::astro_ssd_prompt_cache::disk_store_file::read_directory_entries_with_types(
            directory,
        )?
    {
        if entry_path
            .extension()
            .is_some_and(|extension| extension == "tmp")
        {
            let removed_byte_count = astro_ssd_prompt_cache_owned_file_byte_count(&entry_path)?;
            remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(&entry_path)?;
            startup_cleanup_evidence
                .interrupted_transaction_recovery
                .record_artifact(removed_byte_count);
            continue;
        }
        if !entry_file_type.is_file()
            || entry_path
                .extension()
                .is_none_or(|ext| ext != "safetensors")
        {
            continue;
        }
        let Some(astro_ssd_prompt_cache_file_hash) =
            parse_astro_ssd_prompt_cache_file_hash_from_path(&entry_path)
        else {
            let removed_byte_count = astro_ssd_prompt_cache_owned_file_byte_count(&entry_path)?;
            remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(&entry_path)?;
            startup_cleanup_evidence
                .corrupt_current_format
                .record_artifact(removed_byte_count);
            continue;
        };
        let file_size_bytes = std::fs::symlink_metadata(&entry_path)
            .map(|metadata| metadata.len())
            .map_err(
                |source| AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
                    block_file_path: entry_path.clone(),
                    source,
                },
            )?;
        let file = open_without_following_symlinks(&entry_path).map_err(|source| {
            AstroSsdPromptCacheDiskStoreError::OpenBlockFile {
                block_file_path: entry_path.clone(),
                source,
            }
        })?;
        if !header_validator(&file, &entry_path) {
            remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(&entry_path)?;
            startup_cleanup_evidence
                .corrupt_current_format
                .record_artifact(file_size_bytes);
            continue;
        }
        tracked_files.insert_file(
            file_kind,
            astro_ssd_prompt_cache_file_hash,
            TrackedAstroSsdPromptCacheFile {
                file_path: entry_path,
                file_size_bytes,
            },
        );
    }
    Ok(())
}

pub fn scan_current_format_block_directories(
    blocks_directory: &Path,
    tracked_files: &mut AstroSsdPromptCacheDiskStoreIndex,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    startup_cleanup_evidence: &mut AstroSsdPromptCacheStartupCleanupEvidence,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    // Phase one validates each directory in isolation and builds candidates.
    // Phase two below validates cross-directory ancestry before indexing any of
    // them, preventing lookup from observing a partially accepted graph.
    let mut block_candidate_by_hash = HashMap::new();
    for block_directory_path in list_block_directories(blocks_directory)? {
        match classify_block_directory(
            &block_directory_path,
            astro_ssd_prompt_cache_model_contract,
        )? {
            BlockDirectoryVerdict::Candidate {
                block_hash,
                block_candidate,
            } => {
                block_candidate_by_hash.insert(block_hash, block_candidate);
            }
            BlockDirectoryVerdict::Discard(discard_reason) => discard_block_directory(
                &block_directory_path,
                startup_cleanup_evidence,
                discard_reason,
            )?,
        }
    }
    reconcile_block_topology(
        block_candidate_by_hash,
        tracked_files,
        astro_ssd_prompt_cache_model_contract,
        startup_cleanup_evidence,
    )
}

/// The directories directly inside `blocks_directory`; stray files are left
/// alone. The listing completes before any directory is discarded, because
/// POSIX leaves `readdir` unspecified for entries removed while it iterates.
fn list_block_directories(
    blocks_directory: &Path,
) -> Result<Vec<PathBuf>, AstroSsdPromptCacheDiskStoreError> {
    Ok(
        crate::astro_ssd_prompt_cache::disk_store_file::read_directory_entries_with_types(
            blocks_directory,
        )?
        .into_iter()
        .filter_map(|(entry_path, entry_file_type)| entry_file_type.is_dir().then_some(entry_path))
        .collect(),
    )
}

/// What phase one decides about one block directory on its own.
enum BlockDirectoryVerdict {
    Candidate {
        block_hash: [u8; 32],
        block_candidate: BlockDirectoryCandidate,
    },
    Discard(BlockDirectoryDiscardReason),
}

/// Judges one block directory without looking at any other: its name, its
/// manifest, and whether the manifest names the directory's own hash.
/// Only failures to read state files are errors; a malformed block is a
/// verdict, so one corrupt directory never stops the scan.
fn classify_block_directory(
    block_directory_path: &Path,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
) -> Result<BlockDirectoryVerdict, AstroSsdPromptCacheDiskStoreError> {
    let corrupt_verdict =
        BlockDirectoryVerdict::Discard(BlockDirectoryDiscardReason::CorruptCurrentFormat);
    let Some(block_directory_name) = block_directory_path.file_name().and_then(OsStr::to_str)
    else {
        return Ok(corrupt_verdict);
    };
    // A staging name proves publication never reached its atomic directory
    // rename. Remove the whole transaction; individual files are not salvageable.
    if block_directory_name.contains(".staging-") {
        return Ok(BlockDirectoryVerdict::Discard(
            BlockDirectoryDiscardReason::InterruptedTransaction,
        ));
    }
    let Some(block_hash) = parse_astro_ssd_prompt_cache_file_hash_from_path(block_directory_path)
    else {
        return Ok(corrupt_verdict);
    };
    let Ok(block_manifest) = AstroSsdPromptCacheBlockManifest::read_from_block_directory(
        block_directory_path,
        astro_ssd_prompt_cache_model_contract,
    ) else {
        return Ok(corrupt_verdict);
    };
    if block_manifest.block_hash().ok() != Some(block_hash) {
        return Ok(corrupt_verdict);
    }
    // Missing or invalid state remains `None` until topology reconciliation.
    // That later phase can distinguish a legal compacted parent boundary from
    // an incomplete leaf or a block missing required sequence state.
    let validated_state_files = validated_state_files_for_manifest(
        block_directory_path,
        &block_manifest,
        astro_ssd_prompt_cache_model_contract,
    )?;
    let Some(resolved_token_count) = resolve_scanned_block_token_count(
        block_manifest.token_count(),
        validated_state_files.sequence_header_token_count,
        astro_ssd_prompt_cache_model_contract.block_token_count(),
    ) else {
        return Ok(corrupt_verdict);
    };
    let is_partial_tail = block_manifest.is_partial_tail()
        || (resolved_token_count as usize)
            < astro_ssd_prompt_cache_model_contract.block_token_count();
    Ok(BlockDirectoryVerdict::Candidate {
        block_hash,
        block_candidate: BlockDirectoryCandidate {
            block_directory_path: block_directory_path.to_path_buf(),
            block_index: block_manifest.block_index(),
            parent_block_hash: block_manifest.parent_block_hash(),
            token_count: resolved_token_count,
            is_partial_tail,
            lineage_anchor_digest: block_manifest.lineage_anchor_digest(),
            is_pinned: block_manifest.is_pinned(),
            sequence_state_file: validated_state_files.sequence_state_file,
            boundary_state_file: validated_state_files.boundary_state_file,
        },
    })
}

fn resolve_scanned_block_token_count(
    manifest_token_count: Option<u32>,
    sequence_header_token_count: Option<usize>,
    contract_block_token_count: usize,
) -> Option<u32> {
    if let (Some(manifest_count), Some(header_count)) =
        (manifest_token_count, sequence_header_token_count)
        && manifest_count as usize != header_count
    {
        return None;
    }
    if let Some(manifest_count) = manifest_token_count {
        return Some(manifest_count);
    }
    if let Some(header_count) = sequence_header_token_count {
        return u32::try_from(header_count).ok();
    }
    u32::try_from(contract_block_token_count).ok()
}

struct BlockDirectoryCandidate {
    block_directory_path: PathBuf,
    block_index: u32,
    parent_block_hash: Option<[u8; 32]>,
    token_count: u32,
    is_partial_tail: bool,
    lineage_anchor_digest: Option<[u8; 16]>,
    is_pinned: bool,
    sequence_state_file: Option<TrackedAstroSsdPromptCacheFile>,
    boundary_state_file: Option<TrackedAstroSsdPromptCacheFile>,
}

/// Why a block directory was removed during startup scan. The reason selects
/// the evidence bucket the removal is recorded under, so the operator-facing
/// cleanup report separates interrupted transactions (expected after a crash
/// mid-publish) from genuinely corrupt current-format directories.
#[derive(Debug, PartialEq, Eq)]
enum BlockDirectoryDiscardReason {
    CorruptCurrentFormat,
    InterruptedTransaction,
}

/// Removes one astro SSD prompt cache block directory and records its reclaimed bytes in
/// the evidence bucket matching the discard reason. Every scan rejection path
/// funnels through here so byte accounting and removal can never drift apart.
fn discard_block_directory(
    block_directory_path: &Path,
    startup_cleanup_evidence: &mut AstroSsdPromptCacheStartupCleanupEvidence,
    discard_reason: BlockDirectoryDiscardReason,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    let removed_byte_count =
        astro_ssd_prompt_cache_owned_directory_byte_count(block_directory_path)?;
    remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(block_directory_path)?;
    match discard_reason {
        BlockDirectoryDiscardReason::CorruptCurrentFormat => startup_cleanup_evidence
            .corrupt_current_format
            .record_block(removed_byte_count),
        BlockDirectoryDiscardReason::InterruptedTransaction => startup_cleanup_evidence
            .interrupted_transaction_recovery
            .record_block(removed_byte_count),
    }
    Ok(())
}

/// Validates the state files a block manifest declares, skipping (as `None`)
/// the kinds it does not. Missing or invalid state remains `None` until
/// topology reconciliation, which can distinguish a legal compacted parent
/// boundary from an incomplete leaf or a block missing required sequence
/// state.
struct ValidatedBlockStateFiles {
    sequence_state_file: Option<TrackedAstroSsdPromptCacheFile>,
    sequence_header_token_count: Option<usize>,
    boundary_state_file: Option<TrackedAstroSsdPromptCacheFile>,
}

fn validated_state_files_for_manifest(
    block_directory_path: &Path,
    block_manifest: &AstroSsdPromptCacheBlockManifest,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
) -> Result<ValidatedBlockStateFiles, AstroSsdPromptCacheDiskStoreError> {
    let (sequence_state_file, sequence_header_token_count) = if block_manifest.has_sequence_state()
    {
        match validate_block_state_file(
            &block_directory_path.join(SEQUENCE_STATE_FILE_NAME),
            AstroSsdPromptCacheFileKind::SequenceStateBlock,
            astro_ssd_prompt_cache_model_contract,
        )? {
            Some((tracked_file, header_token_count)) => (Some(tracked_file), header_token_count),
            None => (None, None),
        }
    } else {
        (None, None)
    };
    let boundary_state_file = if block_manifest.has_boundary_state() {
        validate_block_state_file(
            &block_directory_path.join(BOUNDARY_STATE_FILE_NAME),
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
            astro_ssd_prompt_cache_model_contract,
        )?
        .map(|(tracked_file, _header_token_count)| tracked_file)
    } else {
        None
    };
    Ok(ValidatedBlockStateFiles {
        sequence_state_file,
        sequence_header_token_count,
        boundary_state_file,
    })
}

fn validate_block_state_file(
    state_file_path: &Path,
    file_kind: AstroSsdPromptCacheFileKind,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
) -> Result<
    Option<(TrackedAstroSsdPromptCacheFile, Option<usize>)>,
    AstroSsdPromptCacheDiskStoreError,
> {
    let state_file_size_bytes = match std::fs::symlink_metadata(state_file_path) {
        Ok(file_metadata) if file_metadata.is_file() => file_metadata.len(),
        Ok(_) => return Ok(None),
        Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(source) => {
            return Err(AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
                block_file_path: state_file_path.to_path_buf(),
                source,
            });
        }
    };
    let state_file = open_without_following_symlinks(state_file_path).map_err(|source| {
        AstroSsdPromptCacheDiskStoreError::OpenBlockFile {
            block_file_path: state_file_path.to_path_buf(),
            source,
        }
    })?;
    let Ok(header_token_count) = validate_current_file_header(
        file_kind,
        &state_file,
        state_file_path,
        astro_ssd_prompt_cache_model_contract,
    ) else {
        return Ok(None);
    };
    Ok(Some((
        TrackedAstroSsdPromptCacheFile {
            file_path: state_file_path.to_path_buf(),
            file_size_bytes: state_file_size_bytes,
        },
        header_token_count,
    )))
}

fn reconcile_block_topology(
    mut block_candidate_by_hash: HashMap<[u8; 32], BlockDirectoryCandidate>,
    tracked_files: &mut AstroSsdPromptCacheDiskStoreIndex,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
    startup_cleanup_evidence: &mut AstroSsdPromptCacheStartupCleanupEvidence,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    // Sequence ancestry is transitive. Removing one invalid parent can orphan a
    // child that looked valid in the previous pass, so iterate to a fixed point.
    loop {
        let invalid_block_hashes = block_candidate_by_hash
            .iter()
            .filter_map(|(block_hash, block_candidate)| {
                (!block_candidate_has_valid_sequence_ancestry(
                    block_candidate,
                    &block_candidate_by_hash,
                    astro_ssd_prompt_cache_model_contract,
                ))
                .then_some(*block_hash)
            })
            .collect::<Vec<_>>();
        if invalid_block_hashes.is_empty() {
            break;
        }
        remove_invalid_block_candidates(
            &invalid_block_hashes,
            &mut block_candidate_by_hash,
            startup_cleanup_evidence,
        )?;
    }

    // Boundary retention is intentionally asymmetric: a non-checkpoint parent
    // may omit its boundary once a child exists, but leaves and checkpoints may not.
    let block_hashes_with_children = block_candidate_by_hash
        .values()
        .filter_map(|block_candidate| block_candidate.parent_block_hash)
        .collect::<HashSet<_>>();
    let invalid_boundary_block_hashes = block_candidate_by_hash
        .iter()
        .filter_map(|(block_hash, block_candidate)| {
            (!block_candidate_has_valid_boundary_topology(
                *block_hash,
                block_candidate,
                &block_hashes_with_children,
                astro_ssd_prompt_cache_model_contract,
            ))
            .then_some(*block_hash)
        })
        .collect::<Vec<_>>();
    remove_invalid_block_candidates(
        &invalid_boundary_block_hashes,
        &mut block_candidate_by_hash,
        startup_cleanup_evidence,
    )?;
    // Boundary removals can create new sequence orphans. Prune those descendants
    // to a fixed point before exposing the surviving graph to lookup.
    loop {
        let orphan_block_hashes = block_candidate_by_hash
            .iter()
            .filter_map(|(block_hash, block_candidate)| {
                (block_candidate.block_index > 0
                    && block_candidate.parent_block_hash.is_none_or(|parent_hash| {
                        !block_candidate_by_hash.contains_key(&parent_hash)
                    }))
                .then_some(*block_hash)
            })
            .collect::<Vec<_>>();
        if orphan_block_hashes.is_empty() {
            break;
        }
        remove_invalid_block_candidates(
            &orphan_block_hashes,
            &mut block_candidate_by_hash,
            startup_cleanup_evidence,
        )?;
    }

    for (block_hash, block_candidate) in block_candidate_by_hash {
        tracked_files.insert_block(
            block_hash,
            TrackedAstroSsdPromptCacheBlock {
                block_directory_path: block_candidate.block_directory_path,
                block_index: block_candidate.block_index,
                parent_block_hash: block_candidate.parent_block_hash,
                token_count: block_candidate.token_count,
                is_partial_tail: block_candidate.is_partial_tail,
                lineage_anchor_digest: block_candidate.lineage_anchor_digest,
                is_pinned: block_candidate.is_pinned,
                sequence_state_file: block_candidate.sequence_state_file,
                boundary_state_file: block_candidate.boundary_state_file,
            },
        );
    }
    Ok(())
}

fn block_candidate_has_valid_sequence_ancestry(
    block_candidate: &BlockDirectoryCandidate,
    block_candidate_by_hash: &HashMap<[u8; 32], BlockDirectoryCandidate>,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
) -> bool {
    if astro_ssd_prompt_cache_model_contract.has_sequence_state()
        && block_candidate.sequence_state_file.is_none()
    {
        return false;
    }
    // A child edge is valid only when indices are consecutive. Content hashes do
    // not encode an independently inspectable ordinal, so the manifest supplies it.
    match (
        block_candidate.block_index,
        block_candidate.parent_block_hash,
    ) {
        (0, None) => true,
        (0, Some(_)) | (_, None) => false,
        (block_index, Some(parent_block_hash)) => block_candidate_by_hash
            .get(&parent_block_hash)
            .is_some_and(|parent_candidate| {
                parent_candidate.block_index.checked_add(1) == Some(block_index)
            }),
    }
}

fn block_candidate_has_valid_boundary_topology(
    block_hash: [u8; 32],
    block_candidate: &BlockDirectoryCandidate,
    block_hashes_with_children: &HashSet<[u8; 32]>,
    astro_ssd_prompt_cache_model_contract: &AstroSsdPromptCacheModelContract,
) -> bool {
    if !astro_ssd_prompt_cache_model_contract.has_boundary_state()
        || block_candidate.boundary_state_file.is_some()
    {
        return true;
    }
    // Only hybrid state can reconstruct a compacted parent's boundary from a
    // later boundary plus the complete sequence chain. Under geometric
    // thinning, any non-root, unpinned hybrid block with a surviving child may
    // omit its boundary snapshot; roots, pinned blocks, and leaves must keep it.
    astro_ssd_prompt_cache_model_contract.has_sequence_state()
        && block_candidate.block_index > 0
        && !block_candidate.is_pinned
        && block_hashes_with_children.contains(&block_hash)
}

fn remove_invalid_block_candidates(
    invalid_block_hashes: &[[u8; 32]],
    block_candidate_by_hash: &mut HashMap<[u8; 32], BlockDirectoryCandidate>,
    startup_cleanup_evidence: &mut AstroSsdPromptCacheStartupCleanupEvidence,
) -> Result<(), AstroSsdPromptCacheDiskStoreError> {
    for invalid_block_hash in invalid_block_hashes {
        if let Some(invalid_block_candidate) = block_candidate_by_hash.remove(invalid_block_hash) {
            let removed_byte_count = astro_ssd_prompt_cache_owned_directory_byte_count(
                &invalid_block_candidate.block_directory_path,
            )?;
            remove_astro_ssd_prompt_cache_owned_directory_or_confirm_absent(
                &invalid_block_candidate.block_directory_path,
            )?;
            startup_cleanup_evidence
                .corrupt_current_format
                .record_block(removed_byte_count);
        }
    }
    Ok(())
}

fn astro_ssd_prompt_cache_owned_file_byte_count(
    file_path: &Path,
) -> Result<u64, AstroSsdPromptCacheDiskStoreError> {
    std::fs::symlink_metadata(file_path)
        .map(|file_metadata| file_metadata.len())
        .map_err(
            |source| AstroSsdPromptCacheDiskStoreError::ReadBlockMetadata {
                block_file_path: file_path.to_path_buf(),
                source,
            },
        )
}

fn astro_ssd_prompt_cache_owned_directory_byte_count(
    directory_path: &Path,
) -> Result<u64, AstroSsdPromptCacheDiskStoreError> {
    let mut pending_directories = vec![directory_path.to_path_buf()];
    let mut total_byte_count = 0_u64;
    while let Some(pending_directory) = pending_directories.pop() {
        for (entry_path, entry_file_type) in
            crate::astro_ssd_prompt_cache::disk_store_file::read_directory_entries_with_types(
                &pending_directory,
            )?
        {
            if entry_file_type.is_dir() {
                pending_directories.push(entry_path);
            } else {
                total_byte_count = total_byte_count
                    .saturating_add(astro_ssd_prompt_cache_owned_file_byte_count(&entry_path)?);
            }
        }
    }
    Ok(total_byte_count)
}

#[cfg(test)]
#[path = "disk_store_scan_tests.rs"]
mod disk_store_scan_tests;
