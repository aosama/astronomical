//! Typed eviction units produced by the global astro SSD prompt cache scan.
//!
//! Committed astro SSD prompt cache blocks are never represented as independent files.
//! They are grouped into ancestry-closed subtrees so eviction cannot leave a
//! descendant whose required sequence-state parent has disappeared.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[derive(Debug)]
pub(in crate::astro_ssd_prompt_cache) struct GlobalAstroSsdPromptCacheFile {
    pub(in crate::astro_ssd_prompt_cache) file_path: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) file_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) modified_at: SystemTime,
    pub(in crate::astro_ssd_prompt_cache) is_visual_embedding: bool,
    pub(in crate::astro_ssd_prompt_cache) cleanup_classification:
        GlobalAstroSsdPromptCacheStandaloneFileClassification,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::astro_ssd_prompt_cache) enum GlobalAstroSsdPromptCacheStandaloneFileClassification {
    AbandonedTransaction,
    ObsoleteFormat,
    CommittedArtifact,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::astro_ssd_prompt_cache) enum GlobalAstroSsdPromptCacheCleanupClassification {
    InterruptedTransactionRecovery,
    ObsoleteFormat,
    QuotaEviction,
}

#[derive(Debug)]
pub(in crate::astro_ssd_prompt_cache) struct GlobalAstroSsdPromptCacheStaleDirectory {
    pub(in crate::astro_ssd_prompt_cache) directory_path: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) file_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) modified_at: SystemTime,
    pub(in crate::astro_ssd_prompt_cache) tracked_file_paths: Vec<PathBuf>,
}

/// Strict eviction priority order across `astro_ssd_prompt_cache` artifacts.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::astro_ssd_prompt_cache) enum GlobalAstroSsdPromptCacheEvictionTier {
    /// Stale staging directories, `.tmp` files, and obsolete format artifacts.
    Tier0Unconditional = 0,
    /// Unpinned partial-tail leaf blocks (`Turn T - 1` backups before `Turn T`).
    Tier1UnpinnedPartialTailLeaf = 1,
    /// Interior hybrid `BoundaryStateSnapshot` files ordered by geometric cost.
    Tier2InteriorBoundarySnapshot = 2,
    /// Unshared, unpinned committed `BlockSubtree` units.
    Tier3UnsharedBlockSubtree = 3,
    /// Shared-prefix (`>= 2` children) or pinned committed `BlockSubtree` units.
    Tier4SharedOrPinnedBlockSubtree = 4,
}

#[derive(Debug)]
pub(in crate::astro_ssd_prompt_cache) struct GlobalAstroSsdPromptCacheBoundaryFile {
    pub(in crate::astro_ssd_prompt_cache) boundary_file_path: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) block_directory_path: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) file_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) modified_at: SystemTime,
    pub(in crate::astro_ssd_prompt_cache) eviction_order_rank: usize,
    pub(in crate::astro_ssd_prompt_cache) is_in_protected_ancestry: bool,
}

#[derive(Debug)]
pub(in crate::astro_ssd_prompt_cache) struct GlobalAstroSsdPromptCacheBlockSubtree {
    pub(in crate::astro_ssd_prompt_cache) root_block_directory_path: PathBuf,
    pub(in crate::astro_ssd_prompt_cache) root_block_index: u32,
    pub(in crate::astro_ssd_prompt_cache) file_size_bytes: u64,
    pub(in crate::astro_ssd_prompt_cache) modified_at: SystemTime,
    pub(in crate::astro_ssd_prompt_cache) tier: GlobalAstroSsdPromptCacheEvictionTier,
    pub(in crate::astro_ssd_prompt_cache) tier_sub_rank: u8,
    pub(in crate::astro_ssd_prompt_cache) block_directory_paths: Vec<PathBuf>,
    pub(in crate::astro_ssd_prompt_cache) tracked_file_paths: Vec<PathBuf>,
}

#[derive(Debug)]
pub(in crate::astro_ssd_prompt_cache) enum GlobalAstroSsdPromptCacheEvictionCandidate {
    /// A non-block artifact such as a visual embedding or legacy temporary file.
    StandaloneFile(GlobalAstroSsdPromptCacheFile),
    /// An abandoned `.staging-*` transaction, always removable before content.
    StaleDirectory(GlobalAstroSsdPromptCacheStaleDirectory),
    /// One interior hybrid `boundary.safetensors` file eligible for thinning.
    InteriorBoundaryFile(GlobalAstroSsdPromptCacheBoundaryFile),
    /// One committed block and every descendant in the same storage namespace.
    BlockSubtree(GlobalAstroSsdPromptCacheBlockSubtree),
}

impl GlobalAstroSsdPromptCacheEvictionCandidate {
    pub(in crate::astro_ssd_prompt_cache) fn eviction_tier(
        &self,
    ) -> GlobalAstroSsdPromptCacheEvictionTier {
        match self {
            Self::StandaloneFile(file) => match file.cleanup_classification {
                GlobalAstroSsdPromptCacheStandaloneFileClassification::AbandonedTransaction
                | GlobalAstroSsdPromptCacheStandaloneFileClassification::ObsoleteFormat => {
                    GlobalAstroSsdPromptCacheEvictionTier::Tier0Unconditional
                }
                GlobalAstroSsdPromptCacheStandaloneFileClassification::CommittedArtifact => {
                    GlobalAstroSsdPromptCacheEvictionTier::Tier3UnsharedBlockSubtree
                }
            },
            Self::StaleDirectory(_) => GlobalAstroSsdPromptCacheEvictionTier::Tier0Unconditional,
            Self::InteriorBoundaryFile(_) => {
                GlobalAstroSsdPromptCacheEvictionTier::Tier2InteriorBoundarySnapshot
            }
            Self::BlockSubtree(subtree) => subtree.tier,
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn tier_sort_key(
        &self,
    ) -> (GlobalAstroSsdPromptCacheEvictionTier, u8, usize) {
        match self {
            Self::InteriorBoundaryFile(boundary_file) => (
                GlobalAstroSsdPromptCacheEvictionTier::Tier2InteriorBoundarySnapshot,
                u8::from(boundary_file.is_in_protected_ancestry),
                boundary_file.eviction_order_rank,
            ),
            Self::BlockSubtree(subtree) => (subtree.tier, subtree.tier_sub_rank, 0),
            Self::StandaloneFile(_) | Self::StaleDirectory(_) => (self.eviction_tier(), 0, 0),
        }
    }

    /// Higher block indices sort first inside the same LRU timestamp so a
    /// trimmed descendant subtree evicts before wiping out its own ancestor.
    pub(in crate::astro_ssd_prompt_cache) fn reverse_root_block_index(
        &self,
    ) -> std::cmp::Reverse<u32> {
        match self {
            Self::BlockSubtree(subtree) => std::cmp::Reverse(subtree.root_block_index),
            _ => std::cmp::Reverse(0),
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn modified_at(&self) -> SystemTime {
        match self {
            Self::StandaloneFile(global_astro_ssd_prompt_cache_file) => {
                global_astro_ssd_prompt_cache_file.modified_at
            }
            Self::StaleDirectory(global_astro_ssd_prompt_cache_stale_directory) => {
                global_astro_ssd_prompt_cache_stale_directory.modified_at
            }
            Self::InteriorBoundaryFile(boundary_file) => boundary_file.modified_at,
            Self::BlockSubtree(global_astro_ssd_prompt_cache_block_subtree) => {
                global_astro_ssd_prompt_cache_block_subtree.modified_at
            }
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn tie_breaker_path(&self) -> &Path {
        // Filesystem timestamps may have coarse resolution. A stable path tie
        // breaker makes eviction deterministic across scans of identical state.
        match self {
            Self::StandaloneFile(global_astro_ssd_prompt_cache_file) => {
                &global_astro_ssd_prompt_cache_file.file_path
            }
            Self::StaleDirectory(global_astro_ssd_prompt_cache_stale_directory) => {
                &global_astro_ssd_prompt_cache_stale_directory.directory_path
            }
            Self::InteriorBoundaryFile(boundary_file) => &boundary_file.boundary_file_path,
            Self::BlockSubtree(global_astro_ssd_prompt_cache_block_subtree) => {
                &global_astro_ssd_prompt_cache_block_subtree.root_block_directory_path
            }
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn unconditional_cleanup_classification(
        &self,
    ) -> Option<GlobalAstroSsdPromptCacheCleanupClassification> {
        match self {
            Self::StandaloneFile(global_astro_ssd_prompt_cache_file) => {
                match global_astro_ssd_prompt_cache_file.cleanup_classification {
                    GlobalAstroSsdPromptCacheStandaloneFileClassification::AbandonedTransaction => {
                        Some(GlobalAstroSsdPromptCacheCleanupClassification::InterruptedTransactionRecovery)
                    }
                    GlobalAstroSsdPromptCacheStandaloneFileClassification::ObsoleteFormat => {
                        Some(GlobalAstroSsdPromptCacheCleanupClassification::ObsoleteFormat)
                    }
                    GlobalAstroSsdPromptCacheStandaloneFileClassification::CommittedArtifact => None,
                }
            }
            Self::StaleDirectory(_) => {
                Some(GlobalAstroSsdPromptCacheCleanupClassification::InterruptedTransactionRecovery)
            }
            Self::InteriorBoundaryFile(_) | Self::BlockSubtree(_) => None,
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn is_unconditionally_removable(&self) -> bool {
        self.unconditional_cleanup_classification().is_some()
    }

    pub(in crate::astro_ssd_prompt_cache) fn removed_artifact_count(&self) -> usize {
        usize::from(matches!(
            self,
            Self::StandaloneFile(_) | Self::InteriorBoundaryFile(_)
        ))
    }

    pub(in crate::astro_ssd_prompt_cache) fn removed_block_count(&self) -> usize {
        match self {
            Self::StandaloneFile(_) | Self::InteriorBoundaryFile(_) => 0,
            Self::StaleDirectory(_) => 1,
            Self::BlockSubtree(global_astro_ssd_prompt_cache_block_subtree) => {
                global_astro_ssd_prompt_cache_block_subtree
                    .block_directory_paths
                    .len()
            }
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn file_size_bytes(&self) -> u64 {
        match self {
            Self::StandaloneFile(global_astro_ssd_prompt_cache_file) => {
                global_astro_ssd_prompt_cache_file.file_size_bytes
            }
            Self::StaleDirectory(global_astro_ssd_prompt_cache_stale_directory) => {
                global_astro_ssd_prompt_cache_stale_directory.file_size_bytes
            }
            Self::InteriorBoundaryFile(boundary_file) => boundary_file.file_size_bytes,
            Self::BlockSubtree(global_astro_ssd_prompt_cache_block_subtree) => {
                global_astro_ssd_prompt_cache_block_subtree.file_size_bytes
            }
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn visual_embedding_size_bytes(&self) -> u64 {
        if let Self::StandaloneFile(global_astro_ssd_prompt_cache_file) = self
            && global_astro_ssd_prompt_cache_file.is_visual_embedding
        {
            global_astro_ssd_prompt_cache_file.file_size_bytes
        } else {
            0
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn tracked_file_paths(&self) -> &[PathBuf] {
        match self {
            Self::StandaloneFile(global_astro_ssd_prompt_cache_file) => {
                std::slice::from_ref(&global_astro_ssd_prompt_cache_file.file_path)
            }
            Self::StaleDirectory(global_astro_ssd_prompt_cache_stale_directory) => {
                &global_astro_ssd_prompt_cache_stale_directory.tracked_file_paths
            }
            Self::InteriorBoundaryFile(boundary_file) => {
                std::slice::from_ref(&boundary_file.boundary_file_path)
            }
            Self::BlockSubtree(global_astro_ssd_prompt_cache_block_subtree) => {
                &global_astro_ssd_prompt_cache_block_subtree.tracked_file_paths
            }
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn block_directory_paths(&self) -> &[PathBuf] {
        match self {
            Self::BlockSubtree(global_astro_ssd_prompt_cache_block_subtree) => {
                &global_astro_ssd_prompt_cache_block_subtree.block_directory_paths
            }
            _ => &[],
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn contains_protected_block_directory(
        &self,
        protected_block_directory_paths: &[PathBuf],
    ) -> bool {
        // Protect the whole subtree candidate if any member intersects the
        // active chain. Tier 2 interior boundary thinning leaves sequence state
        // and ancestry intact, so it does not match here.
        let Self::BlockSubtree(global_astro_ssd_prompt_cache_block_subtree) = self else {
            return false;
        };
        global_astro_ssd_prompt_cache_block_subtree
            .block_directory_paths
            .iter()
            .any(|block_directory_path| {
                protected_block_directory_paths.contains(block_directory_path)
            })
    }
}
