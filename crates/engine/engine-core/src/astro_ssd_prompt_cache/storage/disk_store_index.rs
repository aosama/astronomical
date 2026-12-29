//! Process-local index of astro SSD prompt cache files already validated against disk.
//!
//! This index accelerates lookup and exposes counters, but it is never durable
//! authority. Publication updates it only after commit; startup rebuilds it from
//! disk; and read paths remove entries whose files disappeared concurrently.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use crate::astro_ssd_prompt_cache::disk_store_file::AstroSsdPromptCacheFileKind;

#[derive(Clone, Debug)]
pub struct TrackedAstroSsdPromptCacheFile {
    pub file_path: PathBuf,
    pub file_size_bytes: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct IndexedPartialTail {
    block_hash: [u8; 32],
    token_count: usize,
}

#[derive(Clone, Debug)]
pub struct TrackedAstroSsdPromptCacheBlock {
    // One entry represents the directory as a topology unit. State files remain
    // optional because retention may remove a redundant parent boundary while
    // preserving its required sequence state and ancestry metadata.
    pub block_directory_path: PathBuf,
    pub block_index: u32,
    pub parent_block_hash: Option<[u8; 32]>,
    pub token_count: u32,
    pub is_partial_tail: bool,
    pub lineage_anchor_digest: Option<[u8; 16]>,
    pub is_pinned: bool,
    pub sequence_state_file: Option<TrackedAstroSsdPromptCacheFile>,
    pub boundary_state_file: Option<TrackedAstroSsdPromptCacheFile>,
}

#[derive(Default)]
pub struct AstroSsdPromptCacheDiskStoreIndex {
    blocks: HashMap<[u8; 32], TrackedAstroSsdPromptCacheBlock>,
    partial_tails_by_parent: HashMap<(Option<[u8; 32]>, u32), Vec<IndexedPartialTail>>,
    visual_embeddings: HashMap<[u8; 32], TrackedAstroSsdPromptCacheFile>,
}

impl AstroSsdPromptCacheDiskStoreIndex {
    pub(in crate::astro_ssd_prompt_cache) fn sequence_state_block_count(&self) -> usize {
        self.blocks
            .values()
            .filter(|tracked_block| tracked_block.sequence_state_file.is_some())
            .count()
    }

    pub(in crate::astro_ssd_prompt_cache) fn boundary_state_snapshot_count(&self) -> usize {
        self.blocks
            .values()
            .filter(|tracked_block| tracked_block.boundary_state_file.is_some())
            .count()
    }

    pub(in crate::astro_ssd_prompt_cache) fn visual_embedding_count(&self) -> usize {
        self.visual_embeddings.len()
    }

    pub fn block(&self, block_hash: &[u8; 32]) -> Option<&TrackedAstroSsdPromptCacheBlock> {
        self.blocks.get(block_hash)
    }

    pub fn insert_block(
        &mut self,
        block_hash: [u8; 32],
        tracked_block: TrackedAstroSsdPromptCacheBlock,
    ) {
        if let Some(previous_block) = self.blocks.remove(&block_hash) {
            remove_partial_tail_index_entry(
                &mut self.partial_tails_by_parent,
                block_hash,
                &previous_block,
            );
        }
        insert_partial_tail_index_entry(
            &mut self.partial_tails_by_parent,
            block_hash,
            &tracked_block,
        );
        self.blocks.insert(block_hash, tracked_block);
    }

    pub fn set_block_pinned(&mut self, block_hash: &[u8; 32], is_pinned: bool) {
        if let Some(tracked_block) = self.blocks.get_mut(block_hash) {
            tracked_block.is_pinned = is_pinned;
        }
    }

    /// Returns distinct indexed partial-tail token counts `<= max_tail_tokens`
    /// under `(parent_block_hash, block_index)`, ordered longest-first.
    #[must_use]
    pub fn candidate_partial_tail_token_counts(
        &self,
        parent_block_hash: Option<[u8; 32]>,
        block_index: u32,
        max_tail_tokens: usize,
    ) -> Vec<usize> {
        let Some(indexed_tails) = self
            .partial_tails_by_parent
            .get(&(parent_block_hash, block_index))
        else {
            return Vec::new();
        };
        let mut distinct_token_counts = Vec::with_capacity(indexed_tails.len());
        for indexed_tail in indexed_tails {
            if indexed_tail.token_count == 0 || indexed_tail.token_count > max_tail_tokens {
                continue;
            }
            if distinct_token_counts.last() != Some(&indexed_tail.token_count) {
                distinct_token_counts.push(indexed_tail.token_count);
            }
        }
        distinct_token_counts
    }

    pub fn tracked_blocks(&self) -> Vec<([u8; 32], TrackedAstroSsdPromptCacheBlock)> {
        self.blocks
            .iter()
            .map(|(block_hash, tracked_block)| (*block_hash, tracked_block.clone()))
            .collect()
    }

    pub fn remove_block(
        &mut self,
        block_hash: &[u8; 32],
    ) -> Option<TrackedAstroSsdPromptCacheBlock> {
        let removed_block = self.blocks.remove(block_hash)?;
        remove_partial_tail_index_entry(
            &mut self.partial_tails_by_parent,
            *block_hash,
            &removed_block,
        );
        Some(removed_block)
    }

    /// Drops all tracked language decoder-state blocks and partial-tail entries
    /// while leaving tracked visual embeddings intact.
    pub fn clear_blocks_preserving_visual_embeddings(&mut self) {
        self.blocks.clear();
        self.partial_tails_by_parent.clear();
    }

    pub fn protected_ancestry_directory_paths(
        &self,
        chain_tip_block_hash: [u8; 32],
    ) -> Vec<PathBuf> {
        // Walk from tip to root, stopping on missing or cyclic topology. Startup
        // validation should have removed both, but quota protection must remain
        // bounded even if disk changes after the index was built.
        let mut protected_block_directory_paths = Vec::new();
        let mut visited_block_hashes = HashSet::new();
        let mut next_block_hash = Some(chain_tip_block_hash);
        while let Some(block_hash) = next_block_hash {
            if !visited_block_hashes.insert(block_hash) {
                break;
            }
            let Some(tracked_block) = self.blocks.get(&block_hash) else {
                break;
            };
            protected_block_directory_paths.push(tracked_block.block_directory_path.clone());
            next_block_hash = tracked_block.parent_block_hash;
        }
        protected_block_directory_paths
    }

    pub fn file(
        &self,
        astro_ssd_prompt_cache_file_kind: AstroSsdPromptCacheFileKind,
        astro_ssd_prompt_cache_file_hash: &[u8; 32],
    ) -> Option<&TrackedAstroSsdPromptCacheFile> {
        match astro_ssd_prompt_cache_file_kind {
            AstroSsdPromptCacheFileKind::SequenceStateBlock => self
                .blocks
                .get(astro_ssd_prompt_cache_file_hash)
                .and_then(|tracked_block| tracked_block.sequence_state_file.as_ref()),
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot => self
                .blocks
                .get(astro_ssd_prompt_cache_file_hash)
                .and_then(|tracked_block| tracked_block.boundary_state_file.as_ref()),
            AstroSsdPromptCacheFileKind::VisualEmbedding => {
                self.visual_embeddings.get(astro_ssd_prompt_cache_file_hash)
            }
        }
    }

    pub fn insert_file(
        &mut self,
        astro_ssd_prompt_cache_file_kind: AstroSsdPromptCacheFileKind,
        astro_ssd_prompt_cache_file_hash: [u8; 32],
        tracked_astro_ssd_prompt_cache_file: TrackedAstroSsdPromptCacheFile,
    ) {
        match astro_ssd_prompt_cache_file_kind {
            AstroSsdPromptCacheFileKind::SequenceStateBlock => {
                if let Some(tracked_block) = self.blocks.get_mut(&astro_ssd_prompt_cache_file_hash)
                {
                    tracked_block.sequence_state_file = Some(tracked_astro_ssd_prompt_cache_file);
                }
            }
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot => {
                if let Some(tracked_block) = self.blocks.get_mut(&astro_ssd_prompt_cache_file_hash)
                {
                    tracked_block.boundary_state_file = Some(tracked_astro_ssd_prompt_cache_file);
                }
            }
            AstroSsdPromptCacheFileKind::VisualEmbedding => {
                self.visual_embeddings.insert(
                    astro_ssd_prompt_cache_file_hash,
                    tracked_astro_ssd_prompt_cache_file,
                );
            }
        }
    }

    pub fn remove_file(
        &mut self,
        astro_ssd_prompt_cache_file_kind: AstroSsdPromptCacheFileKind,
        astro_ssd_prompt_cache_file_hash: &[u8; 32],
    ) -> Option<TrackedAstroSsdPromptCacheFile> {
        match astro_ssd_prompt_cache_file_kind {
            AstroSsdPromptCacheFileKind::SequenceStateBlock => self
                .blocks
                .get_mut(astro_ssd_prompt_cache_file_hash)
                .and_then(|tracked_block| tracked_block.sequence_state_file.take()),
            AstroSsdPromptCacheFileKind::BoundaryStateSnapshot => self
                .blocks
                .get_mut(astro_ssd_prompt_cache_file_hash)
                .and_then(|tracked_block| tracked_block.boundary_state_file.take()),
            AstroSsdPromptCacheFileKind::VisualEmbedding => self
                .visual_embeddings
                .remove(astro_ssd_prompt_cache_file_hash),
        }
    }

    pub(in crate::astro_ssd_prompt_cache) fn remove_files_by_path(
        &mut self,
        removed_file_paths: &[PathBuf],
    ) {
        // Global quota scans all model namespaces and returns paths rather than
        // active-model hashes. Reconcile those paths back into this local index.
        for tracked_block in self.blocks.values_mut() {
            if tracked_block
                .sequence_state_file
                .as_ref()
                .is_some_and(|tracked_file| removed_file_paths.contains(&tracked_file.file_path))
            {
                tracked_block.sequence_state_file = None;
            }
            if tracked_block
                .boundary_state_file
                .as_ref()
                .is_some_and(|tracked_file| removed_file_paths.contains(&tracked_file.file_path))
            {
                tracked_block.boundary_state_file = None;
            }
        }
        retain_files_not_removed(&mut self.visual_embeddings, removed_file_paths);
    }

    pub(in crate::astro_ssd_prompt_cache) fn remove_blocks_by_directory_paths(
        &mut self,
        removed_directory_paths: &[PathBuf],
    ) {
        // Remove complete topology entries only for subtree-directory eviction;
        // deleting one retained state file uses `remove_files_by_path` instead.
        struct RemovedBlockEntry {
            block_hash: [u8; 32],
            parent_block_hash: Option<[u8; 32]>,
            block_index: u32,
            is_partial_tail: bool,
        }
        let removed_block_entries: Vec<RemovedBlockEntry> = self
            .blocks
            .iter()
            .filter(|(_, tracked_block)| {
                removed_directory_paths.contains(&tracked_block.block_directory_path)
            })
            .map(|(block_hash, tracked_block)| RemovedBlockEntry {
                block_hash: *block_hash,
                parent_block_hash: tracked_block.parent_block_hash,
                block_index: tracked_block.block_index,
                is_partial_tail: tracked_block.is_partial_tail,
            })
            .collect();
        for removed_entry in removed_block_entries {
            self.blocks.remove(&removed_entry.block_hash);
            if removed_entry.is_partial_tail {
                remove_partial_tail_key(
                    &mut self.partial_tails_by_parent,
                    removed_entry.parent_block_hash,
                    removed_entry.block_index,
                    removed_entry.block_hash,
                );
            }
        }
    }
}

fn insert_partial_tail_index_entry(
    partial_tails_by_parent: &mut HashMap<(Option<[u8; 32]>, u32), Vec<IndexedPartialTail>>,
    block_hash: [u8; 32],
    tracked_block: &TrackedAstroSsdPromptCacheBlock,
) {
    if !tracked_block.is_partial_tail {
        return;
    }
    let parent_slot = (tracked_block.parent_block_hash, tracked_block.block_index);
    let indexed_tails = partial_tails_by_parent.entry(parent_slot).or_default();
    indexed_tails.push(IndexedPartialTail {
        block_hash,
        token_count: tracked_block.token_count as usize,
    });
    indexed_tails.sort_by(|left_tail, right_tail| {
        right_tail
            .token_count
            .cmp(&left_tail.token_count)
            .then_with(|| left_tail.block_hash.cmp(&right_tail.block_hash))
    });
}

fn remove_partial_tail_index_entry(
    partial_tails_by_parent: &mut HashMap<(Option<[u8; 32]>, u32), Vec<IndexedPartialTail>>,
    block_hash: [u8; 32],
    tracked_block: &TrackedAstroSsdPromptCacheBlock,
) {
    if !tracked_block.is_partial_tail {
        return;
    }
    remove_partial_tail_key(
        partial_tails_by_parent,
        tracked_block.parent_block_hash,
        tracked_block.block_index,
        block_hash,
    );
}

fn remove_partial_tail_key(
    partial_tails_by_parent: &mut HashMap<(Option<[u8; 32]>, u32), Vec<IndexedPartialTail>>,
    parent_block_hash: Option<[u8; 32]>,
    block_index: u32,
    block_hash: [u8; 32],
) {
    let parent_slot = (parent_block_hash, block_index);
    let Some(indexed_tails) = partial_tails_by_parent.get_mut(&parent_slot) else {
        return;
    };
    indexed_tails.retain(|indexed_tail| indexed_tail.block_hash != block_hash);
    if indexed_tails.is_empty() {
        partial_tails_by_parent.remove(&parent_slot);
    }
}

fn retain_files_not_removed(
    tracked_files: &mut HashMap<[u8; 32], TrackedAstroSsdPromptCacheFile>,
    removed_file_paths: &[PathBuf],
) {
    tracked_files.retain(|_, tracked_file| !removed_file_paths.contains(&tracked_file.file_path));
}
