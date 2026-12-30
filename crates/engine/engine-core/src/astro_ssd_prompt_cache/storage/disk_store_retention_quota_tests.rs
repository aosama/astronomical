//! End-to-end quota-eviction and startup-topology tests for Slice 1 of #3094
//! and regression coverage for #3308.

use model_primitives::performance_attribution::PerformanceAttribution;

use crate::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout,
    AstroDecoderStateCacheTensorDtype, AstroDecoderStateCacheTensorLayout,
};
use crate::astro_ssd_prompt_cache::block_manifest::BOUNDARY_STATE_FILE_NAME;
use crate::astro_ssd_prompt_cache::disk_store_file::remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent;
use crate::astro_ssd_prompt_cache::host_state_tensor::{
    AstroSsdPromptCacheHostTensor, AstroSsdPromptCacheHostTensorElements,
    AstroSsdPromptCacheHostTensors,
};
use crate::astro_ssd_prompt_cache::{
    AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheDiskStore, AstroSsdPromptCacheDiskStoreConfig,
    AstroSsdPromptCacheModelContract,
};

const HYBRID_BLOCK_TOKENS: usize = 8;

fn synthetic_hybrid_model_contract(quota_bytes: u64) -> AstroSsdPromptCacheModelContract {
    let layout = AstroDecoderStateCacheLayout::new(vec![
        AstroDecoderStateCacheLayerLayout::append_only_attention(
            AstroDecoderStateCacheTensorLayout::sequence(
                "attention.keys",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0, 2],
                1,
            ),
            AstroDecoderStateCacheTensorLayout::sequence(
                "attention.values",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 0, 2],
                1,
            ),
            HYBRID_BLOCK_TOKENS,
        ),
        AstroDecoderStateCacheLayerLayout::recurrent_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(
                "linear.state",
                AstroDecoderStateCacheTensorDtype::Float16,
                vec![1, 4, 2],
            ),
        ),
    ])
    .expect("hybrid layout should be valid");
    AstroSsdPromptCacheModelContract::resolve(
        "hybrid-quota-test".to_owned(),
        "v1".to_owned(),
        layout,
        128,
        1_000_000,
        quota_bytes,
        None,
        4,
    )
    .expect("hybrid contract should resolve")
}

fn hybrid_tensors(
    model_contract: &AstroSsdPromptCacheModelContract,
    token_count: usize,
) -> (
    AstroSsdPromptCacheHostTensors,
    AstroSsdPromptCacheHostTensors,
) {
    let sequence_tensors =
        crate::astro_ssd_prompt_cache::synthetic_contract_test_support::fixture_sequence_tensors_for_contract(
            model_contract,
            token_count,
        );
    let mut boundary_tensors = AstroSsdPromptCacheHostTensors::new();
    for layout in model_contract
        .astro_decoder_state_cache_layout()
        .boundary_tensor_layouts()
    {
        boundary_tensors.insert(
            layout.persistent_tensor_name(),
            AstroSsdPromptCacheHostTensor {
                safetensors_dtype_name: "F16",
                shape: vec![1, 4, 2],
                elements: AstroSsdPromptCacheHostTensorElements::SixteenBit(vec![0x3C00; 8]),
            },
        );
    }
    (sequence_tensors, boundary_tensors)
}

fn open_temp_hybrid_store(
    max_size_bytes: u64,
) -> (
    tempfile::TempDir,
    AstroSsdPromptCacheModelContract,
    AstroSsdPromptCacheDiskStore,
) {
    let temp_dir = tempfile::tempdir().expect("temp dir should create");
    let model_contract = synthetic_hybrid_model_contract(max_size_bytes);
    let config = AstroSsdPromptCacheDiskStoreConfig::new(
        temp_dir.path().join("hybrid-quota-test").join("v1"),
        temp_dir.path().to_path_buf(),
        max_size_bytes,
    );
    let store = AstroSsdPromptCacheDiskStore::open(config, model_contract.clone())
        .expect("store should open");
    (temp_dir, model_contract, store)
}

fn publish_hybrid_block(
    store: &AstroSsdPromptCacheDiskStore,
    block_key: &AstroSsdPromptCacheBlockKey,
    parent_key: Option<&AstroSsdPromptCacheBlockKey>,
    is_pinned: bool,
) {
    let (sequence_tensors, boundary_tensors) =
        hybrid_tensors(&store.model_contract, block_key.token_count());
    let mut attribution = PerformanceAttribution::disabled();
    store
        .publish_host_block_with_pin_and_performance_attribution(
            block_key,
            parent_key,
            &sequence_tensors,
            &boundary_tensors,
            is_pinned,
            &mut attribution,
        )
        .expect("block publish should succeed");
}

#[test]
fn should_not_strand_boundaryless_parent_when_quota_evicts_leaf_subtree() {
    let (temp_dir, model_contract, mut store) = open_temp_hybrid_store(1_000_000);

    let root = AstroSsdPromptCacheBlockKey::for_root_block(&model_contract, &[1; 8]).unwrap();
    let parent = root.for_child_block(&[2; 8]).unwrap();
    let child = parent.for_child_block(&[3; 8]).unwrap();
    publish_hybrid_block(&store, &root, None, false);
    publish_hybrid_block(&store, &parent, Some(&root), false);
    publish_hybrid_block(&store, &child, Some(&parent), false);

    // Simulate a compacted interior parent whose boundary.safetensors was removed.
    let parent_dir = store
        .lock_tracked_files()
        .block(&parent.block_hash())
        .unwrap()
        .block_directory_path
        .clone();
    remove_astro_ssd_prompt_cache_owned_file_or_confirm_absent(
        &parent_dir.join(BOUNDARY_STATE_FILE_NAME),
    )
    .expect("parent boundary removal should succeed");
    store.lock_tracked_files().remove_file(
        crate::astro_ssd_prompt_cache::disk_store_file::AstroSsdPromptCacheFileKind::BoundaryStateSnapshot,
        &parent.block_hash(),
    );
    store
        .refresh_global_astro_ssd_prompt_cache_accounting()
        .expect("accounting should refresh");

    // Trigger runtime quota eviction fitting root alone, forcing parent+child
    // to be evicted atomically without stranding the boundary-less parent.
    let root_bytes = store
        .lock_tracked_files()
        .block(&root.block_hash())
        .map(|b| {
            b.sequence_state_file
                .as_ref()
                .map_or(0, |f| f.file_size_bytes)
                + b.boundary_state_file
                    .as_ref()
                    .map_or(0, |f| f.file_size_bytes)
                + 512
        })
        .unwrap();
    store.global_astro_ssd_prompt_cache_maximum_size_bytes = root_bytes;
    store
        .enforce_global_astro_ssd_prompt_cache_quota()
        .expect("quota eviction should succeed");

    let reopened_config = AstroSsdPromptCacheDiskStoreConfig::new(
        temp_dir.path().join("hybrid-quota-test").join("v1"),
        temp_dir.path().to_path_buf(),
        1_000_000,
    );
    let reopened = AstroSsdPromptCacheDiskStore::open(reopened_config, model_contract)
        .expect("reopening after quota eviction should succeed");

    let corrupt_blocks = reopened
        .startup_cleanup_evidence()
        .map_or(0, |e| e.corrupt_current_format.block_count);
    assert_eq!(corrupt_blocks, 0);
    assert!(reopened.has_kv_block(&root.block_hash()));
    assert!(!reopened.has_kv_block(&parent.block_hash()));
    assert!(!reopened.has_kv_block(&child.block_hash()));
}

#[test]
fn should_evict_tier1_partial_tails_before_tier2_boundaries_and_tier3_subtrees() {
    let (_temp_dir, model_contract, mut store) = open_temp_hybrid_store(1_000_000);

    let root = AstroSsdPromptCacheBlockKey::for_root_block(&model_contract, &[10; 8]).unwrap();
    let unpinned_tail = root.for_child_block(&[20, 21, 22, 23]).unwrap();
    let branch_1 = root.for_child_block(&[30; 8]).unwrap();
    let branch_2 = branch_1.for_child_block(&[31; 8]).unwrap();
    let branch_3 = branch_2.for_child_block(&[32; 8]).unwrap();
    let branch_4 = branch_3.for_child_block(&[33; 8]).unwrap();

    publish_hybrid_block(&store, &root, None, false);
    publish_hybrid_block(&store, &unpinned_tail, Some(&root), false);
    publish_hybrid_block(&store, &branch_1, Some(&root), false);
    publish_hybrid_block(&store, &branch_2, Some(&branch_1), false);
    publish_hybrid_block(&store, &branch_3, Some(&branch_2), false);
    publish_hybrid_block(&store, &branch_4, Some(&branch_3), false);

    let total_before = store.total_size_bytes();
    store.global_astro_ssd_prompt_cache_maximum_size_bytes = total_before - 10;
    store
        .enforce_global_astro_ssd_prompt_cache_quota()
        .expect("runtime quota eviction should succeed");

    // Tier 1 unpinned partial tail goes first; chain and boundaries stay intact.
    assert!(!store.has_kv_block(&unpinned_tail.block_hash()));
    assert!(store.has_kv_block(&branch_4.block_hash()));
    assert!(store.has_recurrent_snapshot(&branch_1.block_hash()));
}

#[test]
fn should_protect_pinned_prefix_until_all_unpinned_tiers_are_exhausted() {
    let (_temp_dir, model_contract, mut store) = open_temp_hybrid_store(1_000_000);

    let pinned_root_tail =
        AstroSsdPromptCacheBlockKey::for_root_block(&model_contract, &[41, 42, 43, 44]).unwrap();
    let unpinned_root =
        AstroSsdPromptCacheBlockKey::for_root_block(&model_contract, &[50; 8]).unwrap();
    publish_hybrid_block(&store, &pinned_root_tail, None, true);
    publish_hybrid_block(&store, &unpinned_root, None, false);

    store.global_astro_ssd_prompt_cache_maximum_size_bytes = store.total_size_bytes() / 2 + 64;
    store
        .enforce_global_astro_ssd_prompt_cache_quota()
        .expect("runtime quota eviction should keep pinned prefix");

    assert!(store.has_kv_block(&pinned_root_tail.block_hash()));
    assert!(!store.has_kv_block(&unpinned_root.block_hash()));
}

fn publish_linear_chain(
    store: &AstroSsdPromptCacheDiskStore,
    model_contract: &AstroSsdPromptCacheModelContract,
    seed: u32,
    length: usize,
) -> Vec<AstroSsdPromptCacheBlockKey> {
    let mut keys: Vec<AstroSsdPromptCacheBlockKey> = Vec::with_capacity(length);
    for step in 0..length {
        let tokens = [seed + step as u32; HYBRID_BLOCK_TOKENS];
        let key = match keys.last() {
            None => AstroSsdPromptCacheBlockKey::for_root_block(model_contract, &tokens).unwrap(),
            Some(parent) => parent.for_child_block(&tokens).unwrap(),
        };
        publish_hybrid_block(store, &key, keys.last(), false);
        keys.push(key);
    }
    keys
}

#[test]
fn should_evict_stale_dead_branch_before_stripping_active_chain_boundaries() {
    let (_temp_dir, model_contract, mut store) = open_temp_hybrid_store(1_000_000);

    // Publish an older unrelated branch first so its mtime is strictly older.
    let stale_branch = publish_linear_chain(&store, &model_contract, 1_000, 6);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let active_branch = publish_linear_chain(&store, &model_contract, 2_000, 8);

    let active_size_plus_one_block = store.total_size_bytes()
        - stale_branch
            .iter()
            .filter_map(|key| store.lock_tracked_files().block(&key.block_hash()).cloned())
            .map(|block| {
                block
                    .sequence_state_file
                    .as_ref()
                    .map_or(0, |f| f.file_size_bytes)
                    + block
                        .boundary_state_file
                        .as_ref()
                        .map_or(0, |f| f.file_size_bytes)
            })
            .sum::<u64>()
        + 4_096;
    store.global_astro_ssd_prompt_cache_maximum_size_bytes = active_size_plus_one_block;

    // Extending the active chain under quota pressure must evict the stale
    // Tier-3 dead branch instead of stripping any active interior boundary.
    let active_tip = active_branch.last().unwrap();
    let next_active = active_tip
        .for_child_block(&[2_999; HYBRID_BLOCK_TOKENS])
        .unwrap();
    publish_hybrid_block(&store, &next_active, Some(active_tip), false);

    assert!(
        !store.has_kv_block(&stale_branch.last().unwrap().block_hash()),
        "stale unshared branch should be evicted in Tier 3 before active boundaries are stripped"
    );
    for (block_index, key) in active_branch.iter().enumerate() {
        assert!(
            store.has_recurrent_snapshot(&key.block_hash()),
            "active chain block {block_index} must retain its boundary.safetensors while stale branches absorb quota pressure"
        );
    }
    assert!(store.has_recurrent_snapshot(&next_active.block_hash()));
}

fn single_block_sizes(
    store: &AstroSsdPromptCacheDiskStore,
    key: &AstroSsdPromptCacheBlockKey,
) -> (u64, u64) {
    let block = store
        .lock_tracked_files()
        .block(&key.block_hash())
        .cloned()
        .unwrap();
    let block_dir_bytes = std::fs::read_dir(&block.block_directory_path)
        .unwrap()
        .map(|entry| entry.unwrap().metadata().unwrap().len())
        .sum::<u64>();
    let boundary_bytes = block.boundary_state_file.as_ref().unwrap().file_size_bytes;
    (block_dir_bytes, boundary_bytes)
}

#[test]
fn should_keep_geometric_landmark_boundaries_on_single_oversized_chain_and_avoid_stranding_leaves()
{
    let (_temp_dir, model_contract, mut store) = open_temp_hybrid_store(1_000_000);

    // Build a 16-block chain with no competing dead branches so Tier 5 must
    // thin redundant interior boundaries while preserving geometric landmarks.
    let chain = publish_linear_chain(&store, &model_contract, 3_000, 16);
    let (block_bytes, boundary_bytes) = single_block_sizes(&store, &chain[1]);

    // Set the ceiling so committing `next_key` requires stripping 4 redundant
    // interior boundaries in Tier 5 while keeping all geometric landmarks intact.
    let total_before = store.total_size_bytes();
    store.global_astro_ssd_prompt_cache_maximum_size_bytes =
        total_before + block_bytes - boundary_bytes * 4;
    let next_key = chain
        .last()
        .unwrap()
        .for_child_block(&[3_999; HYBRID_BLOCK_TOKENS])
        .unwrap();
    publish_hybrid_block(&store, &next_key, chain.last(), false);

    // Tier 5 stripped some redundant interior boundaries, yet multiple
    // geometric landmarks survive between root (0) and near-tail (13..=16) so
    // a mid-chain fork never collapses all the way back to block 0.
    let interior_count = chain.len() - 4;
    let surviving_interior_landmarks: Vec<usize> = chain
        .iter()
        .enumerate()
        .skip(1)
        .take(interior_count)
        .filter_map(|(idx, key)| {
            store
                .has_recurrent_snapshot(&key.block_hash())
                .then_some(idx)
        })
        .collect();
    assert!(
        surviving_interior_landmarks.len() < interior_count,
        "Tier 5 should thin redundant interior boundaries under single-chain quota pressure"
    );
    assert!(
        surviving_interior_landmarks.len() >= 3,
        "geometric interior landmarks must survive Tier 5 thinning: {surviving_interior_landmarks:?}"
    );
    assert!(store.has_recurrent_snapshot(&chain[0].block_hash()));
    assert!(store.has_recurrent_snapshot(&next_key.block_hash()));
}

#[test]
fn should_fall_back_to_tier6_emergency_landmark_thinning_when_single_chain_still_exceeds_quota() {
    let (_temp_dir, model_contract, mut store) = open_temp_hybrid_store(1_000_000);

    // 12 blocks (idx 0..=11): idx 1..=8 are eligible interior blocks (8 total;
    // Tier 5 keeps geometric landmarks so reclaiming 8 boundaries forces Tier 6).
    let chain = publish_linear_chain(&store, &model_contract, 4_000, 12);
    let (block_bytes, boundary_bytes) = single_block_sizes(&store, &chain[11]);

    let total_before = store.total_size_bytes();
    store.global_astro_ssd_prompt_cache_maximum_size_bytes =
        total_before + block_bytes - boundary_bytes * 8;
    let next_key = chain
        .last()
        .unwrap()
        .for_child_block(&[4_999; HYBRID_BLOCK_TOKENS])
        .unwrap();
    publish_hybrid_block(&store, &next_key, chain.last(), false);

    assert!(store.has_kv_block(&next_key.block_hash()));
    assert!(store.has_recurrent_snapshot(&chain[0].block_hash()));
    assert!(store.has_recurrent_snapshot(&next_key.block_hash()));
    let surviving_interior = (1..=8)
        .filter(|&idx| store.has_recurrent_snapshot(&chain[idx].block_hash()))
        .count();
    assert_eq!(surviving_interior, 0);
}

#[test]
fn should_reopen_under_lowered_quota_by_evicting_oldest_active_model_branch_while_keeping_pinned() {
    let (temp_dir, model_contract, store) = open_temp_hybrid_store(1_000_000);

    // Publish an older unpinned branch, a newer unpinned branch, and a pinned
    // root so reopening under a lowered quota smaller than total sequence-state
    // size must evict the oldest unpinned branch without failing startup.
    let old_branch = publish_linear_chain(&store, &model_contract, 5_000, 6);
    let pinned_root =
        AstroSsdPromptCacheBlockKey::for_root_block(&model_contract, &[5_500; HYBRID_BLOCK_TOKENS])
            .unwrap();
    publish_hybrid_block(&store, &pinned_root, None, true);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let newest_branch = publish_linear_chain(&store, &model_contract, 6_000, 4);

    let (child_block_bytes, _boundary_bytes) = single_block_sizes(&store, &newest_branch[1]);
    let lowered_quota_bytes = child_block_bytes * 5 + 256;
    drop(store);

    let reopened_config = AstroSsdPromptCacheDiskStoreConfig::new(
        temp_dir.path().join("hybrid-quota-test").join("v1"),
        temp_dir.path().to_path_buf(),
        lowered_quota_bytes,
    );
    let reopened = AstroSsdPromptCacheDiskStore::open(reopened_config, model_contract)
        .expect("reopening after lowering global quota must evict oldest active branches instead of failing");

    assert!(reopened.total_size_bytes() <= lowered_quota_bytes);
    let cleanup = reopened
        .startup_cleanup_evidence()
        .expect("startup quota eviction must record cleanup evidence");
    assert_eq!(cleanup.corrupt_current_format.block_count, 0);
    assert!(cleanup.quota_eviction.block_count >= old_branch.len() as u64);
    assert!(!reopened.has_kv_block(&old_branch.last().unwrap().block_hash()));
    assert!(reopened.has_kv_block(&pinned_root.block_hash()));
    assert!(reopened.has_kv_block(&newest_branch.last().unwrap().block_hash()));
}

#[test]
fn should_still_evict_dead_branch_in_tier3_after_its_partial_tail_was_evicted_in_tier1() {
    let (_temp_dir, model_contract, mut store) = open_temp_hybrid_store(1_000_000);

    // Dead branch ending in an unpinned partial-tail leaf (typical multi-turn
    // agent session layout) followed by a newer active chain.
    let stale_branch = publish_linear_chain(&store, &model_contract, 7_000, 6);
    let stale_partial_tail = stale_branch
        .last()
        .unwrap()
        .for_child_block(&[7_777, 7_778, 7_779, 7_780])
        .unwrap();
    publish_hybrid_block(&store, &stale_partial_tail, stale_branch.last(), false);
    std::thread::sleep(std::time::Duration::from_millis(20));
    let active_branch = publish_linear_chain(&store, &model_contract, 8_000, 8);

    // Set ceiling tightly around the active chain + 1 incoming block so Tier 1
    // first evicts `stale_partial_tail` and Tier 3 MUST still evict
    // `stale_branch` without skipping it or touching active-chain boundaries.
    let (child_block_bytes, _boundary_bytes) = single_block_sizes(&store, &active_branch[1]);
    store.global_astro_ssd_prompt_cache_maximum_size_bytes =
        child_block_bytes * (active_branch.len() as u64 + 1) + 256;

    let next_active = active_branch
        .last()
        .unwrap()
        .for_child_block(&[8_999; HYBRID_BLOCK_TOKENS])
        .unwrap();
    publish_hybrid_block(&store, &next_active, active_branch.last(), false);

    assert!(!store.has_kv_block(&stale_partial_tail.block_hash()));
    assert!(
        !store.has_kv_block(&stale_branch[0].block_hash()),
        "Tier 3 must still evict the dead branch even after Tier 1 evicted its partial-tail leaf"
    );
    for (block_index, key) in active_branch.iter().enumerate() {
        assert!(
            store.has_recurrent_snapshot(&key.block_hash()),
            "active chain block {block_index} must retain its boundary.safetensors"
        );
    }
    assert!(store.has_recurrent_snapshot(&next_active.block_hash()));
}
