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
