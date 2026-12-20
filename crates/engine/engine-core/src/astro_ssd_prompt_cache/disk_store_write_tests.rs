//! The pure decisions publication makes about a block the index already
//! holds, over hand-built index entries and no disk store.

use std::path::PathBuf;

use super::{
    ExistingBlockCompleteness, existing_block_completeness,
    existing_block_matches_requested_topology,
};
use crate::astro_ssd_prompt_cache::disk_store_index::{
    TrackedAstroSsdPromptCacheBlock, TrackedAstroSsdPromptCacheFile,
};

fn tracked_state_file(file_name: &str) -> TrackedAstroSsdPromptCacheFile {
    TrackedAstroSsdPromptCacheFile {
        file_path: PathBuf::from(format!("/blocks/sonnet_18/{file_name}")),
        file_size_bytes: 1_024,
    }
}

fn indexed_block(
    has_sequence_state_file: bool,
    has_boundary_state_file: bool,
) -> TrackedAstroSsdPromptCacheBlock {
    TrackedAstroSsdPromptCacheBlock {
        block_directory_path: PathBuf::from("/blocks/sonnet_18"),
        block_index: 3,
        parent_block_hash: Some([7_u8; 32]),
        token_count: 64,
        is_partial_tail: false,
        lineage_anchor_digest: None,
        is_pinned: false,
        sequence_state_file: has_sequence_state_file
            .then(|| tracked_state_file("sequence_state.safetensors")),
        boundary_state_file: has_boundary_state_file
            .then(|| tracked_state_file("boundary_state.safetensors")),
    }
}

#[test]
fn should_call_a_block_complete_when_it_holds_every_state_file_the_model_requires() {
    assert_eq!(
        existing_block_completeness(true, true, &indexed_block(true, true)),
        ExistingBlockCompleteness::Complete
    );
}

#[test]
fn should_not_ask_for_a_state_kind_the_model_does_not_have() {
    assert_eq!(
        existing_block_completeness(true, false, &indexed_block(true, false)),
        ExistingBlockCompleteness::Complete
    );
    assert_eq!(
        existing_block_completeness(false, true, &indexed_block(false, true)),
        ExistingBlockCompleteness::Complete
    );
}

#[test]
fn should_report_a_missing_boundary_snapshot_as_repairable() {
    assert_eq!(
        existing_block_completeness(true, true, &indexed_block(true, false)),
        ExistingBlockCompleteness::BoundaryStateMissing
    );
}

#[test]
fn should_report_a_missing_sequence_state_even_when_the_boundary_is_missing_too() {
    assert_eq!(
        existing_block_completeness(true, true, &indexed_block(false, true)),
        ExistingBlockCompleteness::SequenceStateMissing
    );
    assert_eq!(
        existing_block_completeness(true, true, &indexed_block(false, false)),
        ExistingBlockCompleteness::SequenceStateMissing
    );
}

#[test]
fn should_match_a_request_with_the_stored_block_index_and_parent() {
    assert!(existing_block_matches_requested_topology(
        &indexed_block(true, true),
        3,
        Some([7_u8; 32]),
    ));
}

#[test]
fn should_refuse_a_request_that_names_another_block_index() {
    assert!(!existing_block_matches_requested_topology(
        &indexed_block(true, true),
        4,
        Some([7_u8; 32]),
    ));
}

#[test]
fn should_refuse_a_request_whose_parent_differs_or_is_absent() {
    assert!(!existing_block_matches_requested_topology(
        &indexed_block(true, true),
        3,
        Some([8_u8; 32]),
    ));
    assert!(!existing_block_matches_requested_topology(
        &indexed_block(true, true),
        3,
        None,
    ));
}

#[test]
fn should_retain_two_unpinned_partial_tails_per_lineage_and_evict_third_oldest() {
    use super::select_superseded_partial_tail_directories;

    let lineage = [0xAA_u8; 16];
    let make_tail = |id: u8, token_count: u32, is_pinned: bool| {
        let (block_hash, mut tracked_block) = tracked_tail_entry(
            id,
            &format!("tail_{token_count}"),
            token_count,
            lineage,
            is_pinned,
        );
        tracked_block.block_index = 1;
        tracked_block.parent_block_hash = Some([7_u8; 32]);
        tracked_block.sequence_state_file = Some(tracked_state_file("sequence.safetensors"));
        tracked_block.boundary_state_file = Some(tracked_state_file("boundary.safetensors"));
        (block_hash, tracked_block)
    };
    let tracked_blocks = vec![
        make_tail(1, 20, false),
        make_tail(2, 40, false),
        make_tail(3, 60, false),
    ];

    let superseded = select_superseded_partial_tail_directories(
        &tracked_blocks,
        1,
        Some([7_u8; 32]),
        lineage,
        true,
    );

    assert_eq!(superseded, vec![PathBuf::from("/blocks/tail_20")]);
}

fn tracked_tail_entry(
    hash_fill: u8,
    path_name: &str,
    token_count: u32,
    lineage: [u8; 16],
    is_pinned: bool,
) -> ([u8; 32], TrackedAstroSsdPromptCacheBlock) {
    (
        [hash_fill; 32],
        TrackedAstroSsdPromptCacheBlock {
            block_directory_path: PathBuf::from(format!("/blocks/{path_name}")),
            block_index: 0,
            parent_block_hash: None,
            token_count,
            is_partial_tail: true,
            lineage_anchor_digest: Some(lineage),
            is_pinned,
            sequence_state_file: None,
            boundary_state_file: None,
        },
    )
}

#[test]
fn should_isolate_disjoint_lineage_partial_tails_under_same_parent() {
    use super::select_superseded_partial_tail_directories;

    let first_lineage = [0x11_u8; 16];
    let second_lineage = [0x22_u8; 16];
    let tracked_blocks = vec![
        tracked_tail_entry(1, "first_a", 10, first_lineage, false),
        tracked_tail_entry(2, "first_b", 20, first_lineage, false),
        tracked_tail_entry(3, "second_a", 50, second_lineage, false),
    ];

    let superseded =
        select_superseded_partial_tail_directories(&tracked_blocks, 0, None, second_lineage, true);
    assert!(superseded.is_empty());
}

#[test]
fn should_never_supersede_pinned_partial_tail_on_longer_sibling_or_complete_block() {
    use super::select_superseded_partial_tail_directories;

    let lineage = [0x33_u8; 16];
    let tracked_blocks = vec![
        tracked_tail_entry(1, "pinned_tail", 12, lineage, true),
        tracked_tail_entry(2, "unpinned_tail", 30, lineage, false),
    ];

    let superseded_on_complete =
        select_superseded_partial_tail_directories(&tracked_blocks, 0, None, lineage, false);
    assert_eq!(
        superseded_on_complete,
        vec![PathBuf::from("/blocks/unpinned_tail")]
    );
}

#[test]
fn should_upgrade_existing_unpinned_block_manifest_to_pinned_on_republish() {
    use crate::astro_ssd_prompt_cache::block_manifest::AstroSsdPromptCacheBlockManifest;
    use crate::astro_ssd_prompt_cache::host_state_tensor::AstroSsdPromptCacheHostTensors;
    use crate::astro_ssd_prompt_cache::synthetic_contract_test_support::{
        fixture_sequence_tensors_for_contract, synthetic_attention_model_contract,
    };
    use crate::astro_ssd_prompt_cache::{
        AstroSsdPromptCacheBlockKey, AstroSsdPromptCacheDiskStore,
        AstroSsdPromptCacheDiskStoreConfig, AstroSsdPromptCachePublicationOutcome,
    };
    use model_primitives::performance_attribution::PerformanceAttribution;

    let temp_dir = tempfile::tempdir().expect("temp dir should create");
    let model_contract = synthetic_attention_model_contract("pin-upgrade", "v1", 8);
    let config = AstroSsdPromptCacheDiskStoreConfig::new(
        temp_dir.path().join("pin-upgrade").join("v1"),
        temp_dir.path().to_path_buf(),
        1_000_000,
    );
    let store = AstroSsdPromptCacheDiskStore::open(config, model_contract.clone()).unwrap();
    let block_key = AstroSsdPromptCacheBlockKey::for_root_block(&model_contract, &[1, 2, 3, 4])
        .expect("block key should hash");
    let sequence_tensors = fixture_sequence_tensors_for_contract(&model_contract, 4);
    let boundary_tensors = AstroSsdPromptCacheHostTensors::new();
    let mut attribution = PerformanceAttribution::disabled();

    let first_outcome = store
        .publish_host_block_with_pin_and_performance_attribution(
            &block_key,
            None,
            &sequence_tensors,
            &boundary_tensors,
            false,
            &mut attribution,
        )
        .expect("unpinned publish should succeed");
    assert_eq!(
        first_outcome,
        AstroSsdPromptCachePublicationOutcome::Published
    );
    assert!(
        !store
            .lock_tracked_files()
            .block(&block_key.block_hash())
            .unwrap()
            .is_pinned
    );
    assert!(store.holds_complete_block_with_pin(&block_key.block_hash(), false));
    assert!(!store.holds_complete_block_with_pin(&block_key.block_hash(), true));

    let second_outcome = store
        .publish_host_block_with_pin_and_performance_attribution(
            &block_key,
            None,
            &sequence_tensors,
            &boundary_tensors,
            true,
            &mut attribution,
        )
        .expect("pin upgrade republish should succeed");
    assert_eq!(
        second_outcome,
        AstroSsdPromptCachePublicationOutcome::Published
    );
    assert!(
        store
            .lock_tracked_files()
            .block(&block_key.block_hash())
            .unwrap()
            .is_pinned
    );
    assert!(store.holds_complete_block_with_pin(&block_key.block_hash(), true));

    let block_dir = store
        .lock_tracked_files()
        .block(&block_key.block_hash())
        .unwrap()
        .block_directory_path
        .clone();
    let manifest =
        AstroSsdPromptCacheBlockManifest::read_from_block_directory(&block_dir, &model_contract)
            .expect("manifest should remain valid");
    assert!(manifest.is_pinned());
}
