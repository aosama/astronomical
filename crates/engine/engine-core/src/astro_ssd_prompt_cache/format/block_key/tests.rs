use super::AstroSsdPromptCacheBlockKey;
use crate::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use crate::astro_ssd_prompt_cache::model_contract::AstroSsdPromptCacheModelContract;
use crate::astro_ssd_prompt_cache::synthetic_contract_test_support::synthetic_attention_model_contract;

#[test]
fn should_chain_blocks_under_the_resolved_storage_contract() {
    let astro_ssd_prompt_cache_model_contract = synthetic_model_contract("model", "revision", 8);
    let parent_block_tokens = vec![10_u32; 8];
    let parent_astro_ssd_prompt_cache_block_key = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &parent_block_tokens,
    )
    .expect("the parent block should hash");
    let child_astro_ssd_prompt_cache_block_key = parent_astro_ssd_prompt_cache_block_key
        .for_child_block(&[20_u32; 8])
        .expect("the child block should hash");

    assert_eq!(parent_astro_ssd_prompt_cache_block_key.block_index(), 0);
    assert_eq!(child_astro_ssd_prompt_cache_block_key.block_index(), 1);
    assert_eq!(
        child_astro_ssd_prompt_cache_block_key.block_token_count(),
        8
    );
    assert_ne!(
        parent_astro_ssd_prompt_cache_block_key.block_hash(),
        child_astro_ssd_prompt_cache_block_key.block_hash()
    );
}

#[test]
fn should_reject_tokens_above_the_contract_derived_block_size() {
    let astro_ssd_prompt_cache_model_contract = synthetic_model_contract("model", "revision", 4);

    let oversized_block = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &[1_u32; 5],
    );

    assert!(oversized_block.is_err());
}

#[test]
fn should_isolate_identical_tokens_across_model_layouts_and_policies() {
    let first_model_contract = synthetic_model_contract("model", "revision", 4);
    let second_model_contract = synthetic_model_contract("model", "revision", 8);
    let block_tokens = [1_u32, 2, 3, 4];

    let first_block_key =
        AstroSsdPromptCacheBlockKey::for_root_block(&first_model_contract, &block_tokens)
            .expect("the first block should hash");
    let second_block_key =
        AstroSsdPromptCacheBlockKey::for_root_block(&second_model_contract, &block_tokens)
            .expect("the second block should hash");

    assert_ne!(first_block_key.block_hash(), second_block_key.block_hash());
}

#[test]
fn should_bind_causal_inputs_at_the_block_where_they_enter_the_prompt() {
    let astro_ssd_prompt_cache_model_contract = synthetic_model_contract("model", "revision", 8);
    let root_block_tokens = [1_u32, 2, 3, 4];
    let visual_block_tokens = [5_u32, 6, 7, 8];
    let first_visual_input = AstroSsdPromptCacheBlockCausalInput::from_canonical_bytes(&[1]);
    let second_visual_input = AstroSsdPromptCacheBlockCausalInput::from_canonical_bytes(&[2]);

    let root_block_key = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &root_block_tokens,
    )
    .expect("the root block should hash");
    let first_visual_block_key = root_block_key
        .for_child_block_with_causal_input(&visual_block_tokens, &first_visual_input)
        .expect("the first visual child should hash");
    let second_visual_block_key = root_block_key
        .for_child_block_with_causal_input(&visual_block_tokens, &second_visual_input)
        .expect("the second visual child should hash");
    let first_descendant_block_key = first_visual_block_key
        .for_child_block(&[9_u32, 10, 11, 12])
        .expect("the first descendant should hash");
    let second_descendant_block_key = second_visual_block_key
        .for_child_block(&[9_u32, 10, 11, 12])
        .expect("the second descendant should hash");

    assert_ne!(
        first_visual_block_key.block_hash(),
        second_visual_block_key.block_hash()
    );
    assert_ne!(
        first_descendant_block_key.block_hash(),
        second_descendant_block_key.block_hash()
    );
}

#[test]
fn should_keep_text_only_identity_when_the_causal_input_is_empty() {
    let astro_ssd_prompt_cache_model_contract = synthetic_model_contract("model", "revision", 8);
    let block_tokens = [1_u32, 2, 3, 4];

    let ordinary_block_key = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &block_tokens,
    )
    .expect("the ordinary block should hash");
    let explicit_empty_block_key = AstroSsdPromptCacheBlockKey::for_root_block_with_causal_input(
        &astro_ssd_prompt_cache_model_contract,
        &block_tokens,
        &AstroSsdPromptCacheBlockCausalInput::empty(),
    )
    .expect("the explicitly empty block should hash");

    assert_eq!(ordinary_block_key, explicit_empty_block_key);
}

#[test]
fn should_share_lineage_anchor_digest_across_monotonically_growing_tails_sharing_first_32_tokens() {
    let astro_ssd_prompt_cache_model_contract = synthetic_model_contract("model", "revision", 64);
    let shorter_tail_tokens: Vec<u32> = (1..=40).collect();
    let longer_tail_tokens: Vec<u32> = (1..=56).collect();

    let shorter_tail_key = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &shorter_tail_tokens,
    )
    .expect("the shorter tail should hash");
    let longer_tail_key = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &longer_tail_tokens,
    )
    .expect("the longer tail should hash");

    assert_ne!(shorter_tail_key.block_hash(), longer_tail_key.block_hash());
    assert_eq!(
        shorter_tail_key.lineage_anchor_digest(),
        longer_tail_key.lineage_anchor_digest()
    );
    assert!(shorter_tail_key.is_partial_tail());
    assert!(longer_tail_key.is_partial_tail());
}

#[test]
fn should_separate_lineage_anchor_digest_when_first_32_tokens_or_parent_differ() {
    let astro_ssd_prompt_cache_model_contract = synthetic_model_contract("model", "revision", 64);
    let first_branch_tokens: Vec<u32> = (1..=40).collect();
    let mut second_branch_tokens = first_branch_tokens.clone();
    second_branch_tokens[10] = 999;

    let first_root_tail = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &first_branch_tokens,
    )
    .expect("first root tail should hash");
    let second_root_tail = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &second_branch_tokens,
    )
    .expect("second root tail should hash");
    assert_ne!(
        first_root_tail.lineage_anchor_digest(),
        second_root_tail.lineage_anchor_digest()
    );

    let full_block_tokens: Vec<u32> = (100..164).collect();
    let parent_block_key = AstroSsdPromptCacheBlockKey::for_root_block(
        &astro_ssd_prompt_cache_model_contract,
        &full_block_tokens,
    )
    .expect("parent full block should hash");
    assert!(!parent_block_key.is_partial_tail());
    let child_tail = parent_block_key
        .for_child_block(&first_branch_tokens)
        .expect("child tail should hash");
    assert_ne!(
        first_root_tail.lineage_anchor_digest(),
        child_tail.lineage_anchor_digest()
    );
}

fn synthetic_model_contract(
    model_id: &str,
    model_revision: &str,
    attention_capacity_growth_tokens: usize,
) -> AstroSsdPromptCacheModelContract {
    synthetic_attention_model_contract(model_id, model_revision, attention_capacity_growth_tokens)
}
