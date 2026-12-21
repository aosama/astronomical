use crate::{AstroSsdPromptCacheBlockKey, AstroSsdPromptCachePrefixLookup};

use super::lookup_fixtures::{
    astro_ssd_prompt_cache_block_keys_for_prompt, astro_ssd_prompt_cache_block_token_count,
    astro_ssd_prompt_cache_model_contract_ref, lookup_prompt_with_partial_tail_recovery,
    lookup_prompt_with_stored_blocks, prompt_tokens_with_complete_blocks_and_trailing_tokens,
};

#[test]
fn should_restore_a_partial_tail_block_on_top_of_a_matched_chain_tip() {
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 100);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 2);
    let chain_tip_block_hash = block_keys[1].block_hash();
    let tail_block_key = chain_tip_block_key(&block_keys[1], &prompt_tokens, 99);

    let mut stored_block_keys = block_keys.clone();
    stored_block_keys.push(tail_block_key.clone());

    let lookup_result = lookup_prompt_with_partial_tail_recovery(
        &prompt_tokens,
        &stored_block_keys,
        |block_hash| {
            *block_hash == chain_tip_block_hash || *block_hash == tail_block_key.block_hash()
        },
    );

    assert_eq!(
        lookup_result.restored_token_count(),
        astro_ssd_prompt_cache_block_token_count() * 2 + 99
    );
    assert_eq!(lookup_result.remaining_tokens().len(), 1);
    assert_eq!(
        lookup_result
            .last_restored_astro_ssd_prompt_cache_block_key()
            .expect("the chain tip should remain the capture parent")
            .block_hash(),
        chain_tip_block_hash
    );
    let restored_tail_block_key = lookup_result
        .restored_partial_tail_block_key()
        .expect("the stored tail should restore");
    assert_eq!(
        restored_tail_block_key.block_hash(),
        tail_block_key.block_hash()
    );
    assert_eq!(restored_tail_block_key.token_count(), 99);
    assert_eq!(
        lookup_result
            .diagnostics()
            .restored_partial_tail_block_token_count(),
        Some(99)
    );
}

#[test]
fn should_prefer_the_longest_stored_tail_under_one_parent() {
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 100);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 2);
    let chain_tip_block_hash = block_keys[1].block_hash();
    let longest_tail_block_key = chain_tip_block_key(&block_keys[1], &prompt_tokens, 99);
    let shorter_tail_block_key = chain_tip_block_key(&block_keys[1], &prompt_tokens, 50);

    let mut stored_block_keys = block_keys.clone();
    stored_block_keys.push(longest_tail_block_key.clone());
    stored_block_keys.push(shorter_tail_block_key.clone());

    let lookup_result = lookup_prompt_with_partial_tail_recovery(
        &prompt_tokens,
        &stored_block_keys,
        |block_hash| {
            *block_hash == chain_tip_block_hash
                || *block_hash == longest_tail_block_key.block_hash()
                || *block_hash == shorter_tail_block_key.block_hash()
        },
    );

    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect("the longest stored tail should win")
            .token_count(),
        99
    );
}

#[test]
fn should_skip_the_tail_probe_when_no_tail_files_exist() {
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 100);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 2);
    let chain_tip_block_hash = block_keys[1].block_hash();

    let lookup_result =
        lookup_prompt_with_partial_tail_recovery(&prompt_tokens, &block_keys, |block_hash| {
            *block_hash == chain_tip_block_hash
        });

    assert_eq!(
        lookup_result.restored_token_count(),
        astro_ssd_prompt_cache_block_token_count() * 2
    );
    assert_eq!(lookup_result.remaining_tokens().len(), 100);
    assert!(lookup_result.restored_partial_tail_block_key().is_none());
    assert_eq!(
        lookup_result
            .diagnostics()
            .restored_partial_tail_block_token_count(),
        None
    );
}

#[test]
fn should_restore_a_root_tail_for_a_prompt_shorter_than_one_block() {
    let prompt_token_count = astro_ssd_prompt_cache_block_token_count() / 2;
    let prompt_tokens: Vec<u32> = (0..prompt_token_count as u32).collect();
    let tail_block_key = AstroSsdPromptCacheBlockKey::for_root_block(
        astro_ssd_prompt_cache_model_contract_ref(),
        &prompt_tokens[..prompt_token_count - 1],
    )
    .expect("the root tail should hash");

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &prompt_tokens,
            &[],
            |block_hash| *block_hash == tail_block_key.block_hash(),
            |block_hash| *block_hash == tail_block_key.block_hash(),
        );

    assert_eq!(lookup_result.restored_token_count(), prompt_token_count - 1);
    assert_eq!(lookup_result.remaining_tokens().len(), 1);
    assert!(
        lookup_result
            .last_restored_astro_ssd_prompt_cache_block_key()
            .is_none()
    );
    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect("the root tail should restore")
            .token_count(),
        prompt_token_count - 1
    );
}

#[test]
fn should_not_probe_a_tail_when_the_newest_snapshot_sits_below_the_chain_tip() {
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 100);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 2);
    let first_block_hash = block_keys[0].block_hash();

    let lookup_result =
        lookup_prompt_with_partial_tail_recovery(&prompt_tokens, &block_keys, |block_hash| {
            *block_hash == first_block_hash
        });

    assert_eq!(
        lookup_result.restored_token_count(),
        astro_ssd_prompt_cache_block_token_count()
    );
    assert!(lookup_result.restored_partial_tail_block_key().is_none());
}

#[test]
fn should_not_probe_a_tail_when_the_suffix_beyond_the_astro_ssd_prompt_cache_still_holds_complete_blocks()
 {
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 0);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 1);
    let first_block_hash = block_keys[0].block_hash();

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &prompt_tokens,
            &[],
            |_block_hash| true,
            |block_hash| *block_hash == first_block_hash,
        );

    assert_eq!(
        lookup_result.restored_token_count(),
        astro_ssd_prompt_cache_block_token_count()
    );
    assert!(lookup_result.restored_partial_tail_block_key().is_none());
}

#[test]
fn should_keep_existing_lookup_constructors_tail_blind() {
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 100);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 2);
    let chain_tip_block_hash = block_keys[1].block_hash();
    let tail_block_key = chain_tip_block_key(&block_keys[1], &prompt_tokens, 99);

    let mut stored_block_keys = block_keys.clone();
    stored_block_keys.push(tail_block_key.clone());

    let lookup_result =
        lookup_prompt_with_stored_blocks(&prompt_tokens, &stored_block_keys, |block_hash| {
            *block_hash == chain_tip_block_hash || *block_hash == tail_block_key.block_hash()
        });

    assert_eq!(
        lookup_result.restored_token_count(),
        astro_ssd_prompt_cache_block_token_count() * 2
    );
    assert!(lookup_result.restored_partial_tail_block_key().is_none());
}

#[test]
fn should_restore_root_partial_tail_when_next_turn_crosses_block_boundary() {
    let block_size = astro_ssd_prompt_cache_block_token_count();
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(1, 50);
    let root_tail_token_count = block_size - 20;
    let root_tail_key = AstroSsdPromptCacheBlockKey::for_root_block(
        astro_ssd_prompt_cache_model_contract_ref(),
        &prompt_tokens[..root_tail_token_count],
    )
    .expect("root tail should hash");

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &prompt_tokens,
            &[],
            |block_hash| *block_hash == root_tail_key.block_hash(),
            |block_hash| *block_hash == root_tail_key.block_hash(),
        );

    assert_eq!(lookup_result.restored_token_count(), root_tail_token_count);
    assert_eq!(
        lookup_result.remaining_tokens().len(),
        prompt_tokens.len() - root_tail_token_count
    );
    assert!(
        lookup_result
            .last_restored_astro_ssd_prompt_cache_block_key()
            .is_none()
    );
    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect("crossing block boundary must still restore root partial tail")
            .block_hash(),
        root_tail_key.block_hash()
    );
}

#[test]
fn should_restore_non_root_partial_tail_when_next_turn_crosses_block_boundary() {
    let block_size = astro_ssd_prompt_cache_block_token_count();
    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 50);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 1);
    let block_0_hash = block_keys[0].block_hash();
    let tail_token_count = block_size - 16;
    let block_1_tail_key = block_keys[0]
        .for_child_block(&prompt_tokens[block_size..block_size + tail_token_count])
        .expect("block 1 tail should hash");

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &prompt_tokens,
            &[],
            |block_hash| {
                *block_hash == block_0_hash || *block_hash == block_1_tail_key.block_hash()
            },
            |block_hash| {
                *block_hash == block_0_hash || *block_hash == block_1_tail_key.block_hash()
            },
        );

    assert_eq!(
        lookup_result.restored_token_count(),
        block_size + tail_token_count
    );
    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect("crossing block 1 boundary must still restore block 1 tail")
            .block_hash(),
        block_1_tail_key.block_hash()
    );
}

#[test]
fn should_probe_only_indexed_partial_tail_token_counts_in_o1_candidate_checks() {
    use std::cell::Cell;

    let prompt_tokens = prompt_tokens_with_complete_blocks_and_trailing_tokens(2, 100);
    let block_keys = astro_ssd_prompt_cache_block_keys_for_prompt(&prompt_tokens, 2);
    let chain_tip_hash = block_keys[1].block_hash();
    let backup_tail_key = chain_tip_block_key(&block_keys[1], &prompt_tokens, 40);
    let primary_tail_key = chain_tip_block_key(&block_keys[1], &prompt_tokens, 90);
    let probe_count = Cell::new(0_usize);

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_indexed_partial_tail_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &prompt_tokens,
            &[],
            |parent_block_hash, block_index, max_tail_tokens| {
                assert_eq!(parent_block_hash, Some(chain_tip_hash));
                assert_eq!(block_index, 2);
                assert_eq!(max_tail_tokens, 99);
                vec![90, 40]
            },
            |block_hash| {
                if block_keys
                    .iter()
                    .any(|block_key| block_key.block_hash() == *block_hash)
                {
                    return true;
                }
                probe_count.set(probe_count.get() + 1);
                *block_hash == primary_tail_key.block_hash()
                    || *block_hash == backup_tail_key.block_hash()
            },
            |block_hash| {
                *block_hash == chain_tip_hash
                    || *block_hash == primary_tail_key.block_hash()
                    || *block_hash == backup_tail_key.block_hash()
            },
        );

    assert_eq!(probe_count.get(), 1);
    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect("indexed primary tail should hit")
            .token_count(),
        90
    );
}

fn chain_tip_block_key(
    chain_tip_block_key: &AstroSsdPromptCacheBlockKey,
    prompt_tokens: &[u32],
    tail_token_count: usize,
) -> AstroSsdPromptCacheBlockKey {
    let tail_start = prompt_tokens.len() - 100;
    chain_tip_block_key
        .for_child_block(&prompt_tokens[tail_start..tail_start + tail_token_count])
        .expect("the tail block key should hash")
}

#[test]
fn should_restore_a_partial_tail_when_a_later_causal_span_is_appended_in_the_same_block() {
    use crate::astro_ssd_prompt_cache::block_causal_input::{
        AstroSsdPromptCacheBlockCausalInput, AstroSsdPromptCacheBlockCausalSpan,
    };

    let domain = b"test-visual-block-v1";
    let turn_1_tokens: Vec<u32> = (0..120_u32).collect();
    let turn_2_tokens: Vec<u32> = (0..180_u32).collect();
    let first_span = AstroSsdPromptCacheBlockCausalSpan {
        source_digest: [1_u8; 32],
        block_token_offset: 40,
        source_item_start: 0,
        item_count: 16,
    };
    let second_span = AstroSsdPromptCacheBlockCausalSpan {
        source_digest: [2_u8; 32],
        block_token_offset: 130,
        source_item_start: 0,
        item_count: 16,
    };
    let turn_1_causal_input = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        domain,
        vec![first_span.clone()],
    );
    let turn_2_causal_input = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        domain,
        vec![first_span, second_span],
    );
    let stored_tail_key = AstroSsdPromptCacheBlockKey::for_root_block_with_causal_input(
        astro_ssd_prompt_cache_model_contract_ref(),
        &turn_1_tokens[..119],
        &turn_1_causal_input,
    )
    .expect("turn 1 root tail should hash");

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &turn_2_tokens,
            &[turn_2_causal_input],
            |block_hash| *block_hash == stored_tail_key.block_hash(),
            |block_hash| *block_hash == stored_tail_key.block_hash(),
        );

    assert_eq!(lookup_result.restored_token_count(), 119);
    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect(
                "turn 2 should restore turn 1's partial tail despite a new span later in block 0"
            )
            .block_hash(),
        stored_tail_key.block_hash()
    );
}

#[test]
fn should_restore_a_text_only_partial_tail_when_a_later_turn_adds_the_first_causal_span() {
    use crate::astro_ssd_prompt_cache::block_causal_input::{
        AstroSsdPromptCacheBlockCausalInput, AstroSsdPromptCacheBlockCausalSpan,
    };

    let turn_1_tokens: Vec<u32> = (0..120_u32).collect();
    let turn_2_tokens: Vec<u32> = (0..180_u32).collect();
    let stored_text_tail_key = AstroSsdPromptCacheBlockKey::for_root_block(
        astro_ssd_prompt_cache_model_contract_ref(),
        &turn_1_tokens[..119],
    )
    .expect("turn 1 text tail should hash");
    let turn_2_causal_input = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        b"test-visual-block-v1",
        vec![AstroSsdPromptCacheBlockCausalSpan {
            source_digest: [9_u8; 32],
            block_token_offset: 130,
            source_item_start: 0,
            item_count: 16,
        }],
    );

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &turn_2_tokens,
            &[turn_2_causal_input],
            |block_hash| *block_hash == stored_text_tail_key.block_hash(),
            |block_hash| *block_hash == stored_text_tail_key.block_hash(),
        );

    assert_eq!(lookup_result.restored_token_count(), 119);
    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect("text-only partial tail must restore when an image arrives after it")
            .block_hash(),
        stored_text_tail_key.block_hash()
    );
}

#[test]
fn should_not_restore_a_partial_tail_when_an_earlier_causal_span_in_the_prefix_changes() {
    use crate::astro_ssd_prompt_cache::block_causal_input::{
        AstroSsdPromptCacheBlockCausalInput, AstroSsdPromptCacheBlockCausalSpan,
    };

    let domain = b"test-visual-block-v1";
    let turn_1_tokens: Vec<u32> = (0..120_u32).collect();
    let turn_2_tokens: Vec<u32> = (0..180_u32).collect();
    let stored_causal_input = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        domain,
        vec![AstroSsdPromptCacheBlockCausalSpan {
            source_digest: [1_u8; 32],
            block_token_offset: 40,
            source_item_start: 0,
            item_count: 16,
        }],
    );
    let stored_tail_key = AstroSsdPromptCacheBlockKey::for_root_block_with_causal_input(
        astro_ssd_prompt_cache_model_contract_ref(),
        &turn_1_tokens[..119],
        &stored_causal_input,
    )
    .expect("stored tail should hash");
    let modified_causal_input = AstroSsdPromptCacheBlockCausalInput::from_positioned_spans(
        domain,
        vec![
            AstroSsdPromptCacheBlockCausalSpan {
                source_digest: [99_u8; 32],
                block_token_offset: 40,
                source_item_start: 0,
                item_count: 16,
            },
            AstroSsdPromptCacheBlockCausalSpan {
                source_digest: [2_u8; 32],
                block_token_offset: 130,
                source_item_start: 0,
                item_count: 16,
            },
        ],
    );

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_partial_tail_block_recovery(
            astro_ssd_prompt_cache_model_contract_ref(),
            &turn_2_tokens,
            &[modified_causal_input],
            |block_hash| *block_hash == stored_tail_key.block_hash(),
            |block_hash| *block_hash == stored_tail_key.block_hash(),
        );

    assert_eq!(lookup_result.restored_token_count(), 0);
    assert!(lookup_result.restored_partial_tail_block_key().is_none());
}

#[test]
fn should_restore_partial_tail_without_boundary_snapshot_for_attention_only_models() {
    use crate::astro_ssd_prompt_cache::synthetic_contract_test_support::synthetic_attention_model_contract;

    let attention_only_contract = synthetic_attention_model_contract("attn-only", "rev-1", 4);
    assert!(!attention_only_contract.has_boundary_state());
    let block_tokens = attention_only_contract.block_token_count();
    let prompt_tokens: Vec<u32> = (0..(block_tokens + 3) as u32).collect();
    let block_0_key = AstroSsdPromptCacheBlockKey::for_root_block(
        &attention_only_contract,
        &prompt_tokens[..block_tokens],
    )
    .expect("root block key should hash");
    let tail_key = block_0_key
        .for_child_block(&prompt_tokens[block_tokens..block_tokens + 2])
        .expect("partial tail key should hash");

    let lookup_result =
        AstroSsdPromptCachePrefixLookup::for_prompt_with_indexed_partial_tail_recovery(
            &attention_only_contract,
            &prompt_tokens,
            &[],
            |_parent, _block_index, _max| vec![2],
            |block_hash| {
                *block_hash == block_0_key.block_hash() || *block_hash == tail_key.block_hash()
            },
            |_block_hash| false,
        );

    assert_eq!(lookup_result.restored_token_count(), block_tokens + 2);
    assert_eq!(
        lookup_result
            .restored_partial_tail_block_key()
            .expect("attention-only model must restore partial tail without boundary snapshot")
            .block_hash(),
        tail_key.block_hash()
    );
}
