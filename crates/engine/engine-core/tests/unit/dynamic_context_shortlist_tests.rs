//! Unit tests for `DynamicContextShortlist` covering positive insertion,
//! prompt budget caps, FIFO ring wraparound, and negative out-of-range inputs.

use std::sync::Arc;

use engine_core::speculative_decoding::dflash_drafter::dynamic_context_shortlist::{
    DynamicContextShortlist, StaticShortlistLookup,
};

#[test]
fn should_collect_latest_unlisted_prompt_tokens_in_forward_order_up_to_budget() {
    let lookup = Arc::new(StaticShortlistLookup::from_token_ids(100, &[1, 2, 3]));
    let mut shortlist = DynamicContextShortlist::with_limits(lookup, 6, 3);
    shortlist.note_prompt(&[1, 10, 2, 20, 30, 20, 40, 3]);
    assert_eq!(shortlist.dynamic_token_ids(), &[30, 20, 40]);
    assert_eq!(shortlist.generation(), 3);
}

#[test]
fn should_evict_oldest_ring_entries_in_fifo_order_and_ignore_static_or_duplicates() {
    let lookup = Arc::new(StaticShortlistLookup::from_token_ids(100, &[0, 5]));
    let mut shortlist = DynamicContextShortlist::with_limits(lookup, 3, 2);
    shortlist.note_committed_tokens(&[0, 10, 20, 5, 10, 30]);
    assert_eq!(shortlist.dynamic_token_ids(), &[10, 20, 30]);
    let generation_before = shortlist.generation();

    // Re-observing already-resident or static tokens does not advance generation.
    shortlist.note_committed_tokens(&[0, 10, 20, 30]);
    assert_eq!(shortlist.generation(), generation_before);

    // Inserting a 4th distinct unlisted token evicts 10 (slot 0), then 20 (slot 1).
    shortlist.note_committed_tokens(&[40, 50]);
    assert_eq!(shortlist.dynamic_token_ids(), &[40, 50, 30]);
    assert_eq!(shortlist.generation(), generation_before + 2);
}

#[test]
fn should_ignore_out_of_range_token_ids_and_zero_capacity_rings() {
    let lookup = Arc::new(StaticShortlistLookup::from_token_ids(50, &[1, 999]));
    let mut shortlist = DynamicContextShortlist::with_limits(Arc::clone(&lookup), 4, 4);
    shortlist.note_prompt(&[50, 51, u32::MAX, 1]);
    assert!(shortlist.dynamic_token_ids().is_empty());
    assert_eq!(shortlist.generation(), 0);

    let mut zero_ring = DynamicContextShortlist::with_limits(Arc::clone(&lookup), 0, 4);
    zero_ring.note_prompt(&[10, 20]);
    zero_ring.note_committed_tokens(&[30]);
    assert!(zero_ring.dynamic_token_ids().is_empty());
    assert_eq!(zero_ring.generation(), 0);

    // Boundary: prompt_budget == 0 with positive capacity ignores prompts but still records replies.
    let mut zero_prompt_budget = DynamicContextShortlist::with_limits(Arc::clone(&lookup), 2, 0);
    zero_prompt_budget.note_prompt(&[10, 20]);
    assert!(zero_prompt_budget.dynamic_token_ids().is_empty());
    zero_prompt_budget.note_committed_tokens(&[30]);
    assert_eq!(zero_prompt_budget.dynamic_token_ids(), &[30]);

    // Boundary: prompt_budget > capacity clamps cleanly; capacity == 1 overwrites and allows re-insertion.
    let mut single_slot = DynamicContextShortlist::with_limits(Arc::clone(&lookup), 1, 8);
    single_slot.note_prompt(&[10, 20, 30]);
    assert_eq!(single_slot.dynamic_token_ids(), &[30]);
    single_slot.note_committed_tokens(&[40]);
    assert_eq!(single_slot.dynamic_token_ids(), &[40]);
    single_slot.note_committed_tokens(&[30]);
    assert_eq!(single_slot.dynamic_token_ids(), &[30]);

    // Multi-turn: a second prompt keeps earlier reply tokens up to the remaining ring headroom.
    let mut multi_turn = DynamicContextShortlist::with_limits(lookup, 4, 2);
    multi_turn.note_committed_tokens(&[10, 20]);
    multi_turn.note_prompt(&[30, 40, 45]);
    assert_eq!(multi_turn.dynamic_token_ids(), &[10, 20, 40, 45]);
}
