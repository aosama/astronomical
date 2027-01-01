use engine_core::speculative_decoding::suffix_index::{
    IndexedSuffixMatch, SuffixIndex, SuffixIndexConfig,
};

#[test]
fn should_find_sixgram_match_even_when_common_trigram_evicts_trigram_bucket() {
    // Seed a unique 6-token signature `[100, 101, 102, 1, 2, 3]` followed by `[77, 88, 99]`,
    // then flood the `[1, 2, 3]` trigram bucket with 12 decoy occurrences (> 8 ways).
    let mut prompt = vec![100, 101, 102, 1, 2, 3, 77, 88, 99];
    for decoy_id in 0..12u32 {
        prompt.extend_from_slice(&[500 + decoy_id, 600 + decoy_id, 700 + decoy_id, 1, 2, 3, 999]);
    }
    let mut index = SuffixIndex::from_tokens(&prompt, SuffixIndexConfig::default());
    index.append(&[100, 101, 102, 1, 2, 3]);

    let proposal = index
        .propose(3)
        .expect("6-gram index should survive trigram eviction");
    assert_eq!(proposal.continuation_tokens, vec![77, 88, 99]);
    assert_eq!(proposal.match_length, 6);
}

#[test]
fn should_advance_sequentially_with_cursor_hint_across_long_verbatim_copy() {
    let prompt: Vec<u32> = (10..50).collect();
    let mut index = SuffixIndex::from_tokens(&prompt, SuffixIndexConfig::default());
    index.append(&[10, 11, 12, 13]);
    let first = index.propose(4).expect("initial suffix match");
    assert_eq!(first.continuation_tokens, vec![14, 15, 16, 17]);

    index.append(&[14, 15, 16, 17]);
    let second = index.propose(4).expect("cursor continuation match");
    assert_eq!(second.continuation_tokens, vec![18, 19, 20, 21]);
    assert_eq!(second.match_length, 8);
}

#[test]
fn should_chain_propose_after_without_mutating_committed_history() {
    let prompt = [10, 20, 30, 40, 50, 60, 70, 80];
    let mut index = SuffixIndex::from_tokens(&prompt, SuffixIndexConfig::default());
    index.append(&[99, 10]);
    let history_before = index.history().to_vec();

    let chained = index
        .propose_after(&[20, 30], 3)
        .expect("propose_after should match through speculative tail");
    assert_eq!(
        chained,
        IndexedSuffixMatch {
            continuation_tokens: vec![40, 50, 60],
            match_length: 3,
        }
    );
    assert_eq!(index.history(), history_before.as_slice());
}

#[test]
fn should_propose_only_shared_record_skeleton_in_consensus_mode() {
    // Two repeated records sharing keys `[1, 2, 3, 10, 11]` but differing on value (`50` vs `60`).
    let prompt = [1, 2, 3, 10, 11, 50, 99, 1, 2, 3, 10, 11, 60, 99];
    let config = SuffixIndexConfig {
        minimum_match_length: 3,
        maximum_match_length: 32,
        consensus_single_minimum: 8,
    };
    let mut index = SuffixIndex::from_tokens(&prompt, config);
    index.append(&[1, 2, 3]);

    let consensus = index.propose(5).expect("consensus prefix should match");
    assert_eq!(consensus.continuation_tokens, vec![10, 11]);
}

#[test]
fn should_reject_short_single_occurrence_in_consensus_mode_and_empty_inputs() {
    let config = SuffixIndexConfig {
        minimum_match_length: 3,
        maximum_match_length: 32,
        consensus_single_minimum: 8,
    };
    let mut index = SuffixIndex::from_tokens(&[1, 2, 3, 4, 5, 1, 2, 3], config);
    assert!(index.propose(3).is_none());

    let mut short = SuffixIndex::from_tokens(&[1, 2, 3], SuffixIndexConfig::default());
    assert!(short.propose(4).is_none());
    assert!(short.propose(0).is_none());
}

#[test]
fn should_grow_open_address_tables_cleanly_past_initial_slot_capacity() {
    let mut prompt = Vec::with_capacity(2_500);
    for token_id in 0..2_000u32 {
        prompt.push(token_id + 10);
    }
    let mut index = SuffixIndex::from_tokens(&prompt, SuffixIndexConfig::default());
    index.append(&[500, 501, 502, 503, 504, 505]);
    let proposal = index
        .propose(4)
        .expect("table growth must preserve earlier 6-grams");
    assert_eq!(proposal.continuation_tokens, vec![506, 507, 508, 509]);
}
