use std::collections::HashMap;

use super::{ranked_code_token_ids, ranked_code_tokens};

/// A vocabulary holding every ranked token, at ids in reverse rank order.
fn vocabulary_with_every_ranked_token() -> HashMap<String, u32> {
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    let token_count = ranked_tokens.len() as u32;
    ranked_tokens
        .into_iter()
        .enumerate()
        .map(|(rank, token)| (token, token_count - 1 - rank as u32))
        .collect()
}

#[test]
fn should_embed_32768_ranked_tokens_with_newline_first() {
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    assert_eq!(ranked_tokens.len(), 32_768);
    assert_eq!(
        ranked_tokens[0], "Ċ",
        "a newline is code's most frequent token"
    );
}

#[test]
fn should_map_every_ranked_token_in_rank_order() {
    let vocabulary = vocabulary_with_every_ranked_token();
    let token_ids =
        ranked_code_token_ids(&vocabulary, vocabulary.len()).expect("every token is found");
    assert_eq!(token_ids.len(), 32_768);
    assert_eq!(token_ids[0], 32_767);
    assert_eq!(token_ids[32_767], 0);
}

#[test]
fn should_keep_the_whole_output_head_for_a_vocabulary_lacking_the_list() {
    let mut vocabulary = vocabulary_with_every_ranked_token();
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    for token in ranked_tokens.iter().take(2_000) {
        vocabulary.remove(token);
    }
    assert_eq!(ranked_code_token_ids(&vocabulary, 32_768), None);
}

#[test]
fn should_pass_over_a_few_missing_tokens() {
    let mut vocabulary = vocabulary_with_every_ranked_token();
    let ranked_tokens = ranked_code_tokens().expect("the embedded list parses");
    for token in ranked_tokens.iter().take(100) {
        vocabulary.remove(token);
    }
    let token_ids = ranked_code_token_ids(&vocabulary, 32_768).expect("most tokens are found");
    assert_eq!(token_ids.len(), 32_668);
}

#[test]
fn should_refuse_an_id_beyond_the_output_head() {
    let vocabulary = vocabulary_with_every_ranked_token();
    assert_eq!(ranked_code_token_ids(&vocabulary, 1_000), None);
}

#[test]
fn should_expand_shortlist_with_bpe_base_tokens_aligned_to_64_without_duplicates() {
    let expanded = super::expand_shortlist_with_bpe_base_tokens(vec![50_000, 10, 20_000], 60_000);
    assert_eq!(expanded.len() % 64, 0);
    assert!(expanded.len() >= 16_384);
    assert_eq!(expanded[0], 50_000);
    assert_eq!(expanded[1], 10);
    assert_eq!(expanded[2], 20_000);
    let unique: std::collections::HashSet<u32> = expanded.iter().copied().collect();
    assert_eq!(unique.len(), expanded.len());
    for base_id in 0_u32..16_384 {
        assert!(unique.contains(&base_id));
    }

    // Boundary: vocabulary smaller than BPE_BASE_TOKEN_LIMIT and not a multiple of 64.
    let small_vocab = super::expand_shortlist_with_bpe_base_tokens(vec![5, 1], 100);
    assert_eq!(small_vocab.len(), 100);
    // Boundary: zero-row vocabulary and empty input.
    assert!(super::expand_shortlist_with_bpe_base_tokens(Vec::new(), 0).is_empty());
    let from_empty = super::expand_shortlist_with_bpe_base_tokens(Vec::new(), 20_000);
    assert_eq!(from_empty.len(), 16_384);
    // Boundary: already aligned input containing all base tokens stays unchanged.
    let already_aligned: Vec<u32> = (0_u32..16_384).collect();
    assert_eq!(
        super::expand_shortlist_with_bpe_base_tokens(already_aligned.clone(), 20_000),
        already_aligned
    );
}
