use std::collections::HashMap;

use super::{
    BPE_BASE_TOKEN_LIMIT, COMPACT_BPE_BASE_TOKEN_LIMIT, COMPACT_CODE_TOKEN_LIMIT,
    EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES, SHORTLIST_ROW_ALIGNMENT,
    draft_shortlist_limits_for_headroom, expand_shortlist_with_bpe_base_tokens,
    expand_shortlist_with_bpe_base_tokens_up_to, extract_vocabulary_from_tokenizer_json,
    has_ample_headroom_for_expanded_shortlist, ranked_code_token_ids,
};

fn embedded_ranked_tokens() -> Vec<String> {
    let document: serde_json::Value =
        serde_json::from_str(super::CODE_SHORTLIST_REGISTRY_JSON).expect("embedded list parses");
    document["ranked_tokens"]
        .as_array()
        .expect("ranked_tokens array")
        .iter()
        .map(|entry| entry.as_str().expect("string token").to_owned())
        .collect()
}

fn vocabulary_with_every_ranked_token() -> HashMap<String, u32> {
    let ranked_tokens = embedded_ranked_tokens();
    let token_count = ranked_tokens.len() as u32;
    ranked_tokens
        .into_iter()
        .enumerate()
        .map(|(rank, token)| (token, token_count - 1 - rank as u32))
        .collect()
}

#[test]
fn should_extract_base_and_added_tokens_from_tokenizer_json() {
    let payload = br#"{
        "model": { "vocab": { "fn": 10, "let": 11 } },
        "added_tokens": [ { "content": "<|im_end|>", "id": 248046 } ]
    }"#;
    let vocabulary = extract_vocabulary_from_tokenizer_json(payload).expect("valid tokenizer json");
    assert_eq!(vocabulary.get("fn"), Some(&10));
    assert_eq!(vocabulary.get("let"), Some(&11));
    assert_eq!(vocabulary.get("<|im_end|>"), Some(&248046));
    assert!(extract_vocabulary_from_tokenizer_json(b"not-json").is_none());
    assert!(extract_vocabulary_from_tokenizer_json(br#"{"model":{"vocab":{}}}"#).is_none());
}

#[test]
fn should_map_ranked_code_tokens_and_reject_insufficient_or_out_of_range_vocabularies() {
    let ranked_tokens = embedded_ranked_tokens();
    assert_eq!(ranked_tokens.len(), 32_768);
    assert_eq!(ranked_tokens[0], "Ċ");

    let mut vocabulary = vocabulary_with_every_ranked_token();
    let mapped = ranked_code_token_ids(&vocabulary, vocabulary.len()).expect("every token found");
    assert_eq!(mapped.len(), 32_768);
    assert_eq!(mapped[0], 32_767);
    assert_eq!(ranked_code_token_ids(&vocabulary, 1_000), None);

    for missing_token in ranked_tokens.iter().take(100) {
        vocabulary.remove(missing_token);
    }
    assert_eq!(
        ranked_code_token_ids(&vocabulary, 32_768)
            .expect("95% threshold holds")
            .len(),
        32_668
    );

    for missing_token in ranked_tokens.iter().skip(100).take(2_000) {
        vocabulary.remove(missing_token);
    }
    assert_eq!(ranked_code_token_ids(&vocabulary, 32_768), None);
}

#[test]
fn should_expand_and_align_shortlist_tokens_across_boundary_sizes() {
    let expanded = expand_shortlist_with_bpe_base_tokens_up_to(vec![70, 5, 70], 256, 60);
    assert_eq!(expanded.len(), SHORTLIST_ROW_ALIGNMENT);
    assert_eq!(expanded[0], 70);
    assert_eq!(expanded[1], 5);

    let full_vocab = BPE_BASE_TOKEN_LIMIT + 20_000;
    let default_expanded = expand_shortlist_with_bpe_base_tokens(
        vec![(BPE_BASE_TOKEN_LIMIT + 5_000) as u32],
        full_vocab,
    );
    assert_eq!(default_expanded.len() % SHORTLIST_ROW_ALIGNMENT, 0);
    assert!(default_expanded.len() >= BPE_BASE_TOKEN_LIMIT);

    assert!(expand_shortlist_with_bpe_base_tokens_up_to(vec![1, 2], 0, 64).is_empty());
    assert_eq!(
        expand_shortlist_with_bpe_base_tokens_up_to(vec![999], 32, 64).len(),
        32
    );
}

#[test]
fn should_select_compact_or_expanded_shortlist_limits_by_spare_headroom() {
    let gib = EXPANDED_SHORTLIST_SPARE_HEADROOM_BYTES;
    assert!(has_ample_headroom_for_expanded_shortlist(
        0,
        24 * gib,
        20 * gib
    ));
    assert!(has_ample_headroom_for_expanded_shortlist(
        10 * gib,
        8 * gib,
        gib
    ));
    assert!(!has_ample_headroom_for_expanded_shortlist(
        10 * gib,
        8 * gib + 1,
        gib
    ));
    assert!(!has_ample_headroom_for_expanded_shortlist(
        32 * gib,
        u64::MAX,
        gib
    ));

    assert_eq!(
        draft_shortlist_limits_for_headroom(248_320, false),
        (COMPACT_CODE_TOKEN_LIMIT, COMPACT_BPE_BASE_TOKEN_LIMIT)
    );
    assert_eq!(
        draft_shortlist_limits_for_headroom(248_320, true),
        (usize::MAX, BPE_BASE_TOKEN_LIMIT)
    );
    let (code_151k, bpe_151k) = draft_shortlist_limits_for_headroom(151_936, true);
    assert_eq!(code_151k, usize::MAX);
    assert_eq!(bpe_151k % SHORTLIST_ROW_ALIGNMENT, 0);
    assert!(bpe_151k > COMPACT_BPE_BASE_TOKEN_LIMIT && bpe_151k < BPE_BASE_TOKEN_LIMIT);
    assert_eq!(
        draft_shortlist_limits_for_headroom(100, false),
        (COMPACT_CODE_TOKEN_LIMIT, 100)
    );
}

#[test]
fn should_parse_drafter_hot_vocab_json_and_reject_invalid_or_out_of_range_ids() {
    let valid_payload = br#"{"vocab_size": 4, "token_ids": [13, 11, 13, 220, 25]}"#;
    assert_eq!(
        super::parse_hot_vocab_token_ids_json(valid_payload, 1_000),
        Some(vec![13, 11, 220, 25])
    );
    // Negative: out-of-range id, empty list, oversized (>=85%), or malformed JSON.
    assert_eq!(
        super::parse_hot_vocab_token_ids_json(valid_payload, 200),
        None
    );
    assert_eq!(
        super::parse_hot_vocab_token_ids_json(br#"{"token_ids": []}"#, 1_000),
        None
    );
    assert_eq!(
        super::parse_hot_vocab_token_ids_json(br#"{"token_ids": [0, 1, 2, 3, 4]}"#, 5),
        None
    );
    assert_eq!(
        super::parse_hot_vocab_token_ids_json(b"invalid", 1_000),
        None
    );
}
