use super::{BoundedQwenTokenizer, word_level_fixture_tokenizer_bytes};

#[test]
fn should_load_required_special_tokens_and_encode_words_without_added_markers() {
    let fixture_bytes =
        word_level_fixture_tokenizer_bytes(&["<|im_start|>", "<|im_end|>"], &["to", "be"], 10);

    let (tokenizer, resolved_ids) = BoundedQwenTokenizer::from_json_bytes_with_required_tokens(
        &fixture_bytes,
        "Clef",
        ["<|im_start|>", "<|im_end|>"],
    )
    .expect("fixture tokenizer should load");

    assert_eq!(resolved_ids, [1, 2]);
    assert_eq!(
        tokenizer
            .encode_without_special_tokens("<|im_start|> to be <|im_end|>")
            .expect("text should encode"),
        vec![1, 10, 11, 2]
    );
    assert!(
        tokenizer
            .encode_without_special_tokens("")
            .expect("empty string should encode")
            .is_empty()
    );
}

#[test]
fn should_refuse_missing_file_invalid_json_and_missing_required_tokens() {
    let empty_directory = tempfile::tempdir().expect("tempdir should create");
    let missing_error = BoundedQwenTokenizer::read_with_required_tokens(
        empty_directory.path(),
        "Kev",
        ["<|fim_suffix|>"],
    )
    .err()
    .expect("missing tokenizer.json must fail");
    assert!(
        missing_error
            .to_string()
            .contains("tokenizer.json is missing")
    );

    let invalid_json_error = BoundedQwenTokenizer::from_json_bytes_with_required_tokens(
        b"not json",
        "Clef",
        ["<|im_start|>"],
    )
    .err()
    .expect("invalid JSON must fail");
    assert!(
        invalid_json_error
            .to_string()
            .contains("Clef's tokenizer cannot be used")
    );

    let fixture_without_token = word_level_fixture_tokenizer_bytes(&["<|im_start|>"], &["to"], 10);
    let missing_token_error = BoundedQwenTokenizer::from_json_bytes_with_required_tokens(
        &fixture_without_token,
        "Clef",
        ["<|im_start|>", "<|im_end|>"],
    )
    .err()
    .expect("missing special token must fail");
    assert!(missing_token_error.to_string().contains("<|im_end|>"));
}

#[test]
fn should_read_valid_tokenizer_file_and_enforce_exact_byte_size_ceiling() {
    let model_directory = tempfile::tempdir().expect("tempdir should create");
    let fixture_bytes = word_level_fixture_tokenizer_bytes(&["<|fim_prefix|>"], &["yes"], 20);
    let exact_byte_count = fixture_bytes.len() as u64;
    std::fs::write(model_directory.path().join("tokenizer.json"), fixture_bytes)
        .expect("tokenizer.json should write");

    let (tokenizer, special_ids) = BoundedQwenTokenizer::read_with_required_tokens_and_byte_limit(
        model_directory.path(),
        "Kev",
        ["<|fim_prefix|>"],
        exact_byte_count,
    )
    .expect("tokenizer at exact byte ceiling should load");
    assert_eq!(special_ids, [1]);
    assert_eq!(
        tokenizer.encode_without_special_tokens("yes").unwrap(),
        vec![20]
    );

    let oversize_error = BoundedQwenTokenizer::read_with_required_tokens_and_byte_limit(
        model_directory.path(),
        "Kev",
        ["<|fim_prefix|>"],
        exact_byte_count - 1,
    )
    .err()
    .expect("tokenizer one byte over ceiling must fail");
    assert!(
        oversize_error
            .to_string()
            .contains("tokenizer.json is too large")
    );
}
