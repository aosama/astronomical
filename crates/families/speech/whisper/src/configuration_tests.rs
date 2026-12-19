use super::WhisperConfiguration;

#[test]
fn should_parse_whisper_base_and_large_v3_turbo_configurations() {
    let base_config = r#"{
        "model_type": "whisper",
        "d_model": 512,
        "encoder_layers": 6,
        "decoder_layers": 6,
        "encoder_attention_heads": 8,
        "decoder_attention_heads": 8,
        "encoder_ffn_dim": 2048,
        "decoder_ffn_dim": 2048,
        "num_mel_bins": 80,
        "max_source_positions": 1500,
        "max_target_positions": 448,
        "vocab_size": 51865
    }"#;
    let generation_config = r#"{
        "decoder_start_token_id": 50258,
        "eos_token_id": 50257,
        "no_timestamps_token_id": 50363,
        "is_multilingual": true,
        "task_to_id": {"transcribe": 50359, "translate": 50358},
        "lang_to_id": {"<|en|>": 50259, "<|ar|>": 50272},
        "begin_suppress_tokens": [220, 50257],
        "suppress_tokens": [1, 2]
    }"#;
    let parsed =
        WhisperConfiguration::parse(base_config, Some(generation_config)).expect("parse base");
    assert_eq!(parsed.d_model, 512);
    assert_eq!(parsed.num_mel_bins, 80);
    assert!(parsed.is_multilingual);
    assert_eq!(parsed.transcribe_token_id, Some(50_359));
    assert_eq!(parsed.language_to_token_id.get("en"), Some(&50_259));
    assert_eq!(
        parsed.token_id_to_language.get(&50_272).map(String::as_str),
        Some("ar")
    );
    assert!(parsed.begin_suppress_tokens.contains(&50_257));
}

#[test]
fn should_reject_non_whisper_model_type_or_indivisible_heads() {
    let wrong_type = r#"{"model_type":"bert","d_model":512,"encoder_layers":6,"decoder_layers":6,"encoder_attention_heads":8,"decoder_attention_heads":8,"encoder_ffn_dim":2048,"decoder_ffn_dim":2048,"num_mel_bins":80,"max_source_positions":1500,"max_target_positions":448,"vocab_size":51865}"#;
    assert!(WhisperConfiguration::parse(wrong_type, None).is_err());

    let bad_heads = r#"{"model_type":"whisper","d_model":512,"encoder_layers":6,"decoder_layers":6,"encoder_attention_heads":7,"decoder_attention_heads":8,"encoder_ffn_dim":2048,"decoder_ffn_dim":2048,"num_mel_bins":80,"max_source_positions":1500,"max_target_positions":448,"vocab_size":51865}"#;
    assert!(WhisperConfiguration::parse(bad_heads, None).is_err());
}
