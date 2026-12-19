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

#[test]
fn should_populate_v3_turbo_and_english_only_fallbacks_without_generation_config() {
    let turbo_config = r#"{
        "model_type": "whisper", "d_model": 1280,
        "encoder_layers": 32, "decoder_layers": 4,
        "encoder_attention_heads": 20, "decoder_attention_heads": 20,
        "encoder_ffn_dim": 5120, "decoder_ffn_dim": 5120,
        "num_mel_bins": 128, "max_source_positions": 1500,
        "max_target_positions": 448, "vocab_size": 51866
    }"#;
    let turbo = WhisperConfiguration::parse(turbo_config, None).expect("parse v3 turbo");
    assert!(turbo.is_multilingual);
    assert_eq!(turbo.num_mel_bins, 128);
    assert_eq!(turbo.decoder_layers, 4);
    assert_eq!(turbo.decoder_start_token_id, 50_258);
    assert_eq!(turbo.eos_token_id, 50_257);
    assert_eq!(turbo.transcribe_token_id, Some(50_360));
    assert_eq!(turbo.no_timestamps_token_id, 50_364);
    assert_eq!(turbo.language_to_token_id.get("en"), Some(&50_259));
    assert_eq!(turbo.language_to_token_id.get("ar"), Some(&50_272));
    assert_eq!(turbo.language_to_token_id.get("yue"), Some(&50_358));

    // Edge: English-only checkpoint (`vocab_size == 51864`) without generation_config.json.
    let english_only_config = r#"{
        "model_type": "whisper", "d_model": 512,
        "encoder_layers": 6, "decoder_layers": 6,
        "encoder_attention_heads": 8, "decoder_attention_heads": 8,
        "encoder_ffn_dim": 2048, "decoder_ffn_dim": 2048,
        "num_mel_bins": 80, "max_source_positions": 1500,
        "max_target_positions": 448, "vocab_size": 51864
    }"#;
    let english_only =
        WhisperConfiguration::parse(english_only_config, None).expect("parse english-only");
    assert!(!english_only.is_multilingual);
    assert_eq!(english_only.eos_token_id, 50_256);
    assert_eq!(english_only.decoder_start_token_id, 50_257);
    assert_eq!(english_only.no_timestamps_token_id, 50_362);
    assert_eq!(english_only.transcribe_token_id, None);
    assert_eq!(
        english_only
            .resolve_requested_language(Some("en-US"))
            .expect("accept en-US on english-only"),
        Some("en".to_owned())
    );
    assert!(english_only.resolve_requested_language(Some("ar")).is_err());

    // Edge: explicit JSON `null` in generation_config.json falls back to config.json.
    let config_with_tokens = r#"{
        "model_type": "whisper", "d_model": 512,
        "encoder_layers": 6, "decoder_layers": 6,
        "encoder_attention_heads": 8, "decoder_attention_heads": 8,
        "encoder_ffn_dim": 2048, "decoder_ffn_dim": 2048,
        "num_mel_bins": 80, "max_source_positions": 1500,
        "max_target_positions": 448, "vocab_size": 51865,
        "eos_token_id": 50257, "suppress_tokens": [1, 2]
    }"#;
    let generation_with_nulls = r#"{"eos_token_id": null, "suppress_tokens": null}"#;
    let parsed_with_nulls =
        WhisperConfiguration::parse(config_with_tokens, Some(generation_with_nulls))
            .expect("null fields in generation_config.json should fall back to config.json");
    assert_eq!(parsed_with_nulls.eos_token_id, 50_257);
    assert!(parsed_with_nulls.suppress_tokens.contains(&1));
}
