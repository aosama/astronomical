use std::fs;
use std::path::Path;

use crate::ModelCapabilities;
use tempfile::TempDir;

use crate::families::whisper::{
    WHISPER_CONFIGURATION_FILE_NAME, WHISPER_GENERATION_CONFIG_FILE_NAME, WHISPER_MODEL_FAMILY,
    WHISPER_TOKENIZER_FILE_NAME, WHISPER_WEIGHTS_FILE_NAME, discover_whisper_model,
    is_whisper_model_type, whisper_transcription_capabilities,
};

fn write_minimal_whisper_folder(folder: &Path, vocab_size: u64, generation_json: Option<&str>) {
    let config_json = format!(
        r#"{{"model_type":"whisper","d_model":512,"encoder_layers":6,"decoder_layers":6,"num_mel_bins":80,"vocab_size":{vocab_size}}}"#
    );
    fs::write(folder.join(WHISPER_CONFIGURATION_FILE_NAME), config_json).expect("write config");
    fs::write(folder.join(WHISPER_WEIGHTS_FILE_NAME), b"weights").expect("write weights");
    fs::write(folder.join(WHISPER_TOKENIZER_FILE_NAME), b"{}").expect("write tokenizer");
    if let Some(generation_text) = generation_json {
        fs::write(
            folder.join(WHISPER_GENERATION_CONFIG_FILE_NAME),
            generation_text,
        )
        .expect("write generation config");
    }
}

#[test]
fn should_recognize_only_whisper_model_type() {
    assert!(is_whisper_model_type(Some("whisper")));
    assert!(!is_whisper_model_type(Some("qwen3_5")));
    assert!(!is_whisper_model_type(None));
}

#[test]
fn should_discover_valid_multilingual_and_english_only_whisper_folders() {
    let multilingual_dir = TempDir::new().expect("temp dir");
    write_minimal_whisper_folder(
        multilingual_dir.path(),
        51_865,
        Some(r#"{"is_multilingual":true}"#),
    );
    let discovered =
        discover_whisper_model(multilingual_dir.path(), "whisper-base").expect("discover whisper");
    assert_eq!(discovered.model_family, WHISPER_MODEL_FAMILY);
    assert_eq!(discovered.model_size_bytes, 7);
    let ModelCapabilities::Transcription(capabilities) = discovered.capabilities else {
        panic!("expected transcription capabilities");
    };
    assert!(capabilities.is_multilingual);

    let english_only_dir = TempDir::new().expect("temp dir");
    write_minimal_whisper_folder(english_only_dir.path(), 51_864, None);
    let english_capabilities =
        whisper_transcription_capabilities(english_only_dir.path()).expect("english capabilities");
    assert!(!english_capabilities.is_multilingual);
}

#[test]
fn should_reject_incomplete_or_non_whisper_folders() {
    let missing_weights_dir = TempDir::new().expect("temp dir");
    write_minimal_whisper_folder(missing_weights_dir.path(), 51_865, None);
    fs::remove_file(missing_weights_dir.path().join(WHISPER_WEIGHTS_FILE_NAME))
        .expect("remove weights");
    assert!(discover_whisper_model(missing_weights_dir.path(), "whisper-base").is_none());

    let wrong_type_dir = TempDir::new().expect("temp dir");
    fs::write(
        wrong_type_dir.path().join(WHISPER_CONFIGURATION_FILE_NAME),
        r#"{"model_type":"bert","d_model":512,"encoder_layers":6,"decoder_layers":6,"num_mel_bins":80,"vocab_size":51865}"#,
    )
    .expect("write wrong config");
    fs::write(wrong_type_dir.path().join(WHISPER_WEIGHTS_FILE_NAME), b"w").expect("write weights");
    fs::write(
        wrong_type_dir.path().join(WHISPER_TOKENIZER_FILE_NAME),
        b"{}",
    )
    .expect("write tokenizer");
    assert!(discover_whisper_model(wrong_type_dir.path(), "wrong").is_none());
}
