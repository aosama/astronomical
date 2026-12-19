use std::collections::HashMap;
use std::fs;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};
use serial_test::file_serial;
use speech::speech_engine::SpeechMemoryEngine as _;
use speech::transcription_engine::TranscriptionEngine;
use tempfile::TempDir;
use transcription_contract::{TranscriptionFailure, TranscriptionRequest};

use crate::configuration::{
    WHISPER_CONFIG_FILE_NAME, WHISPER_GENERATION_CONFIG_FILE_NAME, WHISPER_TOKENIZER_FILE_NAME,
    WHISPER_WEIGHTS_FILE_NAME,
};
use crate::engine::WhisperTranscriptionEngine;

fn tiny_wav_bytes(sample_count: usize) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(sample_count * 2);
    for sample_index in 0..sample_count {
        let value = (((sample_index as f32) * 0.1).sin() * 8_000.0) as i16;
        pcm.extend_from_slice(&value.to_le_bytes());
    }
    let data_len = pcm.len() as u32;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16_000u32.to_le_bytes());
    wav.extend_from_slice(&32_000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(&pcm);
    wav
}

fn insert_filled_tensor(
    buffers: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    shape: &[usize],
    fill: f32,
) {
    let element_count: usize = shape.iter().product();
    let mut bytes = Vec::with_capacity(element_count * 4);
    for _ in 0..element_count {
        bytes.extend_from_slice(&fill.to_le_bytes());
    }
    buffers.insert(name.to_owned(), (shape.to_vec(), bytes));
}

fn write_synthetic_whisper_metadata(
    directory: &Path,
    d_model: usize,
    ffn_dim: usize,
    vocab_size: usize,
    max_source: usize,
    max_target: usize,
) {
    let config_json = format!(
        r#"{{
            "model_type": "whisper", "d_model": {d_model},
            "encoder_layers": 1, "decoder_layers": 1,
            "encoder_attention_heads": 2, "decoder_attention_heads": 2,
            "encoder_ffn_dim": {ffn_dim}, "decoder_ffn_dim": {ffn_dim},
            "num_mel_bins": 80, "max_source_positions": {max_source},
            "max_target_positions": {max_target}, "vocab_size": {vocab_size},
            "decoder_start_token_id": 6, "eos_token_id": 5
        }}"#
    );
    let generation_json = r#"{
        "decoder_start_token_id": 6, "eos_token_id": 5, "no_timestamps_token_id": 9,
        "is_multilingual": true, "task_to_id": {"transcribe": 8},
        "lang_to_id": {"<|en|>": 7}, "begin_suppress_tokens": [], "suppress_tokens": []
    }"#;
    let tokenizer_json = r#"{
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [
            {"id": 5, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 6, "content": "<|startoftranscript|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 7, "content": "<|en|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 8, "content": "<|transcribe|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 9, "content": "<|notimestamps|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
        ],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": {
                "hello": 0, "world": 1, "astro": 2, "test": 3, "ok": 4,
                "<|endoftext|>": 5, "<|startoftranscript|>": 6, "<|en|>": 7,
                "<|transcribe|>": 8, "<|notimestamps|>": 9, "<|0.00|>": 10, "<|0.02|>": 11
            },
            "unk_token": "ok"
        }
    }"#;
    fs::write(directory.join(WHISPER_CONFIG_FILE_NAME), config_json).expect("write config");
    fs::write(
        directory.join(WHISPER_GENERATION_CONFIG_FILE_NAME),
        generation_json,
    )
    .expect("write generation config");
    fs::write(directory.join(WHISPER_TOKENIZER_FILE_NAME), tokenizer_json)
        .expect("write tokenizer");
}

fn insert_layer_norm(
    buffers: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    d_model: usize,
    bias_fill: f32,
) {
    insert_filled_tensor(buffers, &format!("{prefix}.weight"), &[d_model], 1.0);
    insert_filled_tensor(buffers, &format!("{prefix}.bias"), &[d_model], bias_fill);
}

fn insert_attention_projections(
    buffers: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    d_model: usize,
) {
    for proj in ["q_proj", "v_proj", "out_proj"] {
        insert_filled_tensor(
            buffers,
            &format!("{prefix}.{proj}.weight"),
            &[d_model, d_model],
            0.0,
        );
        insert_filled_tensor(buffers, &format!("{prefix}.{proj}.bias"), &[d_model], 0.0);
    }
    insert_filled_tensor(
        buffers,
        &format!("{prefix}.k_proj.weight"),
        &[d_model, d_model],
        0.0,
    );
}

fn insert_ffn_tensors(
    buffers: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
    prefix: &str,
    d_model: usize,
    ffn_dim: usize,
) {
    insert_filled_tensor(
        buffers,
        &format!("{prefix}.fc1.weight"),
        &[ffn_dim, d_model],
        0.0,
    );
    insert_filled_tensor(buffers, &format!("{prefix}.fc1.bias"), &[ffn_dim], 0.0);
    insert_filled_tensor(
        buffers,
        &format!("{prefix}.fc2.weight"),
        &[d_model, ffn_dim],
        0.0,
    );
    insert_filled_tensor(buffers, &format!("{prefix}.fc2.bias"), &[d_model], 0.0);
}

fn populate_synthetic_encoder_tensors(
    buffers: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
    d_model: usize,
    ffn_dim: usize,
    max_source: usize,
) {
    insert_filled_tensor(
        buffers,
        "model.encoder.conv1.weight",
        &[d_model, 80, 3],
        0.0,
    );
    insert_filled_tensor(buffers, "model.encoder.conv1.bias", &[d_model], 0.0);
    insert_filled_tensor(
        buffers,
        "model.encoder.conv2.weight",
        &[d_model, d_model, 3],
        0.0,
    );
    insert_filled_tensor(buffers, "model.encoder.conv2.bias", &[d_model], 0.0);
    insert_filled_tensor(
        buffers,
        "model.encoder.embed_positions.weight",
        &[max_source, d_model],
        0.0,
    );
    insert_layer_norm(buffers, "model.encoder.layer_norm", d_model, 0.0);
    insert_layer_norm(
        buffers,
        "model.encoder.layers.0.self_attn_layer_norm",
        d_model,
        0.0,
    );
    insert_attention_projections(buffers, "model.encoder.layers.0.self_attn", d_model);
    insert_layer_norm(
        buffers,
        "model.encoder.layers.0.final_layer_norm",
        d_model,
        0.0,
    );
    insert_ffn_tensors(buffers, "model.encoder.layers.0", d_model, ffn_dim);
}

fn populate_synthetic_decoder_tensors(
    buffers: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
    d_model: usize,
    ffn_dim: usize,
    vocab_size: usize,
    max_target: usize,
) {
    // Set EOS (token 5) row high so greedy decoding stops cleanly after 1 step.
    let mut embed_bytes = Vec::with_capacity(vocab_size * d_model * 4);
    for token_id in 0..vocab_size {
        let value = if token_id == 5 { 5.0f32 } else { 0.1f32 };
        for _ in 0..d_model {
            embed_bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    buffers.insert(
        "model.decoder.embed_tokens.weight".to_owned(),
        (vec![vocab_size, d_model], embed_bytes),
    );
    insert_filled_tensor(
        buffers,
        "model.decoder.embed_positions.weight",
        &[max_target, d_model],
        0.0,
    );
    insert_layer_norm(buffers, "model.decoder.layer_norm", d_model, 1.0);
    insert_layer_norm(
        buffers,
        "model.decoder.layers.0.self_attn_layer_norm",
        d_model,
        0.0,
    );
    insert_attention_projections(buffers, "model.decoder.layers.0.self_attn", d_model);
    insert_layer_norm(
        buffers,
        "model.decoder.layers.0.encoder_attn_layer_norm",
        d_model,
        0.0,
    );
    insert_attention_projections(buffers, "model.decoder.layers.0.encoder_attn", d_model);
    insert_layer_norm(
        buffers,
        "model.decoder.layers.0.final_layer_norm",
        d_model,
        0.0,
    );
    insert_ffn_tensors(buffers, "model.decoder.layers.0", d_model, ffn_dim);
}

fn write_synthetic_whisper_checkpoint(directory: &Path) {
    let (d_model, ffn_dim, vocab_size, max_source, max_target) = (8, 16, 12, 1500, 16);
    write_synthetic_whisper_metadata(
        directory, d_model, ffn_dim, vocab_size, max_source, max_target,
    );
    let mut tensor_buffers = HashMap::new();
    populate_synthetic_encoder_tensors(&mut tensor_buffers, d_model, ffn_dim, max_source);
    populate_synthetic_decoder_tensors(
        &mut tensor_buffers,
        d_model,
        ffn_dim,
        vocab_size,
        max_target,
    );
    let views: Vec<(String, TensorView<'_>)> = tensor_buffers
        .iter()
        .map(|(name, (shape, bytes))| {
            (
                name.clone(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).expect("tensor view"),
            )
        })
        .collect();
    let safetensors_bytes = safetensors::serialize(views, None).expect("serialize safetensors");
    fs::write(directory.join(WHISPER_WEIGHTS_FILE_NAME), safetensors_bytes)
        .expect("write safetensors");
}

#[test]
#[file_serial]
fn should_load_synthetic_whisper_and_transcribe_wav_or_reject_bad_audio() {
    let checkpoint_dir = TempDir::new().expect("temp dir");
    write_synthetic_whisper_checkpoint(checkpoint_dir.path());

    let mut engine = WhisperTranscriptionEngine::new(
        "synthetic-whisper".to_owned(),
        checkpoint_dir.path().to_path_buf(),
        512 * 1024 * 1024,
        128 * 1024 * 1024,
    );
    let load_result = engine.load().expect("load synthetic whisper");
    assert_eq!(load_result.model_id, "synthetic-whisper");
    assert!(load_result.is_multilingual);

    // Negative: non-WAV bytes rejected cleanly as invalid_request.
    let bad_request = TranscriptionRequest::new(b"not a wav file".to_vec(), None, None).unwrap();
    assert!(matches!(
        engine.transcribe(&bad_request),
        Err(TranscriptionFailure::InvalidRequest { .. })
    ));

    // Negative: unknown language rejected cleanly as invalid_request.
    let bad_lang_request =
        TranscriptionRequest::new(tiny_wav_bytes(1600), Some("zz".to_owned()), None).unwrap();
    assert!(matches!(
        engine.transcribe(&bad_lang_request),
        Err(TranscriptionFailure::InvalidRequest { .. })
    ));

    // Positive: valid WAV transcribes end-to-end through mel -> encoder -> KV-cached decoder.
    let valid_request =
        TranscriptionRequest::new(tiny_wav_bytes(1600), Some("en".to_owned()), None).unwrap();
    let output = engine.transcribe(&valid_request).expect("transcribe WAV");
    assert_eq!(output.detected_language.as_deref(), Some("en"));
    assert!((output.duration_seconds - 0.1).abs() < 1e-6);
    assert!(engine.take_post_cleanup_memory_telemetry().is_some());

    // Edge: pure digital silence WAV returns empty text cleanly without hallucinating.
    let silent_pcm = vec![0u8; 3200];
    let mut silent_wav = tiny_wav_bytes(0);
    let data_len = silent_pcm.len() as u32;
    silent_wav[4..8].copy_from_slice(&(36 + data_len).to_le_bytes());
    silent_wav[40..44].copy_from_slice(&data_len.to_le_bytes());
    silent_wav.extend_from_slice(&silent_pcm);
    let silent_request = TranscriptionRequest::new(silent_wav, None, None).unwrap();
    let silent_output = engine
        .transcribe(&silent_request)
        .expect("transcribe silent WAV");
    assert_eq!(silent_output.text, "");

    // Negative: unsupported language must fail upfront even on pure silence.
    let silent_pcm_for_bad_lang = vec![0u8; 3200];
    let mut silent_bad_lang_wav = tiny_wav_bytes(0);
    let silent_data_len = silent_pcm_for_bad_lang.len() as u32;
    silent_bad_lang_wav[4..8].copy_from_slice(&(36 + silent_data_len).to_le_bytes());
    silent_bad_lang_wav[40..44].copy_from_slice(&silent_data_len.to_le_bytes());
    silent_bad_lang_wav.extend_from_slice(&silent_pcm_for_bad_lang);
    let silent_bad_lang_request =
        TranscriptionRequest::new(silent_bad_lang_wav, Some("zz".to_owned()), None).unwrap();
    assert!(matches!(
        engine.transcribe(&silent_bad_lang_request),
        Err(TranscriptionFailure::InvalidRequest { .. })
    ));
}

#[test]
#[file_serial]
fn should_sanitize_load_errors_without_exposing_local_directory_paths() {
    let empty_dir = TempDir::new().expect("temp dir");
    let unique_dir_marker = empty_dir
        .path()
        .file_name()
        .expect("temp dir name")
        .to_string_lossy()
        .into_owned();
    let mut engine = WhisperTranscriptionEngine::new(
        "missing-whisper".to_owned(),
        empty_dir.path().to_path_buf(),
        512 * 1024 * 1024,
        128 * 1024 * 1024,
    );
    let load_error = engine
        .load()
        .expect_err("loading empty directory must fail");
    let error_text = load_error.to_string();
    assert!(
        !error_text.contains(&unique_dir_marker),
        "load error leaked local path segment: {error_text}"
    );
}

#[test]
fn should_account_for_float32_promotion_of_fp16_safetensors_and_split_chunks_on_pauses() {
    let dir = TempDir::new().expect("temp dir");
    let weights_path = dir.path().join(WHISPER_WEIGHTS_FILE_NAME);
    // 1,000 FP16 elements = 2,000 bytes on disk, 4,000 bytes once promoted to Float32.
    let fp16_bytes = vec![0u8; 2_000];
    let view = TensorView::new(Dtype::F16, vec![10, 100], &fp16_bytes).expect("fp16 view");
    let serialized = safetensors::serialize([("w", view)], None).expect("serialize fp16");
    fs::write(&weights_path, serialized).expect("write fp16 safetensors");
    assert_eq!(
        speech::speech_models::checkpoint_tensors::float32_resident_weight_bytes(&weights_path),
        4_000
    );

    // 35 seconds of loud audio with a clear silent pause around 29.0 seconds.
    let mut samples = vec![0.5f32; 16_000 * 35];
    let pause_start = 16_000 * 29;
    for sample in &mut samples[pause_start..pause_start + 1_600] {
        *sample = 0.0;
    }
    let ranges = crate::engine::plan_low_energy_chunk_ranges(&samples);
    assert_eq!(ranges.len(), 2);
    assert!(
        (pause_start..=pause_start + 1_600).contains(&ranges[0].end),
        "expected chunk split inside the 29s pause, got {}",
        ranges[0].end
    );
    assert_eq!(ranges[0].end, ranges[1].start);
    assert_eq!(ranges[1].end, samples.len());
}

#[test]
fn should_suppress_language_task_and_timestamp_tokens_during_text_decoding() {
    let config = crate::configuration::WhisperConfiguration::parse(
        r#"{
            "model_type": "whisper", "d_model": 8,
            "encoder_layers": 1, "decoder_layers": 1,
            "encoder_attention_heads": 2, "decoder_attention_heads": 2,
            "encoder_ffn_dim": 16, "decoder_ffn_dim": 16,
            "num_mel_bins": 80, "max_source_positions": 1500,
            "max_target_positions": 16, "vocab_size": 12,
            "decoder_start_token_id": 6, "eos_token_id": 5
        }"#,
        Some(
            r#"{
                "decoder_start_token_id": 6, "eos_token_id": 5, "no_timestamps_token_id": 9,
                "is_multilingual": true, "task_to_id": {"transcribe": 8},
                "lang_to_id": {"<|en|>": 7}, "begin_suppress_tokens": [5], "suppress_tokens": [1]
            }"#,
        ),
    )
    .expect("parse whisper config");
    // Give language token 7, task token 8, timestamp 10, suppressed token 1, and EOS 5
    // higher scores than word token 2; on step 0 EOS (5) is also begin-suppressed, so
    // select_next_token must pick word token 2.
    let logits = [0.1, 9.0, 2.5, 0.2, 0.3, 8.0, 9.5, 9.9, 9.8, 9.7, 9.6, 9.4];
    assert_eq!(
        crate::text_decoder::select_next_token(&logits, &config, true),
        2
    );
    // After step 0, EOS (5) is eligible again and beats word token 2, while special tokens 6..11 stay blocked.
    assert_eq!(
        crate::text_decoder::select_next_token(&logits, &config, false),
        5
    );
}

#[test]
#[file_serial]
fn should_step_multi_chunk_transcription_and_cancel_cleanly_on_whisper_engine() {
    let checkpoint_dir = TempDir::new().expect("temp dir");
    write_synthetic_whisper_checkpoint(checkpoint_dir.path());
    let mut engine = WhisperTranscriptionEngine::new(
        "synthetic-whisper".to_owned(),
        checkpoint_dir.path().to_path_buf(),
        512 * 1024 * 1024,
        128 * 1024 * 1024,
    );
    engine.load().expect("load synthetic whisper");

    // Two-chunk WAV (31 seconds at 16 kHz = 496,000 samples).
    let long_request =
        TranscriptionRequest::new(tiny_wav_bytes(16_000 * 31), Some("en".to_owned()), None)
            .expect("valid request");
    engine
        .start_transcription(&long_request)
        .expect("start multi-chunk transcription");
    let first_step = engine
        .advance_transcription()
        .expect("advance first chunk");
    assert!(matches!(
        first_step,
        speech::transcription_engine::TranscriptionEngineStep::InProgress
    ));
    // Cancelling after chunk 1 drops remaining chunks and records post-cleanup memory telemetry.
    engine.cancel_transcription();
    assert!(engine.take_post_cleanup_memory_telemetry().is_some());
    assert!(matches!(
        engine.advance_transcription(),
        Err(TranscriptionFailure::FatalExecution { .. })
    ));
}
