//! Word-level BPE fixture checkpoint shared by the qwen4-ngram-compiler component tests.

use std::fs;
use std::path::Path;

use base64::Engine as _;
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::safetensors_index::SafetensorsShardMap;
use qwen4_ngram_store::test_support::write_synthetic_qwen4_checkpoint;
use qwen4_ngram_store::tokenizer::{TiktokenBpe, load_tiktoken_bpe_from_model_directory};
use serde_json::json;

pub fn build_word_level_bpe_fixture(
    dir: &Path,
) -> (Qwen4CheckpointConfig, TiktokenBpe, NgramShardFileStore) {
    let config = write_synthetic_qwen4_checkpoint(dir);
    write_bpe_ranks_and_special_tokens(dir);
    let shard_map = SafetensorsShardMap::open(dir).expect("open shard map");
    let tokenizer = load_tiktoken_bpe_from_model_directory(dir, config.vocabulary_size)
        .expect("load tokenizer");
    let store = NgramShardFileStore::open(&config, &shard_map, true).expect("open store");
    (config, tokenizer, store)
}

fn write_bpe_ranks_and_special_tokens(dir: &Path) {
    let mut lines = String::new();
    for byte_val in 0_u8..=255 {
        let encoded = base64::engine::general_purpose::STANDARD.encode([byte_val]);
        lines.push_str(&format!("{encoded} {byte_val}\n"));
    }
    let whole_words = [
        " Rust", " nightly", " version", " of", " is", " the", " current", " latest", "What", "'s",
        " Python", " about", " know", " me", " Vald", "oria", " Project", " Zephy",
    ];
    for (offset, word) in whole_words.iter().enumerate() {
        let rank = 256 + offset;
        let encoded = base64::engine::general_purpose::STANDARD.encode(word.as_bytes());
        lines.push_str(&format!("{encoded} {rank}\n"));
    }
    fs::write(dir.join("tiktoken.model"), lines).expect("write tiktoken.model");
    fs::write(
        dir.join("tokenizer_config.json"),
        json!({
            "added_tokens_decoder": {
                "280": { "content": "<|im_end|>", "special": true },
                "281": { "content": "<|im_start|>", "special": true },
                "282": { "content": "<think>", "special": true },
                "283": { "content": "</think>", "special": true }
            }
        })
        .to_string(),
    )
    .expect("write tokenizer_config.json");
}
