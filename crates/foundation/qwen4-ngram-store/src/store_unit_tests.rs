//! Unit tests for Qwen4 configuration parsing, prime N-gram geometry, XOR hashing,
//! 4-bit affine codecs, and SQL tokenization/parsing.

use ngram_database_contract::{FactInputShape, SqlCommand};
use serde_json::json;

use crate::affine_row_codec::{
    bf16_bits_to_f32, dequantize_head_row_4bit, f32_to_bf16_bits, quantize_head_row_4bit,
};
use crate::config::Qwen4CheckpointConfig;
use crate::ngram_geometry::Qwen4NgramGeometry;
use crate::ngram_hashing::Qwen4NgramHasher;
use crate::sql::parse_sql_statement;

#[test]
fn should_round_trip_positive_negative_and_zero_4bit_affine_rows() {
    let mut original = Vec::with_capacity(128);
    for elem_index in 0..128 {
        original.push(((elem_index as f32) - 64.0) * 0.015);
    }
    let encoded = quantize_head_row_4bit(&original, 64);
    assert_eq!(encoded.packed_weight_bytes.len(), 64);
    assert_eq!(encoded.scale_bytes.len(), 4);
    assert_eq!(encoded.bias_bytes.len(), 4);
    assert_eq!(encoded.total_byte_len(), 72);

    let decoded = dequantize_head_row_4bit(&encoded, 64);
    assert_eq!(decoded.len(), 128);
    for (orig, recon) in original.iter().zip(&decoded) {
        assert!(
            (orig - recon).abs() <= 0.08,
            "expected 4-bit reconstruction near {orig}, got {recon}"
        );
    }
}

#[test]
fn should_preserve_nan_and_zero_boundaries_in_bf16_conversion() {
    let nan_bits = f32_to_bf16_bits(f32::NAN);
    assert!(bf16_bits_to_f32(nan_bits).is_nan());
    assert_eq!(bf16_bits_to_f32(f32_to_bf16_bits(0.0)), 0.0);
    let zeros = vec![0.0_f32; 128];
    let encoded = quantize_head_row_4bit(&zeros, 64);
    let decoded = dequantize_head_row_4bit(&encoded, 64);
    assert!(decoded.iter().all(|&val| val.abs() < 1e-6));
}

#[test]
#[should_panic(expected = "multiple of group_size")]
fn should_reject_row_length_not_divisible_by_group_size() {
    let malformed = vec![1.0_f32; 100];
    let _ = quantize_head_row_4bit(&malformed, 64);
}

#[test]
fn should_compute_exact_16_prime_moduli_and_128_shards_for_qwen4_35b() {
    let geometry = Qwen4NgramGeometry::from_parameters(16, 8, 128, 10_000_000, 512);
    assert_eq!(geometry.head_vocabulary_sizes()[0], 10_000_019);
    assert_eq!(geometry.head_vocabulary_sizes()[15], 10_000_339);
    assert_eq!(geometry.unpadded_row_count(), 160_003_086);
    assert_eq!(geometry.padded_row_count(), 160_003_584);
    assert_eq!(geometry.shard_count(), 128);

    let first_coord = geometry.describe_global_row(0).expect("row 0 exists");
    assert_eq!(first_coord.head_index, Some(0));
    assert_eq!(first_coord.ngram_order, Some(2));

    let pad_coord = geometry
        .describe_global_row(160_003_200)
        .expect("padding row exists");
    assert_eq!(pad_coord.head_index, None);
    assert!(geometry.describe_global_row(160_003_584).is_none());
}

#[test]
fn should_hash_bigrams_and_trigrams_and_reset_history_across_eos_boundary() {
    let geometry = Qwen4NgramGeometry::from_parameters(4, 2, 4, 100, 16);
    let hasher = Qwen4NgramHasher::new(
        vec![3, 5, 7],
        geometry.head_vocabulary_sizes().to_vec(),
        geometry.head_row_offsets().to_vec(),
        2,
        999,
    );
    assert!(hasher.row_ids(&hasher.initial_context(), &[]).is_empty());

    let after_eos = hasher.row_ids(&[10, 999], &[42]);
    let fresh_start = hasher.row_ids(&[999, 999], &[42]);
    assert_eq!(
        after_eos, fresh_start,
        "EOS token at history[-1] must block earlier token 10 from affecting token 42"
    );
}

#[test]
fn should_parse_real_qwen4_wire_fields_and_reject_invalid_configs() {
    let valid_doc = json!({
        "model_type": "qwen4_moe",
        "eos_token_id": [248046, 248044],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": 128,
            "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512,
            "eos_token_id": 248044
        }
    });
    let parsed = Qwen4CheckpointConfig::from_json_document(&valid_doc).expect("valid Qwen4 config");
    assert_eq!(parsed.ngram_layer_index, 1);
    assert_eq!(parsed.ngram_head_count(), 16);
    assert_eq!(parsed.ngram_head_row_width(), 128);

    let bad_family = json!({ "model_type": "llama" });
    assert!(Qwen4CheckpointConfig::from_json_document(&bad_family).is_err());
}

#[test]
fn should_parse_sql_dml_dql_and_reject_invalid_statements() {
    let insert_triple = parse_sql_statement(
        "INSERT INTO ngram (entity, relation, value) VALUES ('Valdoria', 'capital', 'Aurelia');",
    )
    .expect("triple INSERT parses");
    assert_eq!(
        insert_triple,
        SqlCommand::Insert {
            rows: vec![FactInputShape::Triple {
                entity: "Valdoria".to_owned(),
                relation: "capital".to_owned(),
                value: "Aurelia".to_owned(),
            }],
        }
    );
    assert_eq!(
        parse_sql_statement("DESCRIBE NGRAM;").expect("DESCRIBE"),
        SqlCommand::DescribeNgram
    );
    assert_eq!(
        parse_sql_statement("PROBE 'New York'").expect("PROBE"),
        SqlCommand::ProbePhrase {
            phrase: "New York".to_owned()
        }
    );
    assert_eq!(
        parse_sql_statement("ASK 'What is the capital of Valdoria?'").expect("ASK"),
        SqlCommand::AskModel {
            question: "What is the capital of Valdoria?".to_owned()
        }
    );
    assert!(parse_sql_statement("").is_err());
    assert!(parse_sql_statement("SELECT * FROM users;").is_err());
    assert!(parse_sql_statement("DELETE FROM ngram;").is_err());
    assert!(parse_sql_statement("PROBE 'unterminated").is_err());
}
