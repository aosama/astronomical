//! Flash-Next configuration documents for unit tests: the published 4-bit
//! checkpoint's text configuration as it ships, and a miniature with the
//! same structure small enough to build weights for on the graphics
//! processor. The quantization map lists only the overrides each test needs.

use serde_json::{Value, json};

use crate::qwen3_5_core::configuration::Qwen3_5Config;

fn build_frozen_qwen4_config_document(
    layer_count: usize,
    architecture_name: &str,
    model_type: &str,
    quantization: Value,
    text_config_json: &str,
) -> Value {
    let layer_types = (0..layer_count)
        .map(|layer_index| {
            if layer_index % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect::<Vec<_>>();
    let mut text_config: Value =
        serde_json::from_str(text_config_json).expect("frozen Qwen4 text config is valid JSON");
    text_config["layer_types"] = json!(layer_types);
    json!({
        "architectures": [architecture_name],
        "model_type": model_type,
        "eos_token_id": [248046, 248044],
        "tie_word_embeddings": false,
        "quantization": quantization.clone(),
        "quantization_config": quantization,
        "text_config": text_config
    })
}

fn parse_frozen_qwen4_config(document: Value) -> Qwen3_5Config {
    Qwen3_5Config::from_json_bytes(&document.to_string().into_bytes())
        .expect("the frozen Qwen4 config should parse")
}

/// The published checkpoint's configuration document, with the quantization
/// overrides reduced to one of each kind.
pub fn frozen_flash_next_config_document() -> Value {
    build_frozen_qwen4_config_document(
        48,
        "Qwen4ExpForConditionalGeneration",
        "qwen4_exp",
        flash_next_quantization(),
        FLASH_NEXT_TEXT_CONFIG,
    )
}

/// The published `text_config`, without `layer_types`, which the builder
/// adds from the full-attention interval.
const FLASH_NEXT_TEXT_CONFIG: &str = r#"{
    "attention_bias": false, "dtype": "bfloat16", "eos_token_id": 248044,
    "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 320, "head_dim": 256,
    "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2560,
    "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
    "indexer_kv_heads": 1, "indexer_n_heads": 4,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 48, "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 128, "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144, "model_type": "qwen4_exp_text",
    "moe_intermediate_size": 640, "mtp_num_hidden_layers": 1, "ngram_size": 3,
    "ngram_vocab_size_base": 20000000, "num_attention_heads": 24, "num_experts": 512,
    "num_experts_per_tok": 10, "num_hidden_layers": 48, "num_key_value_heads": 2,
    "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4, "ple_embed_dim": 2560, "ple_layer_ids": [2],
    "rms_norm_eps": 0.000001,
    "rope_parameters": {
        "mrope_interleaved": true, "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"
    },
    "shared_expert_intermediate_size": 640, "split_ngram_parts": 128,
    "tie_word_embeddings": false, "vocab_size": 248320
}"#;

fn flash_next_quantization() -> Value {
    json!({
        "group_size": 32, "bits": 4, "mode": "affine",
        "language_model.model.layers.0.mlp.gate": {"group_size": 64, "bits": 8, "mode": "affine"},
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0":
            {"group_size": 32, "bits": 4, "mode": "affine"}
    })
}

pub fn frozen_flash_next_config() -> Qwen3_5Config {
    parse_frozen_qwen4_config(frozen_flash_next_config_document())
}

/// The published `Qwen4-35B-A3B-oQ4e-mtp` configuration document, with
/// representative mixed-precision overrides from each group/bit bucket.
pub fn frozen_qwen4_35b_a3b_config_document() -> Value {
    build_frozen_qwen4_config_document(
        40,
        "Qwen4MoeForConditionalGeneration",
        "qwen4_moe",
        qwen4_35b_a3b_quantization(),
        QWEN4_35B_A3B_TEXT_CONFIG,
    )
}

const QWEN4_35B_A3B_TEXT_CONFIG: &str = r#"{
    "attention_bias": false, "dtype": "bfloat16", "eos_token_id": 248044,
    "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 256, "head_dim": 256,
    "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048,
    "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
    "indexer_kv_heads": 1, "indexer_n_heads": 4,
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 32, "linear_value_head_dim": 128,
    "make_ngram_vocab_size_divisible_by": 512, "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 1048576, "model_type": "qwen4_moe_text",
    "moe_intermediate_size": 512,
    "mtp": {
        "hybrid": true, "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000
    },
    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false, "ngram_size": 3,
    "ngram_vocab_size_base": 10000000, "num_attention_heads": 16, "num_experts": 256,
    "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
    "output_gate_type": "sigmoid", "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [2],
    "rms_norm_eps": 0.000001,
    "rope_parameters": {
        "mrope_interleaved": true, "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25, "rope_theta": 10000000, "type": "default"
    },
    "shared_expert_intermediate_size": 512, "split_ngram_parts": 128,
    "tie_word_embeddings": false, "vocab_size": 248320
}"#;

fn qwen4_35b_a3b_quantization() -> Value {
    json!({
        "group_size": 64, "bits": 4, "mode": "affine",
        "language_model.lm_head": {"group_size": 64, "bits": 6, "mode": "affine"},
        "language_model.model.layers.0.mlp.shared_expert.down_proj":
            {"group_size": 128, "bits": 8, "mode": "affine"},
        "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0":
            {"group_size": 32, "bits": 4, "mode": "affine"},
        "mtp.fc_embedding":
            {"group_size": 64, "bits": 8, "mode": "affine"},
        "mtp.fc_hidden":
            {"group_size": 64, "bits": 8, "mode": "affine"},
        "mtp.layers.0.mlp.shared_expert.down_proj":
            {"group_size": 128, "bits": 8, "mode": "affine"}
    })
}

pub fn frozen_qwen4_35b_a3b_config() -> Qwen3_5Config {
    parse_frozen_qwen4_config(frozen_qwen4_35b_a3b_config_document())
}
