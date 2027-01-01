use super::{
    Qwen35DenseArtifactValidationError, Qwen35DenseArtifactValidator, declares_dense_qwen35,
};

#[test]
fn should_declare_dense_qwen35_only_for_exact_model_type() {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        br#"{"model_type":"qwen3_5"}"#,
    )
    .expect("write dense config");
    assert!(declares_dense_qwen35(dir.path()));

    std::fs::write(
        dir.path().join("config.json"),
        br#"{"model_type":"qwen3_5_moe"}"#,
    )
    .expect("write moe config");
    assert!(!declares_dense_qwen35(dir.path()));

    std::fs::write(
        dir.path().join("config.json"),
        br#"{"model_type":"prism_hadamard_qwen35"}"#,
    )
    .expect("write prism config");
    assert!(!declares_dense_qwen35(dir.path()));
}

#[test]
fn should_reject_missing_directory_and_corrupted_config() {
    let missing = std::path::Path::new("nonexistent-dense-qwen35-directory");
    assert!(
        Qwen35DenseArtifactValidator::new()
            .validate(missing, 64)
            .is_err()
    );

    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), b"{not valid json").expect("corrupted config");
    std::fs::write(dir.path().join("tokenizer.json"), b"{}").expect("tokenizer");
    std::fs::write(dir.path().join("model.safetensors.index.json"), b"{}").expect("index");
    let error = Qwen35DenseArtifactValidator::new()
        .validate(dir.path(), 64)
        .expect_err("corrupted config must be rejected");
    assert!(!error.public_failure_reason().is_empty());
}

#[test]
fn should_reject_non_dense_architecture_during_validation() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = serde_json::json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "dtype": "bfloat16",
        "eos_token_id": [1],
        "tie_word_embeddings": false,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "text_config": {
            "attention_bias": false,
            "model_type": "qwen3_5_moe_text",
            "dtype": "bfloat16",
            "mamba_ssm_dtype": "float32",
            "hidden_size": 256,
            "num_hidden_layers": 3,
            "layer_types": ["linear_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 64,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-6,
            "vocab_size": 512,
            "hidden_act": "silu",
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.5,
                "rope_theta": 10000000.0,
                "rope_type": "default"
            }
        }
    });
    std::fs::write(dir.path().join("config.json"), config.to_string()).expect("config");
    std::fs::write(dir.path().join("tokenizer.json"), b"{}").expect("tokenizer");
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        br#"{"metadata":{"total_size":0},"weight_map":{}}"#,
    )
    .expect("index");
    let error = Qwen35DenseArtifactValidator::new()
        .validate(dir.path(), 64)
        .expect_err("moe config must be rejected by dense validator");
    assert!(
        matches!(
            error,
            Qwen35DenseArtifactValidationError::NotDenseArchitecture
        ),
        "expected NotDenseArchitecture, got: {error:?}"
    );
}
