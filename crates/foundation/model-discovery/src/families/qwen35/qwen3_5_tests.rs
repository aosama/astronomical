use crate::ReasoningEffort;
use serde_json::json;

use super::{
    QWEN4_MOE_DEFAULT_REASONING_EFFORT, QWEN4_MOE_REASONING_EFFORTS, is_qwen4_moe_config,
    native_reasoning_efforts, recognizes_model_type, serves_vision,
};

#[test]
fn should_recognize_flash_next_and_qwen4_moe_beside_the_qwen_3_5_model_types() {
    assert!(recognizes_model_type(Some("qwen4_exp")));
    assert!(recognizes_model_type(Some("qwen4_moe")));
    assert!(recognizes_model_type(Some("qwen3_5_moe")));
}

#[test]
fn should_not_recognize_a_missing_or_neighbouring_model_type() {
    assert!(!recognizes_model_type(None));
    assert!(!recognizes_model_type(Some("qwen4_exp_text")));
    assert!(!recognizes_model_type(Some("qwen4_moe_text")));
    assert!(!recognizes_model_type(Some("")));
}

#[test]
fn should_serve_a_qwen_3_5_vision_tower() {
    assert!(serves_vision(true, &json!({"model_type": "qwen3_5_moe"})));
}

#[test]
fn should_serve_qwen4_vision_towers_when_present() {
    assert!(serves_vision(true, &json!({"model_type": "qwen4_exp"})));
    assert!(serves_vision(true, &json!({"model_type": "qwen4_moe"})));
    assert!(!serves_vision(false, &json!({"model_type": "qwen4_moe"})));
}

#[test]
fn should_not_serve_vision_without_a_tower_or_a_model_type() {
    assert!(!serves_vision(false, &json!({"model_type": "qwen3_5_moe"})));
    assert!(serves_vision(true, &json!({})));
}

#[test]
fn should_advertise_formal_reasoning_efforts_for_qwen4_moe_at_root_or_text_config() {
    for qwen4_config in [
        json!({"model_type": "qwen4_moe"}),
        json!({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}),
        json!({"text_config": {"model_type": "qwen4_moe"}}),
    ] {
        assert!(is_qwen4_moe_config(&qwen4_config));
        let (reasoning_efforts, default_effort) = native_reasoning_efforts(&qwen4_config);
        assert_eq!(reasoning_efforts, QWEN4_MOE_REASONING_EFFORTS.to_vec());
        assert_eq!(
            reasoning_efforts,
            vec![
                ReasoningEffort::Off,
                ReasoningEffort::Low,
                ReasoningEffort::High,
                ReasoningEffort::Xhigh,
            ]
        );
        assert_eq!(default_effort, Some(QWEN4_MOE_DEFAULT_REASONING_EFFORT));
        assert_eq!(default_effort, Some(ReasoningEffort::High));
    }
}

#[test]
fn should_omit_formal_reasoning_efforts_for_qwen3_5_and_qwen4_exp_configs() {
    for non_qwen4_moe_config in [
        json!({"model_type": "qwen3_5"}),
        json!({"model_type": "qwen3_5_moe"}),
        json!({"model_type": "qwen3_5_moe_vision"}),
        json!({"model_type": "qwen4_exp"}),
        json!({"model_type": 42}),
        json!({}),
    ] {
        assert!(!is_qwen4_moe_config(&non_qwen4_moe_config));
        let (reasoning_efforts, default_effort) = native_reasoning_efforts(&non_qwen4_moe_config);
        assert!(reasoning_efforts.is_empty());
        assert_eq!(default_effort, None);
    }
}

#[test]
fn should_discover_qwen4_moe_directory_with_formal_reasoning_efforts() {
    let unique_suffix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let temporary_directory = std::env::temp_dir().join(format!(
        "astronomical-qwen4-discovery-test-{}-{unique_suffix}",
        std::process::id()
    ));
    std::fs::create_dir_all(&temporary_directory).expect("temporary model dir should create");

    std::fs::write(
        temporary_directory.join("config.json"),
        r#"{"model_type":"qwen4_moe","text_config":{"max_position_embeddings":1048576}}"#,
    )
    .expect("config.json should write");
    std::fs::write(temporary_directory.join("tiktoken.model"), b"stub")
        .expect("tiktoken.model should write");
    std::fs::write(temporary_directory.join("tokenizer_config.json"), b"{}")
        .expect("tokenizer_config.json should write");
    std::fs::write(
        temporary_directory.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00001-of-00001.safetensors"}}"#,
    )
    .expect("index should write");
    std::fs::write(
        temporary_directory.join("model-00001-of-00001.safetensors"),
        b"01234567",
    )
    .expect("shard should write");

    let discovered_model = crate::families::qwen35::discover_qwen4_hybrid_transitional_model(
        &temporary_directory,
        "Qwen4-35B-A3B",
    )
    .expect("qwen4_moe folder should discover");
    let _ = std::fs::remove_dir_all(&temporary_directory);
    assert_eq!(
        discovered_model.model_family,
        crate::families::qwen35::QWEN4_HYBRID_TRANSITIONAL_MODEL_FAMILY
    );

    let crate::ModelCapabilities::Chat(chat_capabilities) = discovered_model.capabilities else {
        panic!("qwen4_moe must discover as a chat model");
    };
    assert_eq!(
        chat_capabilities.reasoning_efforts,
        QWEN4_MOE_REASONING_EFFORTS.to_vec()
    );
    assert_eq!(
        chat_capabilities.default_reasoning_effort,
        Some(QWEN4_MOE_DEFAULT_REASONING_EFFORT)
    );
}
