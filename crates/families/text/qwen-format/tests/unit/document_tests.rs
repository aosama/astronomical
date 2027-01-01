use qwen_format::configuration::Qwen3_5FeedForwardArchitecture;
use qwen_format::quantizations::mlx_quantization::document::{
    MlxQuantizationDocument, ModuleQuantizationProfile, QuantizationConfigSource,
};

struct StubQuantizationConfigSource;

impl QuantizationConfigSource for StubQuantizationConfigSource {
    fn layer_count(&self) -> u32 {
        1
    }

    fn decoder_layer_is_full_attention(&self, _decoder_layer_index: usize) -> bool {
        true
    }
}

#[test]
fn should_canonicalize_bare_and_unified_override_keys_to_executable_namespaces() {
    let document: MlxQuantizationDocument = serde_json::from_str(
        r#"{
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "lm_head": {"group_size": 64, "bits": 8},
            "model.embed_tokens": {"group_size": 64, "bits": 8},
            "model.norm": false,
            "model.hyper_connection_mixer.input_mix_weight_down": {"group_size": 64, "bits": 8},
            "model.layers.0.mlp.switch_mlp.down_proj": {"group_size": 64, "bits": 5},
            "model.language_model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 8},
            "model.visual.blocks.0.attn.qkv": {"group_size": 64, "bits": 8},
            "model.vision_tower.blocks.1.attn.qkv": false,
            "mtp.fc_embedding": {"group_size": 64, "bits": 8}
        }"#,
    )
    .expect("bare and unified override document should deserialize");

    let resolved_module_profiles = document
        .validate(
            &StubQuantizationConfigSource,
            Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
        )
        .expect("bare and unified override document should validate");

    assert_eq!(
        resolved_module_profiles.get("language_model.lm_head"),
        Some(&ModuleQuantizationProfile::affine(8, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("language_model.model.embed_tokens"),
        Some(&ModuleQuantizationProfile::affine(8, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("language_model.model.norm"),
        Some(&ModuleQuantizationProfile::unquantized())
    );
    assert_eq!(
        resolved_module_profiles
            .get("language_model.model.hyper_connection_mixer.input_mix_weight_down"),
        Some(&ModuleQuantizationProfile::affine(8, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("language_model.model.layers.0.mlp.switch_mlp.down_proj"),
        Some(&ModuleQuantizationProfile::affine(5, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("language_model.model.layers.0.self_attn.q_proj"),
        Some(&ModuleQuantizationProfile::affine(8, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj"),
        Some(&ModuleQuantizationProfile::affine(4, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("vision_tower.blocks.0.attn.qkv"),
        Some(&ModuleQuantizationProfile::affine(8, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("vision_tower.blocks.1.attn.qkv"),
        Some(&ModuleQuantizationProfile::unquantized())
    );
    assert_eq!(
        resolved_module_profiles.get("mtp.fc_embedding"),
        Some(&ModuleQuantizationProfile::affine(8, 64))
    );
}

#[test]
fn should_accept_identical_bare_and_prefixed_overrides_and_loader_flags() {
    let document: MlxQuantizationDocument = serde_json::from_str(
        r#"{
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "lm_head": {"group_size": 64, "bits": 8},
            "language_model.lm_head": {"group_size": 64, "bits": 8},
            "model.layers.0.self_attn.v_proj": true
        }"#,
    )
    .expect("identical duplicate and loader-flag document should deserialize");

    let resolved_module_profiles = document
        .validate(
            &StubQuantizationConfigSource,
            Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
        )
        .expect("identical bare and prefixed overrides should validate");

    assert_eq!(
        resolved_module_profiles.get("language_model.lm_head"),
        Some(&ModuleQuantizationProfile::affine(8, 64))
    );
    assert_eq!(
        resolved_module_profiles.get("language_model.model.layers.0.self_attn.v_proj"),
        Some(&ModuleQuantizationProfile::affine(4, 64))
    );
}

#[test]
fn should_reject_conflicting_or_invalid_bare_quantization_overrides() {
    let conflicting_document: MlxQuantizationDocument = serde_json::from_str(
        r#"{
            "group_size": 64,
            "bits": 4,
            "mode": "affine",
            "lm_head": {"group_size": 64, "bits": 8},
            "language_model.lm_head": {"group_size": 64, "bits": 6}
        }"#,
    )
    .expect("conflicting quantization document should deserialize");

    let validation_error = conflicting_document
        .validate(
            &StubQuantizationConfigSource,
            Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
        )
        .expect_err("conflicting bare and prefixed overrides must fail closed");
    assert!(
        validation_error
            .to_string()
            .contains("language_model.lm_head")
    );

    for invalid_override_json in [
        r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": {"group_size": 64, "bits": 7}}"#,
        r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": {"group_size": 48, "bits": 8}}"#,
    ] {
        let invalid_document: MlxQuantizationDocument = serde_json::from_str(invalid_override_json)
            .expect("invalid-parameter document should deserialize");
        assert!(
            invalid_document
                .validate(
                    &StubQuantizationConfigSource,
                    Qwen3_5FeedForwardArchitecture::MixtureOfExperts,
                )
                .is_err(),
            "unsupported bare override parameters must fail closed: {invalid_override_json}"
        );
    }
}

#[test]
fn should_reject_unsupported_override_modes_and_malformed_entries() {
    for invalid_document_json in [
        r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": {"mode": "jangtq2", "bits": 2, "rotation": "hadamard32"}}"#,
        r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": {"mode": "unknown", "bits": 4, "group_size": 64}}"#,
        r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": {"mode": 4, "bits": 4, "group_size": 64}}"#,
        r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": {"bits": 4}}"#,
        r#"{"group_size": 64, "bits": 4, "mode": "affine", "lm_head": 4}"#,
    ] {
        assert!(
            serde_json::from_str::<MlxQuantizationDocument>(invalid_document_json).is_err(),
            "malformed or unsupported override entry must fail closed: {invalid_document_json}"
        );
    }
}
