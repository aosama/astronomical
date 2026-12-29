//! Unit tests for the name-based module taxonomy. Every expectation below is
//! taken from a name OptiQ documents as having bitten a real conversion.

use super::*;

#[test]
fn should_extract_transformer_block_indices_and_collect_boundary_block_modules() {
    assert_eq!(
        transformer_block_index("model.layers.7.mlp.up_proj"),
        Some(7)
    );
    assert_eq!(
        transformer_block_index("language_model.model.layers.31.self_attn.q_proj"),
        Some(31)
    );
    // A non-numeric segment after an early `layers` must not shadow a later block index.
    assert_eq!(
        transformer_block_index("backbone.layers.norm.layers.7.attn.q_proj"),
        Some(7)
    );
    for outside_block_name in ["model.embed_tokens", "lm_head", "model.norm"] {
        assert_eq!(transformer_block_index(outside_block_name), None);
    }

    let module_names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.self_attn.q_proj",
        "model.layers.2.self_attn.q_proj",
        "model.layers.3.self_attn.q_proj",
        "lm_head",
    ];
    assert_eq!(
        boundary_block_modules(&module_names, 1),
        vec![
            "model.layers.0.self_attn.q_proj",
            "model.layers.3.self_attn.q_proj",
        ]
    );
    // Zero boundary count protects nothing rather than Python's `sorted[-0:]` whole-slice trap.
    assert!(boundary_block_modules(&module_names, 0).is_empty());
}

#[test]
fn should_classify_routers_experts_attention_dense_mlps_and_protected_outside_modules() {
    for (module_name, expected_role) in [
        (
            "model.layers.3.mlp.gate",
            ModuleRole::MixtureOfExpertsRouter,
        ),
        (
            "model.layers.3.mlp.router",
            ModuleRole::MixtureOfExpertsRouter,
        ),
        (
            "model.layers.3.mlp.router.proj",
            ModuleRole::MixtureOfExpertsRouter,
        ),
        ("model.layers.3.mlp.gate_proj", ModuleRole::DenseFeedForward),
        ("model.layers.0.mlp.up_proj", ModuleRole::DenseFeedForward),
        (
            "model.layers.3.mlp.shared_experts.gate_proj",
            ModuleRole::SharedExpert,
        ),
        (
            "model.layers.3.mlp.switch_mlp.gate_proj",
            ModuleRole::RoutedExpert,
        ),
        (
            "model.layers.3.mlp.experts.17.down_proj",
            ModuleRole::RoutedExpert,
        ),
        (
            "model.layers.23.self_attn.o_proj",
            ModuleRole::FullAttentionProjection,
        ),
        (
            "model.layers.22.linear_attn.in_proj_qkv",
            ModuleRole::LinearAttentionProjection,
        ),
        (
            "model.layers.9.mlp.gate.expert_bias",
            ModuleRole::OtherInsideBlock,
        ),
        ("model.embed_tokens", ModuleRole::EmbeddingOrOutputHead),
        ("lm_head", ModuleRole::EmbeddingOrOutputHead),
        ("mtp.fc", ModuleRole::OutsideTransformerBlocks),
    ] {
        assert_eq!(classify_module(module_name), expected_role, "{module_name}");
    }
    assert!(is_always_protected(classify_module("lm_head")));
}

#[test]
fn should_distinguish_non_language_tower_root_tensors_from_language_tensors() {
    for tower_tensor_name in [
        "vision_tower.blocks.0.attn.qkv.weight",
        "vision_tower.pos_embed.weight",
        "model.visual.merger.mlp.0.weight",
        "audio_tower.layers.3.fc1.weight",
    ] {
        assert!(is_non_language_tower_tensor(tower_tensor_name));
    }
    for language_or_empty_name in [
        "language_model.model.layers.0.mlp.up_proj.weight",
        "model.layers.0.visual_gate.weight",
        "",
    ] {
        assert!(!is_non_language_tower_tensor(language_or_empty_name));
    }
}
