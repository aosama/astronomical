use std::collections::BTreeSet;

use crate::qwen3_5_core::configuration::Qwen3_5Config;
use crate::qwen3_5_core::frozen_config_test_support::frozen_ornith_1_0_config;

use super::moe_mtp_head_tensor_profiles;

/// The `language_model.mtp.*` tensor names of Tiel Coder's oQ6e-MTP index:
/// the fusion projection and the router are stored unquantized.
const PUBLISHED_HEAD_TENSOR_NAMES: [&str; 42] = [
    "language_model.mtp.fc.weight",
    "language_model.mtp.layers.0.input_layernorm.weight",
    "language_model.mtp.layers.0.mlp.gate.weight",
    "language_model.mtp.layers.0.mlp.shared_expert.down_proj.biases",
    "language_model.mtp.layers.0.mlp.shared_expert.down_proj.scales",
    "language_model.mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "language_model.mtp.layers.0.mlp.shared_expert.gate_proj.biases",
    "language_model.mtp.layers.0.mlp.shared_expert.gate_proj.scales",
    "language_model.mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "language_model.mtp.layers.0.mlp.shared_expert.up_proj.biases",
    "language_model.mtp.layers.0.mlp.shared_expert.up_proj.scales",
    "language_model.mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "language_model.mtp.layers.0.mlp.shared_expert_gate.biases",
    "language_model.mtp.layers.0.mlp.shared_expert_gate.scales",
    "language_model.mtp.layers.0.mlp.shared_expert_gate.weight",
    "language_model.mtp.layers.0.mlp.switch_mlp.down_proj.biases",
    "language_model.mtp.layers.0.mlp.switch_mlp.down_proj.scales",
    "language_model.mtp.layers.0.mlp.switch_mlp.down_proj.weight",
    "language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.biases",
    "language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.scales",
    "language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
    "language_model.mtp.layers.0.mlp.switch_mlp.up_proj.biases",
    "language_model.mtp.layers.0.mlp.switch_mlp.up_proj.scales",
    "language_model.mtp.layers.0.mlp.switch_mlp.up_proj.weight",
    "language_model.mtp.layers.0.post_attention_layernorm.weight",
    "language_model.mtp.layers.0.self_attn.k_norm.weight",
    "language_model.mtp.layers.0.self_attn.k_proj.biases",
    "language_model.mtp.layers.0.self_attn.k_proj.scales",
    "language_model.mtp.layers.0.self_attn.k_proj.weight",
    "language_model.mtp.layers.0.self_attn.o_proj.biases",
    "language_model.mtp.layers.0.self_attn.o_proj.scales",
    "language_model.mtp.layers.0.self_attn.o_proj.weight",
    "language_model.mtp.layers.0.self_attn.q_norm.weight",
    "language_model.mtp.layers.0.self_attn.q_proj.biases",
    "language_model.mtp.layers.0.self_attn.q_proj.scales",
    "language_model.mtp.layers.0.self_attn.q_proj.weight",
    "language_model.mtp.layers.0.self_attn.v_proj.biases",
    "language_model.mtp.layers.0.self_attn.v_proj.scales",
    "language_model.mtp.layers.0.self_attn.v_proj.weight",
    "language_model.mtp.norm.weight",
    "language_model.mtp.pre_fc_norm_embedding.weight",
    "language_model.mtp.pre_fc_norm_hidden.weight",
];

fn published_head_config() -> Qwen3_5Config {
    let mut head_config = frozen_ornith_1_0_config();
    let published_names = PUBLISHED_HEAD_TENSOR_NAMES
        .iter()
        .map(|tensor_name| (*tensor_name).to_owned())
        .collect::<BTreeSet<_>>();
    head_config.resolve_unquantized_modules_from_shard_index(&published_names);
    head_config
}

fn profile_names(head_config: &Qwen3_5Config) -> BTreeSet<String> {
    moe_mtp_head_tensor_profiles(head_config)
        .expect("the head's profiles build")
        .into_iter()
        .map(|tensor_profile| tensor_profile.name)
        .collect()
}

#[test]
fn should_describe_exactly_the_published_head_tensors() {
    let expected_names = PUBLISHED_HEAD_TENSOR_NAMES
        .iter()
        .map(|tensor_name| (*tensor_name).to_owned())
        .collect::<BTreeSet<_>>();
    assert_eq!(profile_names(&published_head_config()), expected_names);
}

#[test]
fn should_expect_affine_companions_when_the_fusion_projection_is_quantized() {
    let names = profile_names(&frozen_ornith_1_0_config());
    assert!(names.contains("language_model.mtp.fc.scales"));
    assert!(names.contains("language_model.mtp.fc.biases"));
}

#[test]
fn should_stack_the_routed_experts_over_every_expert_of_the_model() {
    let head_config = published_head_config();
    let expert_gate_profile = moe_mtp_head_tensor_profiles(&head_config)
        .expect("the head's profiles build")
        .into_iter()
        .find(|tensor_profile| {
            tensor_profile.name == "language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.weight"
        })
        .expect("the routed experts' gate projection is described");
    assert_eq!(
        expert_gate_profile.shape[0],
        head_config.expert_count() as usize
    );
}
