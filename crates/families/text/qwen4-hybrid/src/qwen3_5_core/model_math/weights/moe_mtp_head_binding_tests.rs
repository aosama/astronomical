use std::collections::BTreeSet;

use super::refuse_unexpected_head_tensors;
use crate::qwen3_5_core::artifacts::moe_mtp_head_tensor_spec::moe_mtp_head_tensor_profiles;
use crate::qwen3_5_core::frozen_config_test_support::frozen_ornith_1_0_config;

fn head_tensor_profiles() -> Vec<crate::qwen3_5_core::TensorProfile> {
    moe_mtp_head_tensor_profiles(&frozen_ornith_1_0_config())
        .expect("the head's tensors should list")
}

fn profile_names(profiles: &[crate::qwen3_5_core::TensorProfile]) -> BTreeSet<String> {
    profiles
        .iter()
        .map(|profile| profile.name.clone())
        .collect()
}

#[test]
fn should_accept_an_index_naming_exactly_the_heads_tensors() {
    let profiles = head_tensor_profiles();
    refuse_unexpected_head_tensors(&profile_names(&profiles), &profiles)
        .expect("the head's own tensors are accepted");
}

/// A second decoder layer is a head of another shape, which this engine
/// would misread by binding only its first layer.
#[test]
fn should_refuse_an_index_with_a_second_head_layer() {
    let profiles = head_tensor_profiles();
    let mut indexed_names = profile_names(&profiles);
    indexed_names.insert("language_model.mtp.layers.1.input_layernorm.weight".to_owned());
    let refusal = refuse_unexpected_head_tensors(&indexed_names, &profiles)
        .expect_err("a second layer must be refused");
    assert!(
        refusal
            .to_string()
            .contains("language_model.mtp.layers.1.input_layernorm.weight")
    );
}

#[test]
fn should_leave_a_missing_head_tensor_to_binding() {
    let profiles = head_tensor_profiles();
    let mut indexed_names = profile_names(&profiles);
    indexed_names.remove("language_model.mtp.norm.weight");
    refuse_unexpected_head_tensors(&indexed_names, &profiles)
        .expect("missing tensors are refused when each is bound, not here");
}
