use crate::artifact_validation::{TensorInventory, TensorSemanticRole};

use super::super::shard_index_test_support::{
    SYNTHETIC_EMBEDDING_TENSOR_NAME as EMBEDDING_TENSOR_NAME, synthetic_shard_index,
};
use super::build_index_tensor_inventory;

const LANGUAGE_SHARD: &str = "model-00001-of-00002.safetensors";

fn inventory_of(weight_map: &[(&str, &str)]) -> TensorInventory {
    build_index_tensor_inventory(&synthetic_shard_index(weight_map))
        .expect("the inventory should build")
}

fn role_of(inventory: &TensorInventory, tensor_name: &str) -> Option<TensorSemanticRole> {
    inventory
        .locations()
        .find(|location| location.canonical_name() == tensor_name)
        .map(|location| location.semantic_role())
}

#[test]
fn should_declare_a_fused_head_in_a_language_shard_as_auxiliary() {
    let inventory = inventory_of(&[
        (EMBEDDING_TENSOR_NAME, LANGUAGE_SHARD),
        ("language_model.mtp.fc.weight", LANGUAGE_SHARD),
    ]);
    assert_eq!(
        role_of(&inventory, "language_model.mtp.fc.weight"),
        Some(TensorSemanticRole::Auxiliary)
    );
    assert_eq!(
        role_of(&inventory, EMBEDDING_TENSOR_NAME),
        Some(TensorSemanticRole::Target)
    );
}

#[test]
fn should_give_a_head_only_shard_a_source_of_its_own() {
    let inventory = inventory_of(&[
        (EMBEDDING_TENSOR_NAME, LANGUAGE_SHARD),
        ("language_model.mtp.norm.weight", "model-mtp.safetensors"),
    ]);
    let head_source = inventory
        .locations()
        .find(|location| location.canonical_name() == "language_model.mtp.norm.weight")
        .map(|location| location.source_id())
        .expect("the head's tensor is declared");
    let language_source = inventory
        .locations()
        .find(|location| location.canonical_name() == EMBEDDING_TENSOR_NAME)
        .map(|location| location.source_id())
        .expect("the language tensor is declared");
    assert_ne!(head_source, language_source);
}

#[test]
fn should_declare_no_head_when_the_index_names_none() {
    let inventory = inventory_of(&[(EMBEDDING_TENSOR_NAME, LANGUAGE_SHARD)]);
    assert!(
        inventory
            .locations()
            .all(|location| location.semantic_role() != TensorSemanticRole::Auxiliary)
    );
}
