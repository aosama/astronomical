use std::collections::BTreeSet;

use crate::qwen3_5_core::artifacts::Qwen3_5ShardIndex;
use crate::qwen3_5_core::artifacts::shard_index_test_support::{
    SYNTHETIC_EMBEDDING_TENSOR_NAME as EMBEDDING_TENSOR_NAME, synthetic_shard_index,
};
use crate::qwen3_5_core::frozen_config_test_support::{
    frozen_dense_qwen3_6_config, frozen_ornith_1_0_config,
};
use crate::qwen3_5_core::qwen4_exp_config_test_support::frozen_flash_next_config;

use super::fused_head_shard_file_names;

/// Tiel Coder's layout: the head's tensors spread over two of the model's
/// own weight files.
fn index_with_a_fused_head() -> Qwen3_5ShardIndex {
    synthetic_shard_index(&[
        (EMBEDDING_TENSOR_NAME, "model-00001-of-00002.safetensors"),
        (
            "language_model.mtp.fc.weight",
            "model-00001-of-00002.safetensors",
        ),
        (
            "language_model.mtp.norm.weight",
            "model-00002-of-00002.safetensors",
        ),
    ])
}

#[test]
fn should_name_every_weight_file_that_holds_part_of_the_head() {
    let head_shard_file_names =
        fused_head_shard_file_names(&frozen_ornith_1_0_config(), &index_with_a_fused_head())
            .expect("a mixture-of-experts model with a fused head hosts it");
    assert_eq!(
        head_shard_file_names,
        BTreeSet::from([
            "model-00001-of-00002.safetensors".to_owned(),
            "model-00002-of-00002.safetensors".to_owned(),
        ])
    );
}

#[test]
fn should_find_no_head_when_the_index_names_none() {
    let index_without_a_head =
        synthetic_shard_index(&[(EMBEDDING_TENSOR_NAME, "model-00001-of-00001.safetensors")]);
    assert_eq!(
        fused_head_shard_file_names(&frozen_ornith_1_0_config(), &index_without_a_head),
        None
    );
}

#[test]
fn should_leave_a_dense_model_to_its_own_kind_of_head() {
    assert_eq!(
        fused_head_shard_file_names(&frozen_dense_qwen3_6_config(), &index_with_a_fused_head()),
        None
    );
}

#[test]
fn should_leave_a_flash_next_model_to_its_own_kind_of_head() {
    assert_eq!(
        fused_head_shard_file_names(&frozen_flash_next_config(), &index_with_a_fused_head()),
        None
    );
}
