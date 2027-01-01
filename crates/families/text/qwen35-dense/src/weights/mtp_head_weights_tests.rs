use std::collections::BTreeSet;
use std::path::Path;

use qwen_format::frozen_config_test_support::{
    frozen_dense_qwen3_6_config, frozen_ornith_1_0_config,
};
use serde_json::{Value, json};

use super::{DenseMtpHeadLoadError, locate_dense_mtp_head, refuse_unexpected_head_tensors};
use crate::artifact::dense_mtp_head_sidecar::{
    DenseMtpHeadSidecar, DenseMtpHeadSidecarError, dense_mtp_head_tensor_profiles,
};
use crate::artifact::dense_mtp_head_test_support::dense_mtp_head_config_document;

fn header_only_safetensors(tensor_names: &[&str]) -> Vec<u8> {
    let mut header_entries = serde_json::Map::new();
    for (index, name) in tensor_names.iter().enumerate() {
        header_entries.insert(
            (*name).to_owned(),
            json!({"dtype": "F16", "shape": [1], "data_offsets": [index * 2, index * 2 + 2]}),
        );
    }
    let header_bytes = Value::Object(header_entries).to_string().into_bytes();
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend(header_bytes);
    file_bytes.extend(std::iter::repeat_n(0_u8, tensor_names.len() * 2));
    file_bytes
}

fn write_head(model_directory: &Path, config: &[u8], tensor_names: &[&str]) {
    let head_dir = model_directory.join("mtp");
    std::fs::create_dir_all(&head_dir).expect("head dir creates");
    std::fs::write(head_dir.join("config.json"), config).expect("head config writes");
    std::fs::write(
        head_dir.join("model.safetensors"),
        header_only_safetensors(tensor_names),
    )
    .expect("head weights write");
}

#[test]
fn should_find_no_head_where_the_pack_ships_none() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(
        locate_dense_mtp_head(&frozen_dense_qwen3_6_config(), dir.path())
            .expect("missing head is not an error")
            .is_none()
    );
}

#[test]
fn should_locate_a_fitting_head_and_refuse_unexpected_layers() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = dense_mtp_head_config_document(&frozen_dense_qwen3_6_config());
    write_head(dir.path(), config.to_string().as_bytes(), &["fc.weight"]);
    let located = locate_dense_mtp_head(&frozen_dense_qwen3_6_config(), dir.path())
        .expect("fitting head locates")
        .expect("head present");
    assert!(located.shipped_tensor_names.contains("fc.weight"));

    let head_config = DenseMtpHeadSidecar {
        quantization_bits: 4,
        quantization_group_size: 64,
    }
    .head_config(&frozen_dense_qwen3_6_config());
    let profiles = dense_mtp_head_tensor_profiles(&head_config).expect("profiles list");
    let mut names: BTreeSet<String> = profiles.iter().map(|p| p.name.clone()).collect();
    names.insert("layers.1.input_layernorm.weight".to_owned());
    assert!(refuse_unexpected_head_tensors(&names, &profiles).is_err());
}

#[test]
fn should_refuse_mismatched_and_non_dense_heads() {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut bad_config = dense_mtp_head_config_document(&frozen_dense_qwen3_6_config());
    bad_config["text_config"]["vocab_size"] = json!(1024);
    write_head(
        dir.path(),
        bad_config.to_string().as_bytes(),
        &["fc.weight"],
    );
    assert!(matches!(
        locate_dense_mtp_head(&frozen_dense_qwen3_6_config(), dir.path()),
        Err(DenseMtpHeadLoadError::Configuration(
            DenseMtpHeadSidecarError::ModelMismatch {
                field: "vocab_size",
                ..
            }
        ))
    ));

    let moe_dir = tempfile::tempdir().expect("tempdir");
    let moe_config = frozen_ornith_1_0_config();
    write_head(
        moe_dir.path(),
        dense_mtp_head_config_document(&moe_config)
            .to_string()
            .as_bytes(),
        &["fc.weight"],
    );
    assert!(
        locate_dense_mtp_head(&moe_config, moe_dir.path())
            .expect("non-dense model ignores dense mtp")
            .is_none()
    );
}
