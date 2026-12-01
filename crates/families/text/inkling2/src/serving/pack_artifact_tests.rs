use std::path::PathBuf;

use text_generation::generation_loop::serving_artifact::TextServingArtifact;

use super::ValidatedInkling2Artifact;
use crate::pack::UnservablePack;

/// The published pack's `config.json`, without its drafter section.
const PACK_CONFIG: &str = include_str!("../fixtures/pack_config.json");

/// A folder holding `config_text` and two stand-in weight files of three
/// and four bytes. The caller removes it.
fn pack_folder(folder_name: &str, config_text: &str) -> PathBuf {
    let pack_directory = std::env::temp_dir().join(format!(
        "inkling2-artifact-{folder_name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&pack_directory).expect("the pack folder is created");
    std::fs::write(pack_directory.join("config.json"), config_text).expect("config is written");
    std::fs::write(
        pack_directory.join("model-00001-of-00002.safetensors"),
        [0_u8; 3],
    )
    .expect("a weight file is written");
    std::fs::write(
        pack_directory.join("model-00002-of-00002.safetensors"),
        [0_u8; 4],
    )
    .expect("a weight file is written");
    pack_directory
}

fn validated(
    folder_name: &str,
    config_text: &str,
) -> Result<ValidatedInkling2Artifact, UnservablePack> {
    let pack_directory = pack_folder(folder_name, config_text);
    let validation =
        ValidatedInkling2Artifact::validate(&pack_directory, "publisher/pack", vec![7, 9]);
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    validation
}

#[test]
fn should_read_the_packs_limits_and_weight_files() {
    let artifact = validated("complete", PACK_CONFIG).expect("the pack validates");
    assert_eq!(artifact.model_id(), "publisher/pack");
    assert_eq!(artifact.maximum_position_count(), 1_048_576);
    assert_eq!(artifact.vocabulary_size(), 200_058);
    assert_eq!(artifact.end_of_sequence_token_ids(), &[7, 9]);
    assert_eq!(artifact.shard_count(), 2);
    assert_eq!(artifact.total_payload_bytes(), 7);
    // The published pack has a tower, so its picture rows are kept, each a
    // row of the language model's width.
    let picture_contract = artifact
        .persistent_visual_embedding_model_contract()
        .expect("a pack with a tower keeps its picture rows");
    assert_eq!(picture_contract.visual_embedding_hidden_size(), 2304);
}

#[test]
fn should_keep_no_picture_rows_for_a_text_only_pack() {
    let mut config: serde_json::Value = serde_json::from_str(PACK_CONFIG).expect("JSON");
    config
        .as_object_mut()
        .expect("an object")
        .remove("vision_config");
    let pack_directory = pack_folder("text-only", &config.to_string());
    let artifact = ValidatedInkling2Artifact::validate(&pack_directory, "publisher/pack", vec![1]);
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    assert!(
        artifact
            .expect("the pack is served")
            .persistent_visual_embedding_model_contract()
            .is_none()
    );
}

#[test]
fn should_reserve_the_growing_keys_and_values_of_the_whole_context_slots() {
    let artifact = validated("reservation", PACK_CONFIG).expect("the pack validates");
    // Eight whole-context slots, keys and values, 8 heads of 128, two bytes an element.
    let bytes_per_token = 8 * 2 * 8 * 128 * 2;
    assert_eq!(
        artifact.context_memory_reservation_bytes(1),
        Some(bytes_per_token)
    );
    assert_eq!(artifact.context_memory_reservation_bytes(0), Some(0));
    assert_eq!(artifact.context_memory_reservation_bytes(usize::MAX), None);
}

#[test]
fn should_refuse_a_folder_without_a_readable_config() {
    let refusal = validated("unreadable", "not json").expect_err("the pack is refused");
    assert_eq!(refusal.refusals.len(), 1);
}

#[test]
fn should_refuse_a_variable_loop_and_a_pack_without_a_context_length() {
    let mut variable_loop: serde_json::Value =
        serde_json::from_str(PACK_CONFIG).expect("the fixture is JSON");
    variable_loop["text_config"]["loop_config"]["is_varloop"] = serde_json::json!(true);
    let refusal = validated("variable", &variable_loop.to_string()).expect_err("refused");
    assert!(!refusal.refusals.is_empty());
    let mut no_context: serde_json::Value =
        serde_json::from_str(PACK_CONFIG).expect("the fixture is JSON");
    no_context["text_config"]
        .as_object_mut()
        .expect("the text config is an object")
        .remove("model_max_length");
    let refusal = validated("no-context", &no_context.to_string()).expect_err("refused");
    assert!(!refusal.refusals.is_empty());
}
