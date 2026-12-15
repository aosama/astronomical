//! Which settings the configuration response marks as unavailable, by where
//! the instance keeps its state.

use std::fs;
use std::path::PathBuf;

use config::{AstronomicalInstancePaths, AstronomicalRuntimeInstance};
use tempfile::tempdir;

use super::{artifact_default_temperature_for_observatory, unavailable_settings};

#[test]
fn should_mark_only_the_folder_settings_unavailable_for_a_sandboxed_instance() {
    let group_container_paths = AstronomicalInstancePaths::for_application_group_container(
        PathBuf::from("/Users/example/Library/Group Containers/TEAM123456.astronomical"),
        AstronomicalRuntimeInstance::Stable,
    );

    assert_eq!(
        unavailable_settings(&group_container_paths),
        [
            "runtime.model_directories",
            "runtime.model_download_directory",
            "runtime.neural_engine_program_directory",
        ]
    );
}

#[test]
fn should_mark_nothing_unavailable_for_a_direct_instance() {
    let direct_paths = AstronomicalInstancePaths::for_home_directory(
        PathBuf::from("/Users/example"),
        AstronomicalRuntimeInstance::Stable,
    );

    assert!(unavailable_settings(&direct_paths).is_empty());
}

#[test]
fn should_mark_nothing_unavailable_for_a_caller_chosen_state_directory() {
    let custom_paths = AstronomicalInstancePaths::for_state_directory(
        PathBuf::from("/somewhere/else"),
        AstronomicalRuntimeInstance::Development,
    );

    assert!(unavailable_settings(&custom_paths).is_empty());
}

#[test]
fn should_default_nested_qwen4_moe_checkpoints_to_0_7_and_preserve_custom_temperatures() {
    let nested_qwen4_directory = tempdir().expect("temp dir for nested qwen4");
    fs::write(
        nested_qwen4_directory.path().join("config.json"),
        r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#,
    )
    .expect("write config.json");
    assert_eq!(
        artifact_default_temperature_for_observatory(nested_qwen4_directory.path()),
        Some(0.7),
        "missing generation_config.json should default to 0.7"
    );

    fs::write(
        nested_qwen4_directory.path().join("generation_config.json"),
        r#"{"temperature":1.0}"#,
    )
    .expect("write stock generation_config.json");
    assert_eq!(
        artifact_default_temperature_for_observatory(nested_qwen4_directory.path()),
        Some(0.7),
        "stock 1.0 temperature should default to 0.7"
    );

    fs::write(
        nested_qwen4_directory.path().join("generation_config.json"),
        r#"{"temperature":0.6}"#,
    )
    .expect("write custom generation_config.json");
    assert_eq!(
        artifact_default_temperature_for_observatory(nested_qwen4_directory.path()),
        Some(0.6),
        "custom authored non-1.0 temperature should be preserved"
    );
}

#[test]
fn should_not_report_qwen4_default_temperature_for_non_qwen4_models() {
    let other_model_directory = tempdir().expect("temp dir for non-qwen4");
    fs::write(
        other_model_directory.path().join("config.json"),
        r#"{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text"}}"#,
    )
    .expect("write non-qwen4 config.json");
    assert_eq!(
        artifact_default_temperature_for_observatory(other_model_directory.path()),
        None
    );
}
