use std::path::Path;

use super::{ColdMacosFileCache, development_model_directory, weight_file_paths};

fn write_file(path: &Path, contents: &[u8]) {
    std::fs::create_dir_all(path.parent().expect("a parent folder")).expect("the folder is made");
    std::fs::write(path, contents).expect("the file is written");
}

#[test]
fn should_list_every_weight_file_including_a_bundled_drafter_s_and_nothing_else() {
    let model_directory = tempfile::tempdir().expect("a temporary folder");
    write_file(
        &model_directory.path().join("model-00002.safetensors"),
        b"b",
    );
    write_file(
        &model_directory.path().join("model-00001.safetensors"),
        b"a",
    );
    write_file(
        &model_directory.path().join("drafter/model.safetensors"),
        b"d",
    );
    write_file(&model_directory.path().join("experts.atlas"), b"e");
    write_file(&model_directory.path().join("config.json"), b"{}");
    write_file(&model_directory.path().join("tokenizer.json"), b"{}");

    let found_paths = weight_file_paths(model_directory.path()).expect("the folder lists");

    let relative_names: Vec<String> = found_paths
        .iter()
        .map(|path| {
            path.strip_prefix(model_directory.path())
                .expect("inside the model folder")
                .display()
                .to_string()
        })
        .collect();
    assert_eq!(
        relative_names,
        [
            "drafter/model.safetensors",
            "experts.atlas",
            "model-00001.safetensors",
            "model-00002.safetensors"
        ]
    );
}

#[test]
fn should_refuse_to_start_on_a_folder_without_weights_or_one_that_does_not_exist() {
    let empty_directory = tempfile::tempdir().expect("a temporary folder");
    write_file(&empty_directory.path().join("config.json"), b"{}");
    let refusal = ColdMacosFileCache::start(empty_directory.path())
        .err()
        .expect("nothing to keep cold");
    assert!(refusal.contains("holds no weight files"), "{refusal}");

    let missing_directory = empty_directory.path().join("missing");
    assert!(ColdMacosFileCache::start(&missing_directory).is_err());
}

#[test]
fn should_sweep_until_finished_and_stop_when_dropped() {
    let model_directory = tempfile::tempdir().expect("a temporary folder");
    write_file(
        &model_directory.path().join("model.safetensors"),
        &[7_u8; 64 * 1024],
    );

    let sweeper = ColdMacosFileCache::start(model_directory.path()).expect("the sweeper starts");
    std::thread::sleep(std::time::Duration::from_millis(60));
    assert!(sweeper.finish() >= 1, "a running sweeper sweeps");

    let dropped_sweeper =
        ColdMacosFileCache::start(model_directory.path()).expect("the sweeper starts again");
    drop(dropped_sweeper);
    // The file is still whole after the sweeps: only cached pages go.
    let weights =
        std::fs::read(model_directory.path().join("model.safetensors")).expect("the weights read");
    assert_eq!(weights.len(), 64 * 1024);
    assert!(weights.iter().all(|byte| *byte == 7));
}

#[test]
fn should_find_a_model_in_the_development_models_folder_by_its_id() {
    let home_directory = tempfile::tempdir().expect("a temporary home");
    let models_directory = home_directory.path().join(".astronomical-dev/models");
    std::fs::create_dir_all(models_directory.join("publisher-a/Some-Model-4bit"))
        .expect("the model folder is made");
    std::fs::create_dir_all(models_directory.join("publisher-b/Other-Model"))
        .expect("the other folder is made");

    assert_eq!(
        development_model_directory(home_directory.path(), "Some-Model-4bit"),
        Some(models_directory.join("publisher-a/Some-Model-4bit"))
    );
    assert_eq!(
        development_model_directory(home_directory.path(), "Missing-Model"),
        None
    );
    let no_models_home = tempfile::tempdir().expect("a home without models");
    assert_eq!(
        development_model_directory(no_models_home.path(), "Some-Model-4bit"),
        None
    );
}

#[test]
fn should_find_a_model_across_configured_runtime_model_directories() {
    let home_directory = tempfile::tempdir().expect("a temporary home");
    let shared_models_directory = home_directory.path().join("shared-models");
    let expected_model_directory = shared_models_directory.join("org-a/Shared-Model-4bit");
    std::fs::create_dir_all(&expected_model_directory).expect("shared model folder is made");
    let config_json = serde_json::json!({
        "runtime": {
            "model_directories": [
                "~/missing-models",
                "~/shared-models"
            ]
        }
    });
    write_file(
        &home_directory.path().join(".astronomical-dev/config.json"),
        config_json.to_string().as_bytes(),
    );

    assert_eq!(
        development_model_directory(home_directory.path(), "Shared-Model-4bit"),
        Some(expected_model_directory)
    );
    assert_eq!(
        development_model_directory(home_directory.path(), "Not-Present"),
        None
    );
}
