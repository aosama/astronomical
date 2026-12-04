//! An explicit idle-unload default must not look like a new configuration.

use super::config_reload_tests::sample_resolved_config;
use crate::{ConfigReloadDecision, ConfigReloadDiff};

const OMITTED_IDLE_UNLOAD_DOCUMENT: &str = r#"{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{"model_directories":[]}}"#;

fn document_with_idle_unload(idle_unload_seconds: u64) -> String {
    format!(
        r#"{{"$schema":"./astronomical-config.schema.json","schema_version":1,"runtime":{{"model_directories":[],"idle_model_unload_seconds":{idle_unload_seconds}}}}}"#
    )
}

fn generation_of_document(document: &str) -> String {
    let home_directory = tempfile::tempdir().expect("temporary home should be created");
    let config_directory = home_directory.path().join(".astronomical");
    std::fs::create_dir_all(&config_directory).expect("config directory should be created");
    std::fs::write(config_directory.join("config.json"), document)
        .expect("config file should be written");
    config::AstronomicalConfig::load_from_home_directory(home_directory.path())
        .expect("config should load")
        .generation()
        .to_owned()
}

#[test]
fn should_not_replace_the_worker_when_idle_unload_is_saved_at_its_default() {
    let omitted_generation = generation_of_document(OMITTED_IDLE_UNLOAD_DOCUMENT);
    let explicit_default_generation = generation_of_document(&document_with_idle_unload(60));
    assert_eq!(omitted_generation, explicit_default_generation);

    let mut current = sample_resolved_config();
    current.configuration_generation = omitted_generation.clone();
    current.idle_model_unload_seconds = 60;
    let mut candidate = current.clone();
    candidate.configuration_generation = explicit_default_generation;

    let decision = ConfigReloadDiff::compare(&current, &candidate);

    assert!(matches!(
        decision,
        ConfigReloadDecision::NoWorkerRestart { ref reloaded_fields, .. }
            if reloaded_fields.is_empty()
    ));
}

#[test]
fn should_give_a_new_generation_when_idle_unload_leaves_its_default() {
    let omitted_generation = generation_of_document(OMITTED_IDLE_UNLOAD_DOCUMENT);
    let explicit_zero_generation = generation_of_document(&document_with_idle_unload(0));
    assert_ne!(omitted_generation, explicit_zero_generation);

    let mut current = sample_resolved_config();
    current.configuration_generation = omitted_generation;
    current.idle_model_unload_seconds = 60;
    let mut candidate = current.clone();
    candidate.configuration_generation = explicit_zero_generation;
    candidate.idle_model_unload_seconds = 0;

    let decision = ConfigReloadDiff::compare(&current, &candidate);

    assert!(matches!(
        decision,
        ConfigReloadDecision::NoWorkerRestart { ref reloaded_fields, .. }
            if reloaded_fields == &["idle_model_unload_seconds".to_owned()]
    ));
}
