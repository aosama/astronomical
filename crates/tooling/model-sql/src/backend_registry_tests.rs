use std::fs;

use crate::backend_registry::resolve_backend_for_model;
use crate::error::ModelSqlError;

#[test]
fn should_resolve_qwen4_backend_for_top_level_and_nested_text_config() {
    let temp = tempfile::tempdir().expect("tempdir should exist");
    fs::write(
        temp.path().join("config.json"),
        r#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen4_moe"}}"#,
    )
    .expect("config should write");

    let backend = resolve_backend_for_model(temp.path()).expect("qwen4 backend should resolve");
    assert_eq!(backend.family_name(), "qwen4");
}

#[test]
fn should_reject_missing_directory_invalid_json_and_unsupported_architecture() {
    let temp = tempfile::tempdir().expect("tempdir should exist");
    let missing = temp.path().join("does-not-exist");
    assert!(matches!(
        resolve_backend_for_model(&missing),
        Err(ModelSqlError::MissingModelDirectory { .. })
    ));

    fs::write(temp.path().join("config.json"), "{not-valid-json").expect("config should write");
    assert!(matches!(
        resolve_backend_for_model(temp.path()),
        Err(ModelSqlError::ArtifactValidation { .. })
    ));

    fs::write(
        temp.path().join("config.json"),
        r#"{"model_type":"unknown_dense_model","architectures":["DenseForCausalLM"]}"#,
    )
    .expect("config should write");
    assert!(matches!(
        resolve_backend_for_model(temp.path()),
        Err(ModelSqlError::UnsupportedArchitecture { .. })
    ));
}
