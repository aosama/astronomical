//! Unit tests for `qwen35-moe` artifact validation (positive, negative, and
//! boundary cases).

use std::fs;

use super::{Qwen35MoeArtifactValidationError, Qwen35MoeArtifactValidator, declares_qwen35_moe};

#[test]
fn should_detect_qwen35_moe_and_vision_model_types() {
    let dir = tempfile::tempdir().expect("tempdir creates");
    fs::write(
        dir.path().join("config.json"),
        br#"{"model_type":"qwen3_5_moe"}"#,
    )
    .expect("config writes");
    assert!(declares_qwen35_moe(dir.path()));

    fs::write(
        dir.path().join("config.json"),
        br#"{"model_type":"qwen3_5_moe_vision"}"#,
    )
    .expect("vision config writes");
    assert!(declares_qwen35_moe(dir.path()));
}

#[test]
fn should_reject_dense_qwen35_and_qwen4_and_missing_config() {
    let dir = tempfile::tempdir().expect("tempdir creates");
    assert!(!declares_qwen35_moe(dir.path()));

    for non_moe_type in ["qwen3_5", "qwen4_moe", "qwen4_exp", "llama", ""] {
        fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"model_type":"{non_moe_type}"}}"#),
        )
        .expect("config writes");
        assert!(
            !declares_qwen35_moe(dir.path()),
            "unexpectedly accepted {non_moe_type}"
        );
    }
}

#[test]
fn should_reject_incomplete_or_non_moe_artifact_during_validation() {
    let missing_dir = tempfile::tempdir().expect("tempdir creates");
    let err = Qwen35MoeArtifactValidator::new()
        .validate(missing_dir.path(), 64)
        .expect_err("missing files must fail validation");
    assert!(!err.public_failure_reason().is_empty());

    let err_non_moe = Qwen35MoeArtifactValidationError::NotMoeArchitecture;
    assert!(err_non_moe.public_failure_reason().contains("qwen3_5_moe"));
}
