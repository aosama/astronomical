use std::path::Path;

use qwen35::qwen3_5_core::quantizations::mlx_quantization::ModuleQuantizationProfile;

use crate::backend::ModelSqlError;

use super::schema_inspector::{describe_qwen4_schema, format_quantization_profile};

#[test]
fn should_reject_missing_model_directory() {
    let missing_path = Path::new("/nonexistent/astronomical/model-sql/qwen4-test");
    let outcome = describe_qwen4_schema(missing_path);
    assert!(matches!(
        outcome,
        Err(ModelSqlError::MissingModelDirectory { .. })
    ));
}

#[test]
fn should_reject_empty_directory_during_artifact_validation() {
    let temporary_directory = tempfile::tempdir().expect("tempdir should be created");
    let outcome = describe_qwen4_schema(temporary_directory.path());
    assert!(matches!(
        outcome,
        Err(ModelSqlError::ArtifactValidation { .. })
    ));
}

#[test]
fn should_format_quantization_profiles_for_unquantized_and_affine_storage() {
    assert_eq!(
        format_quantization_profile(ModuleQuantizationProfile::unquantized()),
        "BF16 unquantized"
    );
    assert_eq!(
        format_quantization_profile(ModuleQuantizationProfile::affine(4, 64)),
        "4-bit affine (group=64)"
    );
    assert_eq!(
        format_quantization_profile(ModuleQuantizationProfile::affine(8, 64)),
        "8-bit affine (group=64)"
    );
}
