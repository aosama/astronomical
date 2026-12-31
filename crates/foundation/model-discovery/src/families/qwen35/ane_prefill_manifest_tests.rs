use std::fs;
use std::path::Path;

use tempfile::TempDir;

use super::*;

fn sample_manifest() -> QwenAnePrefillManifest {
    QwenAnePrefillManifest {
        format_version: QWEN_ANE_PREFILL_FORMAT_VERSION,
        source_revision: "abc123".to_owned(),
        layer_count: 40,
        mixer_out: Some(QwenAneMixerOutSliceManifest {
            package_file: "mixer_out.mlpackage".to_owned(),
            compiled_package_file: None,
            input_channels: 4_096,
            output_channels: 2_048,
            tile_token_count: DEFAULT_QWEN_ANE_MIXER_OUT_TILE_TOKENS,
            contraction_part_width: 2_048,
            weight_encoding: QwenAnePrefillWeightEncoding::PreScaledW8A8,
            minimum_apple_silicon_generation: 2,
        }),
        content_sha256: "deadbeef".to_owned(),
    }
}

fn write_fake_package(directory: &Path, name: &str, payload_len: usize) {
    let package_dir = directory.join(name).join("Data/com.apple.CoreML/weights");
    fs::create_dir_all(&package_dir).expect("create package dirs");
    fs::write(package_dir.join("weight.bin"), vec![7_u8; payload_len]).expect("write weight.bin");
}

#[test]
fn should_return_none_when_ane_prefill_manifest_is_absent() {
    let temp = TempDir::new().expect("temp dir");
    let result = QwenAnePrefillManifest::read_optional_from_directory(temp.path())
        .expect("absent manifest must succeed with None");
    assert!(result.is_none());
}

#[test]
fn should_validate_and_measure_valid_qwen4_ane_prefill_sidecar() {
    let temp = TempDir::new().expect("temp dir");
    write_fake_package(temp.path(), "mixer_out.mlpackage", 4_096);
    let manifest = sample_manifest();
    fs::write(
        temp.path().join(QWEN_ANE_PREFILL_MANIFEST_FILE_NAME),
        serde_json::to_vec_pretty(&manifest).expect("serialize"),
    )
    .expect("write manifest");

    let validated = QwenAnePrefillManifest::read_optional_from_directory(temp.path())
        .expect("read manifest")
        .expect("manifest present");
    assert_eq!(validated.manifest, manifest);
    assert_eq!(validated.sidecar_payload_bytes, 4_096);
    assert_eq!(
        validated.portable_mixer_out_package_path(),
        Some(temp.path().join("mixer_out.mlpackage"))
    );
    assert_eq!(validated.bundled_compiled_mixer_out_path(), None);
    let revised =
        QwenAnePrefillManifest::revision_with_manifest_digest("rev1", &validated.manifest_sha256);
    assert!(revised.starts_with("rev1-aneprefill-"));
}

#[test]
fn should_reject_path_traversal_unaligned_tiles_m1_w8a8_and_missing_package() {
    let temp = TempDir::new().expect("temp dir");
    write_fake_package(temp.path(), "mixer_out.mlpackage", 128);

    let mut bad_path = sample_manifest();
    bad_path.mixer_out.as_mut().unwrap().package_file = "../escape.mlpackage".to_owned();
    assert!(matches!(
        bad_path.validate_for_directory(temp.path()),
        Err(QwenAnePrefillManifestError::InvalidField {
            field: "mixer_out.package_file",
            ..
        })
    ));

    let mut bad_tile = sample_manifest();
    bad_tile.mixer_out.as_mut().unwrap().tile_token_count = 500;
    assert!(matches!(
        bad_tile.validate_for_directory(temp.path()),
        Err(QwenAnePrefillManifestError::InvalidField {
            field: "mixer_out.tile_token_count",
            ..
        })
    ));

    let mut bad_chip = sample_manifest();
    bad_chip
        .mixer_out
        .as_mut()
        .unwrap()
        .minimum_apple_silicon_generation = 1;
    assert!(matches!(
        bad_chip.validate_for_directory(temp.path()),
        Err(QwenAnePrefillManifestError::InvalidField {
            field: "mixer_out.minimum_apple_silicon_generation",
            ..
        })
    ));

    let mut missing = sample_manifest();
    missing.mixer_out.as_mut().unwrap().package_file = "absent.mlpackage".to_owned();
    assert!(matches!(
        missing.validate_for_directory(temp.path()),
        Err(QwenAnePrefillManifestError::MissingArtifact { .. })
    ));
}
