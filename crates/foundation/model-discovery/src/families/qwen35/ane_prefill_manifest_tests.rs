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
        shared_expert: None,
        attn_gate: None,
        attn_in: None,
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

#[test]
fn should_validate_multi_slice_dual_engine_manifest_and_reject_invalid_layer_specs() {
    let temp = TempDir::new().expect("temp dir");
    write_fake_package(temp.path(), "shared_expert.mlpackage", 1_024);
    write_fake_package(temp.path(), "in_proj_z.mlpackage", 2_048);
    write_fake_package(temp.path(), "attn_in.mlpackage", 4_096);

    let manifest = QwenAnePrefillManifest {
        format_version: QWEN_ANE_PREFILL_FORMAT_VERSION,
        source_revision: "rev2".to_owned(),
        layer_count: 4,
        mixer_out: None,
        shared_expert: Some(QwenAneSharedExpertSliceManifest {
            package_file: "shared_expert.mlpackage".to_owned(),
            compiled_package_file: None,
            hidden_channels: 2_048,
            intermediate_channels: 512,
            tile_token_count: 512,
            contraction_part_width: 2_048,
            weight_encoding: QwenAnePrefillWeightEncoding::Fp16,
            minimum_apple_silicon_generation: 1,
        }),
        attn_gate: Some(QwenAneAttnGateSliceManifest {
            package_file: "in_proj_z.mlpackage".to_owned(),
            compiled_package_file: None,
            input_channels: 2_048,
            output_channels: 4_096,
            layer_indices: vec![0, 1, 2],
            tile_token_count: 512,
            contraction_part_width: 2_048,
            weight_encoding: QwenAnePrefillWeightEncoding::PreScaledW8A8,
            minimum_apple_silicon_generation: 2,
        }),
        attn_in: Some(QwenAneAttentionInSliceManifest {
            package_file: "attn_in.mlpackage".to_owned(),
            compiled_package_file: None,
            input_channels: 2_048,
            layer_output_channels: vec![12_352, 12_352, 12_352, 9_216],
            tile_token_count: 512,
            contraction_part_width: 2_048,
            weight_encoding: QwenAnePrefillWeightEncoding::PreScaledW8A8,
            minimum_apple_silicon_generation: 2,
        }),
        content_sha256: "cafebabe".to_owned(),
    };
    fs::write(
        temp.path().join(QWEN_ANE_PREFILL_MANIFEST_FILE_NAME),
        serde_json::to_vec_pretty(&manifest).expect("serialize"),
    )
    .expect("write");

    let validated = QwenAnePrefillManifest::read_optional_from_directory(temp.path())
        .expect("read")
        .expect("present");
    assert!(validated.manifest.supports_concurrent_overlap());
    assert!(validated.manifest.supports_thermal_offload());
    assert_eq!(validated.sidecar_payload_bytes, 1_024 + 2_048 + 4_096);

    let mut bad_gate = manifest.clone();
    bad_gate.attn_gate.as_mut().unwrap().layer_indices = vec![0, 4];
    assert!(matches!(
        bad_gate.validate_for_directory(temp.path()),
        Err(QwenAnePrefillManifestError::InvalidField {
            field: "attn_gate.layer_indices",
            ..
        })
    ));

    let mut bad_attn = manifest;
    bad_attn.attn_in.as_mut().unwrap().layer_output_channels = vec![12_352, 9_216];
    assert!(matches!(
        bad_attn.validate_for_directory(temp.path()),
        Err(QwenAnePrefillManifestError::InvalidField {
            field: "attn_in.layer_output_channels",
            ..
        })
    ));
}

#[test]
fn should_keep_prefill_slice_cache_digest_stable_when_sibling_slices_are_added() {
    let temp = tempfile::tempdir().expect("tempdir");
    write_fake_package(temp.path(), "mixer_out.mlpackage", 1_024);
    let mil_dir = temp
        .path()
        .join("mixer_out.mlpackage")
        .join("Data")
        .join("com.apple.CoreML");
    fs::write(mil_dir.join("model.mil"), b"program(1.3) {}").expect("write mil");

    let mixer_slice = QwenAneMixerOutSliceManifest {
        package_file: "mixer_out.mlpackage".to_owned(),
        compiled_package_file: None,
        input_channels: 4_096,
        output_channels: 2_048,
        tile_token_count: 512,
        contraction_part_width: 2_048,
        weight_encoding: QwenAnePrefillWeightEncoding::PreScaledW8A8,
        minimum_apple_silicon_generation: 2,
    };
    let manifest_v1 = QwenAnePrefillManifest {
        format_version: QWEN_ANE_PREFILL_FORMAT_VERSION,
        source_revision: "rev1".to_owned(),
        layer_count: 40,
        mixer_out: Some(mixer_slice.clone()),
        shared_expert: None,
        attn_gate: None,
        attn_in: None,
        content_sha256: "v1hash".to_owned(),
    };
    fs::write(
        temp.path().join(QWEN_ANE_PREFILL_MANIFEST_FILE_NAME),
        serde_json::to_vec_pretty(&manifest_v1).expect("serialize v1"),
    )
    .expect("write v1");
    let validated_v1 = QwenAnePrefillManifest::read_optional_from_directory(temp.path())
        .expect("read v1")
        .expect("v1 present");
    let mixer_digest_v1 =
        validated_v1.slice_cache_digest("mixer_out", &mixer_slice.package_file, &mixer_slice);

    // Adding a sibling slice changes `manifest_sha256` but must preserve `mixer_out`'s cache digest.
    write_fake_package(temp.path(), "shared_expert.mlpackage", 2_048);
    let mut manifest_v2 = manifest_v1;
    manifest_v2.shared_expert = Some(QwenAneSharedExpertSliceManifest {
        package_file: "shared_expert.mlpackage".to_owned(),
        compiled_package_file: None,
        hidden_channels: 2_048,
        intermediate_channels: 512,
        tile_token_count: 512,
        contraction_part_width: 2_048,
        weight_encoding: QwenAnePrefillWeightEncoding::Fp16,
        minimum_apple_silicon_generation: 1,
    });
    manifest_v2.content_sha256 = "v2hash".to_owned();
    fs::write(
        temp.path().join(QWEN_ANE_PREFILL_MANIFEST_FILE_NAME),
        serde_json::to_vec_pretty(&manifest_v2).expect("serialize v2"),
    )
    .expect("write v2");
    let validated_v2 = QwenAnePrefillManifest::read_optional_from_directory(temp.path())
        .expect("read v2")
        .expect("v2 present");
    assert_ne!(validated_v1.manifest_sha256, validated_v2.manifest_sha256);
    let mixer_digest_v2 =
        validated_v2.slice_cache_digest("mixer_out", &mixer_slice.package_file, &mixer_slice);
    assert_eq!(mixer_digest_v1, mixer_digest_v2);

    // Negative: changing `mixer_out`'s MIL or weights must produce a new cache digest.
    fs::write(mil_dir.join("model.mil"), b"program(1.3) { /* v2 */ }").expect("mutate mil");
    let mixer_digest_mutated =
        validated_v2.slice_cache_digest("mixer_out", &mixer_slice.package_file, &mixer_slice);
    assert_ne!(mixer_digest_v2, mixer_digest_mutated);
}
