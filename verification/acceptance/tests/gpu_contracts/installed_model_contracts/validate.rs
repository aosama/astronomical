use std::fs;

use model_serving::{Qwen3_5ArtifactValidator, TensorSemanticRole};

/// Links or copies a regular file from source to target, falling back to copy
/// when hard linking is not permitted (e.g. cross-volume or APFS restricted).
/// Skips directories and symlinks — the artifact validator only needs regular files.
fn link_or_copy_file(source: &std::path::Path, target: &std::path::Path) {
    if !source.is_file() {
        return;
    }
    if fs::hard_link(source, target).is_err() {
        fs::copy(source, target).unwrap_or_else(|error| {
            panic!("the test should copy {source:?} to {target:?}: {error}")
        });
    }
}

#[test]
#[ignore = "requires model_directories to discover the Ornith 1.5 acceptance artifact"]
fn should_validate_a_text_only_artifact_without_the_vision_sidecar() {
    let model_directory = crate::common::configured_large_sparse_moe_streaming_model_directory();
    let text_artifact_directory = tempfile::tempdir()
        .expect("the acceptance test should create a temporary text artifact directory");
    // Link all files from the model directory except the vision sidecar and
    // materialize an index that no longer assigns tensors to the omitted file.
    for directory_entry in fs::read_dir(&model_directory)
        .expect("the test should read the model directory")
        .filter_map(Result::ok)
    {
        let entry_path = directory_entry.path();
        let file_name = directory_entry.file_name();
        let file_name_str = file_name.to_string_lossy();
        if file_name_str == "optiq" {
            // Skip the vision sidecar directory entirely for a text-only test.
            continue;
        }
        if entry_path.is_dir() {
            // Skip subdirectories (e.g. the Hugging Face `.cache` metadata folder, refs) — the text-only
            // artifact validator only needs files, not nested directories.
            continue;
        }
        let target_path = text_artifact_directory.path().join(&*file_name_str);
        if file_name_str == "model.safetensors.index.json" {
            let mut index_document = serde_json::from_slice::<serde_json::Value>(
                &fs::read(&entry_path).expect("the test should read the source shard index"),
            )
            .expect("the source shard index should parse");
            index_document["weight_map"]
                .as_object_mut()
                .expect("the source shard index should contain a weight map")
                .retain(|tensor_name, _| !tensor_name.starts_with("vision_tower."));
            fs::write(
                &target_path,
                serde_json::to_vec(&index_document)
                    .expect("the text-only shard index should serialize"),
            )
            .expect("the test should write the text-only shard index");
            continue;
        }
        link_or_copy_file(&entry_path, &target_path);
    }

    let mut validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(text_artifact_directory.path(), 20_480)
        .expect("a text-only artifact should validate without the vision sidecar");

    let shard_count = validated_artifact.shard_count();
    let total_payload_bytes = validated_artifact.total_payload_bytes();
    let model_shard_file_names = validated_artifact
        .shard_index()
        .model_shard_file_names()
        .to_vec();
    assert_eq!(shard_count, model_shard_file_names.len());
    assert_eq!(
        total_payload_bytes,
        validated_artifact.shard_index().total_payload_bytes()
    );
    let model_shard_source_ids = validated_artifact
        .source_ids_for_file_names(&model_shard_file_names)
        .expect("all retained language shards should resolve to source identities");
    let shard_files = validated_artifact
        .take_safetensors_sources(&model_shard_source_ids)
        .expect("all retained language shard descriptors should transfer safely");
    assert_eq!(shard_files.len(), shard_count);
}

#[test]
#[ignore = "requires model_directories to discover the Ornith 1.5 acceptance artifact"]
fn should_validate_a_vision_enabled_artifact_with_the_vision_sidecar() {
    let model_directory = crate::common::configured_large_sparse_moe_streaming_model_directory();
    // The journey copies the artifact's optiq vision sidecar; when the
    // installed large-sparse revision ships without one the copy silently
    // produces a text-only artifact and the sidecar asserts below starve.
    // Failing here names the actual environment gap instead.
    assert!(
        model_directory.join("optiq").is_dir(),
        "the configured large-sparse artifact must ship the optiq vision sidecar for this journey; the installed revision has none"
    );
    let vision_artifact_directory = tempfile::tempdir()
        .expect("the acceptance test should create a temporary vision artifact directory");
    // Link all files from the model directory including the optiq vision sidecar.
    for directory_entry in fs::read_dir(&model_directory)
        .expect("the test should read the model directory")
        .filter_map(Result::ok)
    {
        let entry_path = directory_entry.path();
        let file_name = directory_entry.file_name();
        let file_name_str = file_name.to_string_lossy();
        let target_path = vision_artifact_directory.path().join(&*file_name_str);
        if entry_path.is_dir() {
            // Skip non-model directories like the Hugging Face `.cache` metadata folder, .git, refs.
            // Only copy the optiq vision sidecar directory.
            if file_name_str == "optiq" {
                fs::create_dir_all(&target_path).expect("the test should create subdirectories");
                for sub_entry in fs::read_dir(&entry_path)
                    .expect("the test should read the subdirectory")
                    .filter_map(Result::ok)
                {
                    let sub_target = target_path.join(sub_entry.file_name());
                    link_or_copy_file(&sub_entry.path(), &sub_target);
                }
            }
            // Skip other directories — the artifact validator only needs
            // model files and the optiq vision sidecar, not the Hugging Face `.cache` metadata folder, refs, etc.
        } else {
            link_or_copy_file(&entry_path, &target_path);
        }
    }

    let mut validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(vision_artifact_directory.path(), 20_480)
        .expect("a vision-enabled artifact should validate with the vision sidecar");

    // The vision sidecar should be present and transferable through opaque source identities.
    let vision_sidecar_file_names = validated_artifact
        .shard_index()
        .vision_sidecar_file_names()
        .to_vec();
    let vision_sidecar_source_ids = validated_artifact
        .source_ids_for_file_names(&vision_sidecar_file_names)
        .expect("the vision sidecars should resolve to source identities");
    assert!(
        !validated_artifact
            .take_safetensors_sources(&vision_sidecar_source_ids)
            .expect("the vision sidecars should be available for transfer")
            .is_empty()
    );
}

#[test]
#[ignore = "requires model_directories to discover the Ornith 1.5 acceptance artifact"]
fn should_ignore_non_execution_files_in_the_configured_local_artifact() {
    let model_directory = crate::common::configured_large_sparse_moe_streaming_model_directory();

    Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 20_480)
        .expect("non-execution repository files should not block text-model validation");
}

#[test]
#[ignore = "requires model_directories to discover the large sparse MoE streaming installed model"]
fn should_validate_the_large_sparse_moe_streaming_artifact_quantization_width() {
    let model_directory = crate::common::configured_large_sparse_moe_streaming_model_directory();

    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 20_480)
        .expect("the large sparse MoE streaming installed model should validate");

    // Shard count must be positive and consistent with the index.
    let shard_count = validated_artifact.shard_count();
    assert!(
        shard_count > 0,
        "shard count must be positive, got {shard_count}"
    );
    assert_eq!(
        shard_count,
        validated_artifact
            .shard_index()
            .model_shard_file_names()
            .len(),
        "shard count must match model shard file names"
    );
    assert!(validated_artifact.total_payload_bytes() > 0);
    if validated_artifact.has_separate_vision_sidecar() {
        assert!(
            validated_artifact.supports_image_input(),
            "a vision sidecar must advertise image input"
        );
    }
    assert!(
        [2, 3, 4, 5, 6, 8].contains(&validated_artifact.config().default_quantization_bits()),
        "the large sparse MoE streaming installed model must declare a supported affine bit width"
    );
    assert!(
        [32u32, 64, 128].contains(
            &validated_artifact
                .config()
                .default_quantization_group_size()
        ),
        "the large sparse MoE streaming installed model must declare a supported affine group size"
    );
}
#[test]
#[ignore = "requires model_directories to discover the large sparse MoE streaming installed model"]
fn should_validate_the_large_sparse_moe_streaming_artifact() {
    fn expected_model_id() -> &'static str {
        crate::common::large_sparse_moe_streaming_model_id()
    }

    let model_directory =
        crate::serving_acceptance::support::large_sparse_moe_streaming_model_directory();

    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 20_480)
        .expect("the large sparse MoE streaming installed model should validate");

    // Structural validity: positive shard count, positive payload, architecture from config.
    assert!(validated_artifact.shard_count() > 0);
    assert!(validated_artifact.total_payload_bytes() > 0);
    assert_eq!(validated_artifact.model_id(), expected_model_id());
    assert_eq!(
        validated_artifact.shard_count(),
        validated_artifact
            .shard_index()
            .model_shard_file_names()
            .len()
    );
    assert!(validated_artifact.config().layer_count() > 0);
    assert!(validated_artifact.config().expert_count() > 0);
    assert!(validated_artifact.config().experts_per_token() > 0);
    assert!(
        [2, 3, 4, 5, 6, 8].contains(&validated_artifact.config().default_quantization_bits()),
        "default affine bit width must be a supported MLX width"
    );
    assert!(
        [32u32, 64, 128].contains(
            &validated_artifact
                .config()
                .default_quantization_group_size()
        ),
        "default affine group size must be a supported MLX group size"
    );
    if validated_artifact.has_separate_vision_sidecar() {
        assert!(validated_artifact.supports_image_input());
    }
}

#[test]
#[ignore = "requires model_directories to discover the streamed dense Ornith build"]
fn should_split_streamed_dense_text_weights_from_its_vision_tower() {
    let model_directory = crate::common::configured_streamed_dense_model_directory();

    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 20_480)
        .expect("the streamed dense artifact should validate");

    // The tower is resident only while an image is encoded, so streaming
    // placement compares the text weights with the limit on their own.
    assert!(validated_artifact.supports_image_input());
    let text_weight_payload_bytes = validated_artifact
        .text_weight_payload_bytes()
        .expect("the text weight sizes should be readable");
    let vision_payload_bytes = validated_artifact
        .payload_bytes_for_semantic_role(TensorSemanticRole::Vision)
        .expect("the vision tower sizes should be readable");
    let auxiliary_payload_bytes = validated_artifact
        .payload_bytes_for_semantic_role(TensorSemanticRole::Auxiliary)
        .expect("the auxiliary sizes should be readable");
    assert!(text_weight_payload_bytes > 0);
    assert!(vision_payload_bytes > 0);
    assert_eq!(
        text_weight_payload_bytes + vision_payload_bytes + auxiliary_payload_bytes,
        validated_artifact.total_payload_bytes()
    );
}

#[test]
#[ignore = "requires model_directories to discover the dense vision Bonsai 9B pack"]
fn should_split_dense_text_weights_from_vision_and_auxiliary_bytes() {
    let model_directory = crate::common::configured_dense_vision_model_directory();

    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 20_480)
        .expect("the dense vision artifact should validate");

    // The tower holds memory only while an image request encodes, so the
    // startup placement compares the text weights alone with the limit. A
    // folded pack's total counts only its indexed tensors: the sign copies
    // and the `mtp/` head's file sit outside both sides of the sum.
    assert!(validated_artifact.supports_image_input());
    let text_weight_payload_bytes = validated_artifact
        .text_weight_payload_bytes()
        .expect("the text weight sizes should be readable");
    let vision_payload_bytes = validated_artifact
        .payload_bytes_for_semantic_role(TensorSemanticRole::Vision)
        .expect("the vision tower sizes should be readable");
    let auxiliary_payload_bytes = validated_artifact
        .payload_bytes_for_semantic_role(TensorSemanticRole::Auxiliary)
        .expect("the auxiliary sizes should be readable");
    assert!(vision_payload_bytes > 0);
    assert_eq!(
        text_weight_payload_bytes + vision_payload_bytes + auxiliary_payload_bytes,
        validated_artifact.total_payload_bytes()
    );
}
