//! The shared image folder checks every image family's discovery uses.

use std::fs;
use std::path::Path;

use super::*;
use test_harness::fixtures::image_pipeline_fixture::qwen_image_21_scheduler_config;

fn write_safetensors(weight_path: &Path, header_size_bytes: u64, payload_size_bytes: usize) {
    let mut file_bytes = header_size_bytes.to_le_bytes().to_vec();
    file_bytes.extend(vec![b' '; usize::try_from(header_size_bytes).unwrap()]);
    file_bytes.extend(vec![7_u8; payload_size_bytes]);
    fs::write(weight_path, file_bytes).unwrap();
}

/// The scheduler profile Qwen-Image-2.1 ships with, which the shared
/// fixture document below is written for.
const SHIPPED_PROFILE: FlowMatchSchedulerProfile = FlowMatchSchedulerProfile {
    max_image_seq_len: 8192,
    max_shift: 0.9,
    shift: 1.0,
    shift_terminal: Some(0.02),
};

fn write_scheduler(model_directory: &Path, max_shift: f64) {
    fs::create_dir_all(model_directory.join("scheduler")).unwrap();
    let mut scheduler_document = qwen_image_21_scheduler_config();
    scheduler_document["max_shift"] = serde_json::json!(max_shift);
    fs::write(
        model_directory.join("scheduler/scheduler_config.json"),
        scheduler_document.to_string(),
    )
    .unwrap();
}

#[test]
fn should_size_only_a_weight_file_that_exists_and_is_not_empty() {
    let model_directory = tempfile::tempdir().unwrap();
    let weight_path = model_directory.path().join("model.safetensors");
    assert_eq!(nonempty_file_size(&weight_path), None);
    fs::write(&weight_path, b"").unwrap();
    assert_eq!(nonempty_file_size(&weight_path), None);
    assert_eq!(nonempty_file_size(model_directory.path()), None);
    fs::write(&weight_path, b"romeo").unwrap();
    assert_eq!(nonempty_file_size(&weight_path), Some(5));
}

#[test]
fn should_measure_the_tensor_data_after_a_safetensors_header() {
    let model_directory = tempfile::tempdir().unwrap();
    let weight_path = model_directory.path().join("model.safetensors");
    write_safetensors(&weight_path, 16, 24);
    assert_eq!(safetensors_payload_size(&weight_path), Some(24));
}

#[test]
fn should_find_no_tensor_data_in_a_short_or_header_only_file() {
    let model_directory = tempfile::tempdir().unwrap();
    let weight_path = model_directory.path().join("model.safetensors");
    fs::write(&weight_path, [1_u8, 2, 3]).unwrap();
    assert_eq!(safetensors_payload_size(&weight_path), None);
    write_safetensors(&weight_path, 16, 0);
    assert_eq!(safetensors_payload_size(&weight_path), None);
    fs::write(&weight_path, 4_096_u64.to_le_bytes()).unwrap();
    assert_eq!(safetensors_payload_size(&weight_path), None);
}

#[test]
fn should_follow_only_relative_safetensors_shard_paths_inside_the_folder() {
    assert!(is_safe_safetensors_path("model-00001-of-00002.safetensors"));
    assert!(is_safe_safetensors_path("transformer/model.safetensors"));
    for unsafe_shard_path in [
        "",
        "/etc/model.safetensors",
        "../model.safetensors",
        "transformer/../../model.safetensors",
        "transformer\\model.safetensors",
        "model.bin",
    ] {
        assert!(
            !is_safe_safetensors_path(unsafe_shard_path),
            "{unsafe_shard_path}"
        );
    }
}

#[test]
fn should_accept_only_the_reviewed_scheduler_profile() {
    let model_directory = tempfile::tempdir().unwrap();
    assert!(!is_reviewed_flow_match_scheduler(
        model_directory.path(),
        4 * 1024 * 1024,
        &SHIPPED_PROFILE
    ));
    write_scheduler(model_directory.path(), 0.9);
    assert!(is_reviewed_flow_match_scheduler(
        model_directory.path(),
        4 * 1024 * 1024,
        &SHIPPED_PROFILE
    ));
    write_scheduler(model_directory.path(), 1.15);
    assert!(!is_reviewed_flow_match_scheduler(
        model_directory.path(),
        4 * 1024 * 1024,
        &SHIPPED_PROFILE
    ));
}

fn write_model_index_revision(model_directory: &Path, revision: &str) {
    let download_metadata_directory = model_directory.join(".cache/huggingface/download");
    fs::create_dir_all(&download_metadata_directory).unwrap();
    fs::write(
        download_metadata_directory.join("model_index.json.metadata"),
        format!("{revision}\nignored\n"),
    )
    .unwrap();
}

#[test]
fn should_read_the_pipeline_revision_hugging_face_recorded_or_report_none() {
    let model_directory = tempfile::tempdir().unwrap();
    assert_eq!(
        pipeline_provenance(model_directory.path(), "provider/pipeline"),
        None
    );
    write_model_index_revision(
        model_directory.path(),
        "4db4e8c0c0e7a1debf0320415bec8388e888494c",
    );
    assert_eq!(
        pipeline_provenance(model_directory.path(), "provider/pipeline"),
        Some((
            "provider/pipeline".to_owned(),
            "4db4e8c0c0e7a1debf0320415bec8388e888494c".to_owned()
        ))
    );
}

#[derive(serde::Deserialize)]
struct SamplePipelineIndex {
    #[serde(rename = "_class_name")]
    class_name: String,
    is_reviewed: bool,
}

fn is_reviewed_sample_pipeline(index: &SamplePipelineIndex) -> bool {
    index.class_name == "SamplePipeline" && index.is_reviewed
}

#[test]
fn should_classify_pipeline_indexes_only_when_class_and_predicate_match() {
    assert!(
        !classifies_pipeline_index_with::<SamplePipelineIndex>(
            br#"{"_class_name":"OtherPipeline"}"#,
            "SamplePipeline",
            is_reviewed_sample_pipeline,
        )
        .unwrap()
    );
    assert!(
        !classifies_pipeline_index_with::<SamplePipelineIndex>(
            br#"{"_class_name":"SamplePipeline","is_reviewed":false}"#,
            "SamplePipeline",
            is_reviewed_sample_pipeline,
        )
        .unwrap()
    );
    assert!(
        classifies_pipeline_index_with::<SamplePipelineIndex>(
            br#"{"_class_name":"SamplePipeline","is_reviewed":true}"#,
            "SamplePipeline",
            is_reviewed_sample_pipeline,
        )
        .unwrap()
    );
}

#[test]
fn should_verify_bounded_sidecars_and_indexed_safetensors_components() {
    let sandbox = tempfile::tempdir().unwrap();
    let component_dir = sandbox.path().join("text_encoder");
    fs::create_dir_all(&component_dir).unwrap();
    fs::write(component_dir.join("config.json"), b"{}").unwrap();
    assert_eq!(
        require_bounded_nonempty_sidecars(
            sandbox.path(),
            &["text_encoder/config.json", "tokenizer/vocab.json"],
            1_024
        ),
        Err("tokenizer/vocab.json")
    );

    write_safetensors(&component_dir.join("part-1.safetensors"), 16, 24);
    fs::write(
        component_dir.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":24},"weight_map":{"w":"part-1.safetensors"}}"#,
    )
    .unwrap();
    assert_eq!(
        measure_indexed_safetensors_component_bytes(&component_dir, 4096),
        Ok(8 + 16 + 24)
    );

    fs::write(
        component_dir.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":99},"weight_map":{"w":"part-1.safetensors"}}"#,
    )
    .unwrap();
    assert_eq!(
        measure_indexed_safetensors_component_bytes(&component_dir, 4096),
        Err(IndexedSafetensorsMeasurementError::InvalidWeightIndex)
    );

    fs::write(
        component_dir.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":24},"weight_map":{"w":"missing-part.safetensors"}}"#,
    )
    .unwrap();
    assert_eq!(
        measure_indexed_safetensors_component_bytes(&component_dir, 4096),
        Err(IndexedSafetensorsMeasurementError::MissingOrInvalidWeightFile)
    );

    fs::write(
        component_dir.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":24},"weight_map":{}}"#,
    )
    .unwrap();
    assert_eq!(
        measure_indexed_safetensors_component_bytes(&component_dir, 4096),
        Err(IndexedSafetensorsMeasurementError::InvalidWeightIndex)
    );
}

#[derive(Deserialize)]
struct SampleComponentTag {
    tag: String,
}

fn has_expected_tag(document: &SampleComponentTag) -> bool {
    document.tag == "reviewed"
}

#[test]
fn should_verify_all_five_diffusion_pipeline_geometries_in_precedence_order() {
    let model_directory = tempfile::tempdir().unwrap();
    let checks = DiffusionPipelineGeometryChecks {
        maximum_json_bytes: 4 * 1024 * 1024,
        is_reviewed_pipeline_index: has_expected_tag,
        is_reviewed_transformer: has_expected_tag,
        is_reviewed_text_encoder: has_expected_tag,
        is_reviewed_vae: has_expected_tag,
        scheduler_profile: &SHIPPED_PROFILE,
    };

    assert_eq!(
        verify_diffusion_pipeline_geometries_mapped(
            model_directory.path(),
            &checks,
            ["index", "transformer", "text_encoder", "vae", "scheduler"],
        ),
        Err("index")
    );
    assert_eq!(
        resolve_indexed_safetensors_measurement_error(
            IndexedSafetensorsMeasurementError::InvalidWeightIndex,
            ["invalid", "missing", "overflow"],
        ),
        "invalid"
    );
    assert_eq!(
        resolve_indexed_safetensors_measurement_error(
            IndexedSafetensorsMeasurementError::MissingOrInvalidWeightFile,
            ["invalid", "missing", "overflow"],
        ),
        "missing"
    );
    assert_eq!(
        resolve_indexed_safetensors_measurement_error(
            IndexedSafetensorsMeasurementError::SizeOverflow,
            ["invalid", "missing", "overflow"],
        ),
        "overflow"
    );

    assert_eq!(
        verify_diffusion_pipeline_geometries(model_directory.path(), &checks),
        Err(DiffusionPipelineConfigurationFailure::PipelineIndex)
    );

    for component_folder in ["transformer", "text_encoder", "vae"] {
        fs::create_dir_all(model_directory.path().join(component_folder)).unwrap();
    }
    fs::write(
        model_directory.path().join("model_index.json"),
        r#"{"tag":"reviewed"}"#,
    )
    .unwrap();
    fs::write(
        model_directory.path().join("transformer/config.json"),
        r#"{"tag":"reviewed"}"#,
    )
    .unwrap();
    fs::write(
        model_directory.path().join("text_encoder/config.json"),
        r#"{"tag":"reviewed"}"#,
    )
    .unwrap();
    fs::write(
        model_directory.path().join("vae/config.json"),
        r#"{"tag":"wrong"}"#,
    )
    .unwrap();
    assert_eq!(
        verify_diffusion_pipeline_geometries(model_directory.path(), &checks),
        Err(DiffusionPipelineConfigurationFailure::Vae)
    );

    fs::write(
        model_directory.path().join("vae/config.json"),
        r#"{"tag":"reviewed"}"#,
    )
    .unwrap();
    write_scheduler(model_directory.path(), 0.9);
    assert_eq!(
        verify_diffusion_pipeline_geometries(model_directory.path(), &checks),
        Ok(())
    );
}

#[test]
fn should_resolve_each_diffusion_pipeline_configuration_failure_and_build_evidence() {
    let labels = [
        "pipeline_index",
        "transformer",
        "text_encoder",
        "vae",
        "scheduler",
    ];
    for (failure, expected_label) in [
        (
            DiffusionPipelineConfigurationFailure::PipelineIndex,
            "pipeline_index",
        ),
        (
            DiffusionPipelineConfigurationFailure::Transformer,
            "transformer",
        ),
        (
            DiffusionPipelineConfigurationFailure::TextEncoder,
            "text_encoder",
        ),
        (DiffusionPipelineConfigurationFailure::Vae, "vae"),
        (
            DiffusionPipelineConfigurationFailure::Scheduler,
            "scheduler",
        ),
    ] {
        assert_eq!(
            resolve_diffusion_pipeline_configuration_failure(failure, labels),
            expected_label
        );
    }

    let model_directory = tempfile::tempdir().unwrap();
    let sample_capabilities = ImageGenerationCapabilities {
        supports_text_to_image: true,
        supports_image_editing: true,
        supports_multiple_reference_images: false,
        default_steps: 8,
        minimum_dimension_pixels: 128,
        maximum_dimension_pixels: 512,
        dimension_multiple_pixels: 32,
    };
    assert_eq!(
        verified_pipeline_directory_evidence(
            model_directory.path(),
            "Sample-Image",
            "provider/sample",
            ModelLicense::Apache20,
            sample_capabilities,
            1_024,
        ),
        None
    );

    write_model_index_revision(
        model_directory.path(),
        "4db4e8c0c0e7a1debf0320415bec8388e888494c",
    );
    let evidence = verified_pipeline_directory_evidence(
        model_directory.path(),
        "Sample-Image",
        "provider/sample",
        ModelLicense::Apache20,
        sample_capabilities,
        1_024,
    )
    .expect("evidence when revision is present");
    assert_eq!(evidence.canonical_model_id, "Sample-Image");
    assert_eq!(evidence.provider_model_id, "provider/sample");
    assert_eq!(
        evidence.revision,
        "4db4e8c0c0e7a1debf0320415bec8388e888494c"
    );
    assert_eq!(evidence.model_size_bytes, 1_024);
}

#[test]
fn should_project_verified_image_evidence_and_return_none_on_rejection() {
    fn accept_directory(_directory: &Path) -> Result<ImageDirectoryEvidence, &'static str> {
        Ok(ImageDirectoryEvidence {
            canonical_model_id: "Sample-Image".to_owned(),
            provider_model_id: "provider/sample".to_owned(),
            revision: "4db4e8c0c0e7a1debf0320415bec8388e888494c".to_owned(),
            license: ModelLicense::Apache20,
            capabilities: ImageGenerationCapabilities::text_to_image(4, 64, 1_024, 16),
            model_size_bytes: 2_048,
        })
    }

    fn reject_directory(_directory: &Path) -> Result<ImageDirectoryEvidence, &'static str> {
        Err("invalid")
    }

    let model_directory = tempfile::tempdir().unwrap();
    let sample_family = ModelFamily::named("sample_image");
    let discovered =
        discover_verified_image_model(model_directory.path(), sample_family, accept_directory)
            .expect("accepted directory should project into DiscoveredModel");
    assert_eq!(discovered.model_id, "Sample-Image");
    assert_eq!(discovered.model_size_bytes, 2_048);

    assert_eq!(
        discover_verified_image_model(model_directory.path(), sample_family, reject_directory),
        None
    );
}
