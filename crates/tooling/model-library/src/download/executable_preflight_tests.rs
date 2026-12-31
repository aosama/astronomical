use std::collections::BTreeSet;

use serde_json::json;

use super::{
    DownloadExecutablePreflightError, validate_bonsai_ane_manifest_shape,
    validate_prism_hadamard_manifest_shape, validate_qwen_ane_prefill_sidecar_shape,
    validate_qwen_ane_vision_sidecar_shape, validate_speech_manifest_shape,
};

#[test]
fn should_refuse_a_folded_pack_manifest_missing_required_files() {
    let manifest_file_paths = BTreeSet::from([
        "config.json".to_owned(),
        "tokenizer.json".to_owned(),
        "model.safetensors".to_owned(),
    ]);

    let config_document = json!({"text_config": {"max_position_embeddings": 4096}});
    let preflight_result =
        validate_prism_hadamard_manifest_shape(&manifest_file_paths, &config_document);

    assert!(matches!(
        preflight_result,
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("hadamard.json")
    ));
}

#[test]
fn should_accept_a_complete_single_file_folded_pack_manifest() {
    let manifest_file_paths = BTreeSet::from([
        "config.json".to_owned(),
        "hadamard.json".to_owned(),
        "tokenizer.json".to_owned(),
        "model.safetensors".to_owned(),
    ]);
    let config_document = json!({"text_config": {"max_position_embeddings": 4096}});

    assert!(validate_prism_hadamard_manifest_shape(&manifest_file_paths, &config_document).is_ok());
}

#[test]
fn should_refuse_a_folded_pack_with_an_unservable_context_window() {
    let manifest_file_paths = BTreeSet::from([
        "config.json".to_owned(),
        "hadamard.json".to_owned(),
        "tokenizer.json".to_owned(),
        "model.safetensors".to_owned(),
    ]);
    let config_document = json!({"text_config": {"max_position_embeddings": 1}});

    assert!(matches!(
        validate_prism_hadamard_manifest_shape(&manifest_file_paths, &config_document),
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("context window")
    ));
}

fn kokoro_config() -> serde_json::Value {
    json!({"istftnet": {"upsample_rates": [10, 6]}, "plbert": {"num_hidden_layers": 12}, "vocab": {"a": 43}})
}

#[test]
fn should_accept_complete_speech_manifests() {
    let kokoro_files = BTreeSet::from([
        "config.json".to_owned(),
        "kokoro-v1_0.safetensors".to_owned(),
        "voices/af_heart.safetensors".to_owned(),
    ]);
    assert!(validate_speech_manifest_shape(&kokoro_files, &kokoro_config()).is_ok());
    let phonon_files = BTreeSet::from([
        "config.json".to_owned(),
        "model.safetensors".to_owned(),
        "tokenizer.json".to_owned(),
        "default-voice.safetensors".to_owned(),
    ]);
    let phonon_config = json!({"flow_lm": {"d_model": 512}, "mimi": {"sample_rate": 24000}});
    assert!(validate_speech_manifest_shape(&phonon_files, &phonon_config).is_ok());
}

#[test]
fn should_refuse_a_kokoro_manifest_without_its_default_voice() {
    let kokoro_files = BTreeSet::from([
        "config.json".to_owned(),
        "kokoro-v1_0.safetensors".to_owned(),
    ]);
    assert!(matches!(
        validate_speech_manifest_shape(&kokoro_files, &kokoro_config()),
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("voices/af_heart.safetensors")
    ));
}

#[test]
fn should_keep_the_model_type_refusal_for_an_unknown_config() {
    assert!(matches!(
        validate_speech_manifest_shape(&BTreeSet::new(), &json!({"vocab_size": 10})),
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("model_type")
    ));
}

#[test]
fn should_reject_bonsai_ane_manifest_missing_declared_vision_files() {
    let ane_manifest = json!({
        "format_version": 1,
        "architecture": "bonsai_ane",
        "embed_tokens_file": "embed_tokens.bin",
        "output_head_file": "output_head.mlmodelc",
        "chunks": [{"file_name": "chunk_00.mlmodelc", "layer_kinds": ["deltanet"]}],
        "vision": {
            "vision_tower_file": "vision_tower.mlmodelc",
            "pos_embed_file": "vision_pos_embed.bin"
        }
    });
    let files_without_vision = BTreeSet::from([
        "tokenizer.json".to_owned(),
        "embed_tokens.bin".to_owned(),
        "output_head.mlmodelc/model.mil".to_owned(),
        "chunk_00.mlmodelc/model.mil".to_owned(),
    ]);
    assert!(matches!(
        validate_bonsai_ane_manifest_shape(&files_without_vision, &ane_manifest),
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("vision_tower")
    ));
    let mut files_with_vision = files_without_vision;
    files_with_vision.insert("vision_tower.mlmodelc/model.mil".to_owned());
    files_with_vision.insert("vision_pos_embed.bin".to_owned());
    assert!(validate_bonsai_ane_manifest_shape(&files_with_vision, &ane_manifest).is_ok());
}

#[test]
fn should_validate_hybrid_qwen_ane_vision_sidecar_files_before_download() {
    let sidecar_manifest = json!({
        "format_version": 1,
        "vision_package_file": "vision_tower.mlpackage",
        "pos_embed_file": "vision_pos_embed.bin"
    });
    let incomplete_files = BTreeSet::from([
        "astronomical-ane-vision.json".to_owned(),
        "vision_pos_embed.bin".to_owned(),
    ]);
    assert!(matches!(
        validate_qwen_ane_vision_sidecar_shape(&incomplete_files, &sidecar_manifest),
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("vision_tower")
    ));

    let mut complete_files = incomplete_files;
    complete_files.insert("vision_tower.mlpackage/Data/com.apple.CoreML/model.mil".to_owned());
    assert!(validate_qwen_ane_vision_sidecar_shape(&complete_files, &sidecar_manifest).is_ok());
}

#[test]
fn should_validate_hybrid_qwen_ane_prefill_sidecar_files_before_download() {
    let sidecar_manifest = json!({
        "format_version": 1,
        "mixer_out": {
            "package_file": "mixer_out.mlpackage",
            "compiled_package_file": "mixer_out.mlmodelc"
        }
    });
    let incomplete_files = BTreeSet::from(["astronomical-ane-prefill.json".to_owned()]);
    assert!(matches!(
        validate_qwen_ane_prefill_sidecar_shape(&incomplete_files, &sidecar_manifest),
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("mixer_out")
    ));

    let mut complete_files = incomplete_files;
    complete_files.insert("mixer_out.mlpackage/Data/com.apple.CoreML/model.mil".to_owned());
    assert!(validate_qwen_ane_prefill_sidecar_shape(&complete_files, &sidecar_manifest).is_ok());

    // Parallel ANE prefill (v1.2+/v1.3: shared_expert + attn_gate without legacy mixer_out, #3698).
    let parallel_manifest = json!({
        "format_version": 1,
        "shared_expert": { "package_file": "shared_expert.mlpackage" },
        "attn_gate": { "package_file": "in_proj_z.mlpackage" }
    });
    let missing_gate_files = BTreeSet::from([
        "astronomical-ane-prefill.json".to_owned(),
        "shared_expert.mlpackage/Manifest.json".to_owned(),
    ]);
    assert!(matches!(
        validate_qwen_ane_prefill_sidecar_shape(&missing_gate_files, &parallel_manifest),
        Err(DownloadExecutablePreflightError::NotExecutable(reason))
            if reason.contains("attn_gate")
    ));
    let mut complete_parallel_files = missing_gate_files;
    complete_parallel_files.insert("in_proj_z.mlpackage/Manifest.json".to_owned());
    assert!(
        validate_qwen_ane_prefill_sidecar_shape(&complete_parallel_files, &parallel_manifest)
            .is_ok()
    );

    // Negative: zero declared slices and unsupported format_version must still fail closed.
    assert!(
        validate_qwen_ane_prefill_sidecar_shape(
            &complete_parallel_files,
            &json!({"format_version": 1})
        )
        .is_err()
    );
    assert!(
        validate_qwen_ane_prefill_sidecar_shape(
            &complete_parallel_files,
            &json!({"format_version": 99, "shared_expert": {"package_file": "shared_expert.mlpackage"}})
        )
        .is_err()
    );
}
