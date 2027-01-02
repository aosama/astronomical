use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::drafter_discovery::{
    DrafterPairing, is_bundled_drafter_directory, paired_drafter_directory,
};

/// The folder Astronomical's own packages keep their drafter in.
const BUNDLED_DRAFTER_DIRECTORY_NAME: &str = "drafter";
/// The folder community packs for Apple Silicon keep their drafter in.
const COMMUNITY_DRAFTER_DIRECTORY_NAME: &str = "dflash";

const TARGET_27B: DrafterPairing = DrafterPairing {
    target_layer_count: 64,
    target_hidden_size: 5120,
    target_vocabulary_size: 248_320,
    target_residual_lane_count: 1,
    supports_multi_lane_single_stream_taps: false,
    supports_final_norm_tap: false,
};

/// A DFlash2 drafter configuration for a target with `target_layer_count` layers.
fn drafter_document(target_layer_count: i32) -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 248070, "selector_rank": 256, "selector_top_k": 16,
            "target_layer_ids": [5, 19, 33, 47, 61]
        },
        "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408,
        "is_causal": false,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
        "num_target_layers": target_layer_count, "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "sliding_window": 2048, "vocab_size": 248320
    })
}

/// A first-generation DFlash drafter configuration for the same target.
fn first_generation_drafter_document(target_layer_count: i32) -> Value {
    let mut document = drafter_document(target_layer_count);
    document["architectures"] = json!(["DFlashDraftModel"]);
    document
        .as_object_mut()
        .expect("an object")
        .remove("is_causal");
    let dflash = document["dflash_config"]
        .as_object_mut()
        .expect("an object");
    for second_generation_field in [
        "conv_group_size",
        "conv_kernel_size",
        "selector_rank",
        "selector_top_k",
    ] {
        dflash.remove(second_generation_field);
    }
    document
}

fn write_config(model_directory: &Path, document: &Value) {
    std::fs::create_dir_all(model_directory).expect("the model directory is created");
    std::fs::write(
        model_directory.join("config.json"),
        serde_json::to_vec(document).expect("the document serializes"),
    )
    .expect("the config is written");
}

/// A `huggingface_hub_cache` snapshot directory for `organization/name`.
fn hub_snapshot(hub_root: &Path, organization: &str, name: &str) -> PathBuf {
    hub_root
        .join(format!("models--{organization}--{name}"))
        .join("snapshots")
        .join("0123abcd")
}

#[test]
fn should_discover_paired_drafters_across_hub_and_plain_libraries_and_prefer_dflash2_over_v1() {
    let hub_root = tempfile::tempdir().expect("a temporary directory");
    let hub_target = hub_snapshot(hub_root.path(), "acme", "target-27b");
    write_config(&hub_target, &json!({"model_type": "qwen3_5"}));
    let hub_drafter = hub_snapshot(hub_root.path(), "lab", "target-27b-drafter");
    write_config(&hub_drafter, &drafter_document(64));
    let found_in_hub = paired_drafter_directory(&hub_target, &TARGET_27B)
        .expect("the hub library lists")
        .expect("the hub drafter pairs");
    assert_eq!(found_in_hub.0, hub_drafter);
    assert_eq!(found_in_hub.1.target_layer_count, Some(64));

    let library_root = tempfile::tempdir().expect("a temporary directory");
    let plain_target = library_root.path().join("acme").join("target-27b");
    write_config(&plain_target, &json!({"model_type": "qwen3_5"}));
    let v1_drafter = library_root.path().join("aaa-lab").join("drafter");
    write_config(&v1_drafter, &first_generation_drafter_document(64));
    write_config(
        &library_root.path().join("other").join("mismatched"),
        &drafter_document(48),
    );
    assert_eq!(
        paired_drafter_directory(&plain_target, &TARGET_27B)
            .expect("the library lists")
            .expect("v1 drafter pairs when it is the only match")
            .0,
        v1_drafter
    );

    let v2_drafter = library_root.path().join("zzz-lab").join("drafter");
    write_config(&v2_drafter, &drafter_document(64));
    let (preferred_dir, preferred_config) = paired_drafter_directory(&plain_target, &TARGET_27B)
        .expect("the library lists")
        .expect("DFlash2 wins over DFlash v1");
    assert_eq!(preferred_dir, v2_drafter);
    assert_eq!(
        preferred_config.generation,
        crate::speculative_decoding::dflash_drafter::DrafterGeneration::DFlash2
    );
}

#[test]
fn should_prefer_bundled_drafter_and_dflash_subdirectories_with_library_fallback() {
    let synthetic_target = PathBuf::from("/library/community/ternary-27b");
    assert!(is_bundled_drafter_directory(
        &synthetic_target,
        &synthetic_target.join(BUNDLED_DRAFTER_DIRECTORY_NAME),
    ));
    assert!(is_bundled_drafter_directory(
        &synthetic_target,
        &synthetic_target.join(COMMUNITY_DRAFTER_DIRECTORY_NAME),
    ));
    assert!(!is_bundled_drafter_directory(
        &synthetic_target,
        &PathBuf::from("/library/lab/a-library-drafter"),
    ));
    assert!(!is_bundled_drafter_directory(
        &synthetic_target,
        &synthetic_target.join("mtp"),
    ));
    assert!(!is_bundled_drafter_directory(
        &synthetic_target,
        &synthetic_target
    ));

    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("local").join("target-27b-drafted");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let library_drafter = library_root.path().join("lab").join("a-library-drafter");
    write_config(&library_drafter, &drafter_document(64));

    let community_drafter = target.join(COMMUNITY_DRAFTER_DIRECTORY_NAME);
    write_config(&community_drafter, &drafter_document(64));
    assert_eq!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("lists")
            .expect("community dflash folder beats library")
            .0,
        community_drafter
    );

    // Bundled `drafter` (even v1) wins over both `dflash` (v2) and any library drafter.
    let bundled_drafter = target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    write_config(&bundled_drafter, &first_generation_drafter_document(64));
    assert_eq!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("lists")
            .expect("bundled drafter folder beats dflash and library")
            .0,
        bundled_drafter
    );

    // When both bundled subdirectories fail to pair, discovery falls back to the library.
    write_config(&bundled_drafter, &drafter_document(40));
    write_config(&community_drafter, &drafter_document(40));
    assert_eq!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("lists")
            .expect("library drafter serves as fallback")
            .0,
        library_drafter
    );
}

#[test]
fn should_return_none_when_library_or_bundled_drafters_mismatch_or_fail_to_parse() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    assert!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("target-only library lists")
            .is_none()
    );

    write_config(
        &target.join(COMMUNITY_DRAFTER_DIRECTORY_NAME),
        &drafter_document(40),
    );
    write_config(
        &library_root.path().join("lab").join("wrong-layers"),
        &drafter_document(48),
    );
    let mut other_architecture = drafter_document(64);
    other_architecture["architectures"] = json!(["SomeOtherDraftModel"]);
    write_config(
        &library_root.path().join("lab").join("other-kind"),
        &other_architecture,
    );
    let broken_dir = library_root.path().join("lab").join("broken");
    std::fs::create_dir_all(&broken_dir).expect("broken directory created");
    std::fs::write(broken_dir.join("config.json"), b"not json").expect("broken config written");

    assert!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("library with invalid candidates lists")
            .is_none()
    );
}

#[test]
fn should_discover_speculators_dflash2_and_pair_pre_layer_multi_lane_targets_up_to_final_mixer() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target_27b = library_root.path().join("acme").join("target-27b");
    write_config(&target_27b, &json!({"model_type": "qwen3_5"}));
    let bundled_27b = target_27b.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    let mut speculators_27b =
        super::dflash_drafter::drafter_configuration_tests::speculators_27b_dflash2_document();
    write_config(&bundled_27b, &speculators_27b);
    let found_27b = paired_drafter_directory(&target_27b, &TARGET_27B)
        .expect("lists")
        .expect("speculators DFlash2 pairs");
    assert_eq!(found_27b.0, bundled_27b);
    assert_eq!(found_27b.1.head_dimension, 256);

    speculators_27b["speculators_config"]["algorithm"] = json!("dspark");
    write_config(&bundled_27b, &speculators_27b);
    assert!(
        paired_drafter_directory(&target_27b, &TARGET_27B)
            .expect("lists")
            .is_none()
    );

    let qwen4_target = library_root.path().join("acme").join("qwen4-35b");
    write_config(&qwen4_target, &json!({"model_type": "qwen4_moe"}));
    let qwen4_drafter_dir = qwen4_target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    let mut qwen4_speculator =
        super::dflash_drafter::drafter_configuration_tests::speculators_qwen4_35b_dflash2_document(
        );
    let multi_lane_40 = DrafterPairing {
        target_layer_count: 40,
        target_hidden_size: 2048,
        target_vocabulary_size: 248_320,
        target_residual_lane_count: 4,
        supports_multi_lane_single_stream_taps: true,
        supports_final_norm_tap: false,
    };
    for valid_last_tap in [39, 40] {
        qwen4_speculator["aux_hidden_state_layer_ids"] = json!([0, 3, 28, 35, valid_last_tap]);
        write_config(&qwen4_drafter_dir, &qwen4_speculator);
        assert_eq!(
            paired_drafter_directory(&qwen4_target, &multi_lane_40)
                .expect("lists")
                .expect("pre-layer taps up to final mixer pair")
                .0,
            qwen4_drafter_dir
        );
    }

    let single_stream_40 = DrafterPairing {
        target_residual_lane_count: 1,
        supports_multi_lane_single_stream_taps: false,
        ..multi_lane_40
    };
    assert!(
        paired_drafter_directory(&qwen4_target, &single_stream_40)
            .expect("lists")
            .is_none()
    );

    qwen4_speculator["aux_hidden_state_layer_ids"] = json!([0, 3, 28, 35, 41]);
    write_config(&qwen4_drafter_dir, &qwen4_speculator);
    assert!(
        paired_drafter_directory(&qwen4_target, &multi_lane_40)
            .expect("lists")
            .is_none()
    );
}

#[test]
fn should_enforce_multi_lane_tap_support_and_post_layer_bounds_for_null_target_count_drafters() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("qwen4-35b");
    write_config(&target, &json!({"model_type": "qwen4_moe"}));
    let mut drafter = drafter_document(40);
    drafter["hidden_size"] = json!(2048);
    drafter["num_target_layers"] = Value::Null;
    drafter["dflash_config"]["num_target_layers"] = Value::Null;
    drafter["dflash_config"]["target_layer_ids"] = json!([19, 23, 27, 31, 35]);
    let drafter_dir = library_root.path().join("lab").join("qwen4-dflash2");
    write_config(&drafter_dir, &drafter);

    let unsupported_multi_lane = DrafterPairing {
        target_layer_count: 40,
        target_hidden_size: 2048,
        target_vocabulary_size: 248_320,
        target_residual_lane_count: 4,
        supports_multi_lane_single_stream_taps: false,
        supports_final_norm_tap: false,
    };
    assert!(
        paired_drafter_directory(&target, &unsupported_multi_lane)
            .expect("lists")
            .is_none()
    );

    // Multi-lane targets capture layer L < N-1 from layer L+1 and layer N-1 from the final mixer,
    // so tap 35 pairs on 40-layer and boundary 36-layer targets, and is refused on 35-layer targets.
    for valid_layer_count in [40, 36] {
        let supported_pairing = DrafterPairing {
            target_layer_count: valid_layer_count,
            supports_multi_lane_single_stream_taps: true,
            ..unsupported_multi_lane
        };
        assert_eq!(
            paired_drafter_directory(&target, &supported_pairing)
                .expect("lists")
                .expect("pairs within multi-lane tap bounds")
                .0,
            drafter_dir
        );
    }

    let short_35_layer = DrafterPairing {
        target_layer_count: 35,
        supports_multi_lane_single_stream_taps: true,
        ..unsupported_multi_lane
    };
    assert!(
        paired_drafter_directory(&target, &short_35_layer)
            .expect("lists")
            .is_none()
    );
}

#[test]
fn should_gate_final_norm_tap_pairing_for_single_stream_targets() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("inkling2-mini");
    write_config(&target, &json!({"model_type": "inkling2_loop"}));
    let mut drafter = drafter_document(48);
    drafter["hidden_size"] = json!(2304);
    drafter["vocab_size"] = json!(201_024);
    drafter["dflash_config"]["mask_token_id"] = json!(200_056);
    drafter["dflash_config"]["target_layer_ids"] = json!([5, 23, 41, 48]);
    drafter["dflash_config"]["final_logit_softcapping"] = json!(30.0);
    drafter["dflash_config"]["selector_softcap_mode"] = json!("after_correction");
    let bundled_dir = target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    write_config(&bundled_dir, &drafter);

    let without_final_norm_tap = DrafterPairing {
        target_layer_count: 48,
        target_hidden_size: 2304,
        target_vocabulary_size: 201_024,
        target_residual_lane_count: 1,
        supports_multi_lane_single_stream_taps: false,
        supports_final_norm_tap: false,
    };
    assert!(
        paired_drafter_directory(&target, &without_final_norm_tap)
            .expect("lists")
            .is_none()
    );

    let with_final_norm_tap = DrafterPairing {
        supports_final_norm_tap: true,
        ..without_final_norm_tap
    };
    let (found_dir, found_config) = paired_drafter_directory(&target, &with_final_norm_tap)
        .expect("lists")
        .expect("Inkling-2 drafter pairs when final-norm tap is supported");
    assert_eq!(found_dir, bundled_dir);
    assert_eq!(found_config.post_edge_logit_softcap(), Some(30.0));
}
