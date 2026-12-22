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
fn should_find_a_pairing_drafter_in_the_huggingface_hub_cache_layout() {
    let hub_root = tempfile::tempdir().expect("a temporary directory");
    let target = hub_snapshot(hub_root.path(), "acme", "target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let drafter = hub_snapshot(hub_root.path(), "lab", "target-27b-drafter");
    write_config(&drafter, &drafter_document(64));
    let found = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("the drafter pairs");
    assert_eq!(found.0, drafter);
    assert_eq!(found.1.target_layer_count, Some(64));
}

#[test]
fn should_find_a_pairing_drafter_in_a_plain_library_layout() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let drafter = library_root.path().join("lab").join("target-27b-drafter");
    write_config(&drafter, &drafter_document(64));
    let found = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("the drafter pairs");
    assert_eq!(found.0, drafter);
}

#[test]
fn should_pass_over_a_drafter_built_for_another_target_shape() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    write_config(
        &library_root.path().join("lab").join("other-drafter"),
        &drafter_document(48),
    );
    assert!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("the library lists")
            .is_none()
    );
}

#[test]
fn should_pass_over_drafters_it_does_not_implement_and_unreadable_configs() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    // A drafter of another architecture, and a config that is not JSON.
    let mut other_architecture = drafter_document(64);
    other_architecture["architectures"] = json!(["SomeOtherDraftModel"]);
    write_config(
        &library_root.path().join("lab").join("other-kind"),
        &other_architecture,
    );
    let broken = library_root.path().join("lab").join("broken");
    std::fs::create_dir_all(&broken).expect("the directory is created");
    std::fs::write(broken.join("config.json"), b"not json").expect("the file is written");
    assert!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("the library lists")
            .is_none()
    );
}

#[test]
fn should_find_nothing_for_a_library_with_only_the_target() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    assert!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("the library lists")
            .is_none()
    );
}

/// A drafter in the target's own `drafter` folder belongs to that model and
/// wins over a library drafter of the same shape, so a draft-tree build and
/// its plain twin can share one library.
#[test]
fn should_prefer_the_drafter_bundled_inside_the_target_directory() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("local").join("target-27b-drafted");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let bundled_drafter = target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    write_config(&bundled_drafter, &drafter_document(64));
    write_config(
        &library_root.path().join("lab").join("a-library-drafter"),
        &drafter_document(64),
    );

    let found = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("the bundled drafter pairs");

    assert_eq!(found.0, bundled_drafter);
}

#[test]
fn should_fall_back_to_the_library_when_the_bundled_drafter_does_not_pair() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("local").join("target-27b-drafted");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    write_config(
        &target.join(BUNDLED_DRAFTER_DIRECTORY_NAME),
        &drafter_document(40),
    );
    let library_drafter = library_root.path().join("lab").join("a-library-drafter");
    write_config(&library_drafter, &drafter_document(64));

    let found = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("the library drafter pairs");

    assert_eq!(found.0, library_drafter);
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

#[test]
fn should_prefer_a_dflash2_library_drafter_over_an_earlier_dflash_one() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let first_generation = library_root.path().join("aaa-lab").join("drafter");
    write_config(&first_generation, &first_generation_drafter_document(64));
    let second_generation = library_root.path().join("zzz-lab").join("drafter");
    write_config(&second_generation, &drafter_document(64));
    let (found_directory, found_configuration) = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("a drafter pairs");
    assert_eq!(found_directory, second_generation);
    assert_eq!(
        found_configuration.generation,
        crate::speculative_decoding::dflash_drafter::DrafterGeneration::DFlash2
    );
}

#[test]
fn should_use_a_dflash_library_drafter_when_it_is_the_only_one_that_pairs() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let first_generation = library_root.path().join("lab").join("drafter");
    write_config(&first_generation, &first_generation_drafter_document(64));
    let mismatched = library_root.path().join("other").join("drafter");
    write_config(&mismatched, &drafter_document(48));
    let (found_directory, _) = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("a drafter pairs");
    assert_eq!(found_directory, first_generation);
}

#[test]
fn should_keep_a_bundled_dflash_drafter_over_a_dflash2_library_drafter() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let bundled = target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    write_config(&bundled, &first_generation_drafter_document(64));
    write_config(
        &library_root.path().join("lab").join("drafter"),
        &drafter_document(64),
    );
    let (found_directory, _) = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("a drafter pairs");
    assert_eq!(found_directory, bundled);
}

/// Community packs keep the drafter in `dflash`, so that loaders globbing
/// `model*.safetensors` at the root do not read it as target weights; it is
/// the model's own drafter all the same.
#[test]
fn should_find_a_drafter_bundled_in_a_dflash_folder() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("community").join("ternary-27b");
    write_config(&target, &json!({"model_type": "prism_hadamard_qwen35"}));
    let community_drafter = target.join(COMMUNITY_DRAFTER_DIRECTORY_NAME);
    write_config(&community_drafter, &drafter_document(64));
    write_config(
        &library_root.path().join("lab").join("a-library-drafter"),
        &drafter_document(64),
    );

    let (found_directory, _) = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("the bundled drafter pairs");

    assert_eq!(found_directory, community_drafter);
    assert!(is_bundled_drafter_directory(&target, &found_directory));
}

#[test]
fn should_try_the_drafter_folder_before_the_dflash_folder() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("local").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));
    let astronomical_drafter = target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    write_config(
        &astronomical_drafter,
        &first_generation_drafter_document(64),
    );
    write_config(
        &target.join(COMMUNITY_DRAFTER_DIRECTORY_NAME),
        &drafter_document(64),
    );

    let (found_directory, _) = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("a bundled drafter pairs");

    assert_eq!(found_directory, astronomical_drafter);
}

#[test]
fn should_pass_over_a_dflash_folder_that_does_not_pair() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("community").join("ternary-27b");
    write_config(&target, &json!({"model_type": "prism_hadamard_qwen35"}));
    write_config(
        &target.join(COMMUNITY_DRAFTER_DIRECTORY_NAME),
        &drafter_document(40),
    );

    assert!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("the library lists")
            .is_none()
    );
}

#[test]
fn should_not_call_a_library_drafter_or_another_folder_bundled() {
    let target = PathBuf::from("/library/community/ternary-27b");

    assert!(is_bundled_drafter_directory(
        &target,
        &target.join("drafter")
    ));
    assert!(!is_bundled_drafter_directory(
        &target,
        &PathBuf::from("/library/lab/a-library-drafter")
    ));
    assert!(!is_bundled_drafter_directory(&target, &target.join("mtp")));
    assert!(!is_bundled_drafter_directory(&target, &target));
}

#[test]
fn should_refuse_single_stream_drafter_on_multi_lane_target_without_tap_support() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("qwen4-35b");
    write_config(&target, &json!({"model_type": "qwen4_moe"}));
    let mut drafter = drafter_document(40);
    drafter["hidden_size"] = json!(2048);
    drafter["dflash_config"]["target_layer_ids"] = json!([19, 23, 27, 31, 35]);
    write_config(&library_root.path().join("lab").join("dflash2"), &drafter);

    let unsupported_multi_lane = DrafterPairing {
        target_layer_count: 40,
        target_hidden_size: 2048,
        target_vocabulary_size: 248_320,
        target_residual_lane_count: 4,
        supports_multi_lane_single_stream_taps: false,
    };
    assert!(
        paired_drafter_directory(&target, &unsupported_multi_lane)
            .expect("the library lists")
            .is_none()
    );
}

#[test]
fn should_pair_null_target_layer_count_drafter_with_supported_multi_lane_target_within_bounds() {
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

    let supported_40_layer = DrafterPairing {
        target_layer_count: 40,
        target_hidden_size: 2048,
        target_vocabulary_size: 248_320,
        target_residual_lane_count: 4,
        supports_multi_lane_single_stream_taps: true,
    };
    let found = paired_drafter_directory(&target, &supported_40_layer)
        .expect("the library lists")
        .expect("the drafter pairs");
    assert_eq!(found.0, drafter_dir);

    // Boundary: multi-lane targets capture layer L < N-1 from layer L+1's
    // attention hyper-connection and layer N-1 from the final hyper_connection_mixer,
    // so a 36-layer target supplies tap 35 while a 35-layer target rejects it.
    let exact_last_layer_target = DrafterPairing {
        target_layer_count: 36,
        ..supported_40_layer
    };
    assert_eq!(
        paired_drafter_directory(&target, &exact_last_layer_target)
            .expect("the library lists")
            .expect("tap 35 is the final layer of a 36-layer multi-lane target")
            .0,
        drafter_dir
    );
    let out_of_bounds_tap_target = DrafterPairing {
        target_layer_count: 35,
        ..supported_40_layer
    };
    assert!(
        paired_drafter_directory(&target, &out_of_bounds_tap_target)
            .expect("the library lists")
            .is_none()
    );
}

#[test]
fn should_discover_speculators_dflash2_drafter_and_ignore_non_dflash_speculators() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("target-27b");
    write_config(&target, &json!({"model_type": "qwen3_5"}));

    let speculators_drafter = target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    let speculators_document =
        super::dflash_drafter::drafter_configuration_tests::speculators_27b_dflash2_document();
    write_config(&speculators_drafter, &speculators_document);

    let found = paired_drafter_directory(&target, &TARGET_27B)
        .expect("the library lists")
        .expect("the speculators drafter pairs");
    assert_eq!(found.0, speculators_drafter);
    assert_eq!(found.1.head_dimension, 256);

    let mut dspark_document = speculators_document;
    dspark_document["speculators_config"]["algorithm"] = json!("dspark");
    write_config(&speculators_drafter, &dspark_document);
    assert!(
        paired_drafter_directory(&target, &TARGET_27B)
            .expect("the library lists")
            .is_none()
    );
}

#[test]
fn should_pair_pre_layer_speculators_on_multi_lane_targets_up_to_final_mixer_and_reject_overflow() {
    let library_root = tempfile::tempdir().expect("a temporary directory");
    let target = library_root.path().join("acme").join("qwen4-35b");
    write_config(&target, &json!({"model_type": "qwen4_moe"}));
    let drafter_dir = target.join(BUNDLED_DRAFTER_DIRECTORY_NAME);
    let mut speculator =
        super::dflash_drafter::drafter_configuration_tests::speculators_qwen4_35b_dflash2_document(
        );
    write_config(&drafter_dir, &speculator);

    let multi_lane_40 = DrafterPairing {
        target_layer_count: 40,
        target_hidden_size: 2048,
        target_vocabulary_size: 248_320,
        target_residual_lane_count: 4,
        supports_multi_lane_single_stream_taps: true,
    };
    assert_eq!(
        paired_drafter_directory(&target, &multi_lane_40)
            .expect("the library lists")
            .expect("pre-layer [0, 3, 28, 35, 39] pairs with 40-layer multi-lane target")
            .0,
        drafter_dir
    );

    speculator["aux_hidden_state_layer_ids"] = json!([0, 3, 28, 35, 40]);
    write_config(&drafter_dir, &speculator);
    assert_eq!(
        paired_drafter_directory(&target, &multi_lane_40)
            .expect("the library lists")
            .expect("pre-layer final mixer tap 40 pairs with 40-layer multi-lane target")
            .0,
        drafter_dir
    );

    let single_stream_40 = DrafterPairing {
        target_residual_lane_count: 1,
        supports_multi_lane_single_stream_taps: false,
        ..multi_lane_40
    };
    assert!(
        paired_drafter_directory(&target, &single_stream_40)
            .expect("the library lists")
            .is_none(),
        "single-stream 40-layer target must reject tap 40"
    );

    speculator["aux_hidden_state_layer_ids"] = json!([0, 3, 28, 35, 41]);
    write_config(&drafter_dir, &speculator);
    assert!(
        paired_drafter_directory(&target, &multi_lane_40)
            .expect("the library lists")
            .is_none(),
        "40-layer multi-lane target must reject tap 41"
    );
}
