use serde_json::{Value, json};

use super::{AttentionSpan, LoopedCore, PackDescription};
use crate::pack::refusal::PackRefusal;

/// The first published pack's `config.json`, without its drafter section.
fn published_config() -> Value {
    serde_json::from_str(include_str!("../fixtures/pack_config.json"))
        .expect("the pack config fixture is JSON")
}

fn refusals_of(config: &Value) -> Vec<PackRefusal> {
    PackDescription::from_config(config)
        .expect_err("the pack is refused")
        .refusals
}

#[test]
fn should_describe_the_published_pack_from_its_own_configuration() {
    let description = PackDescription::from_config(&published_config()).expect("served");
    assert_eq!(description.layers.len(), 24);
    assert_eq!(
        description.core,
        Some(LoopedCore {
            layers: 6..18,
            pass_count: 3
        })
    );
    assert_eq!(
        description.layers[5].attention_span,
        AttentionSpan::WholeContext
    );
    assert_eq!(
        description.layers[4].attention_span,
        AttentionSpan::SlidingWindow
    );
    assert!(description.layers[0].opens_residual_block);
    assert!(description.layers[18].opens_residual_block);
    assert!(!description.layers[23].opens_residual_block);
    assert_eq!(description.hidden_size, 2304);
    assert_eq!(description.attention.key_value_width(), 8 * 128);
    assert_eq!(description.scored_vocabulary_size, 200_058);
    assert_eq!(description.maximum_position_count, 1_048_576);
    assert_eq!(description.activation_element_bytes, 2);
    assert_eq!(
        (
            description.affine_packing.group_size,
            description.affine_packing.bits
        ),
        (64, 4)
    );
}

#[test]
fn should_describe_a_pack_with_no_loop_when_none_is_stated_or_it_runs_once() {
    let mut no_loop_config = published_config();
    no_loop_config["text_config"]
        .as_object_mut()
        .expect("the text config is an object")
        .remove("loop_config");
    assert_eq!(
        PackDescription::from_config(&no_loop_config)
            .expect("served")
            .core,
        None
    );
    let mut one_pass = published_config();
    one_pass["text_config"]["loop_config"]["num_passes"] = json!(1);
    assert_eq!(
        PackDescription::from_config(&one_pass)
            .expect("served")
            .core,
        None
    );
    let mut empty_core = published_config();
    empty_core["text_config"]["loop_config"]["core_end"] = json!(6);
    assert_eq!(
        PackDescription::from_config(&empty_core)
            .expect("served")
            .core,
        None
    );
}

#[test]
fn should_list_every_reason_a_pack_cannot_be_served_at_once() {
    let mut config = published_config();
    config["text_config"]["loop_config"]["is_varloop"] = json!(true);
    config["text_config"]["n_shared_experts"] = json!(2);
    config["text_config"]["swa_head_dim"] = json!(64);
    config["text_config"]
        .as_object_mut()
        .expect("the text config is an object")
        .remove("hidden_size");
    config["quantization"]["bits"] = json!(-4);
    config["text_config"]["torch_dtype"] = json!("float64");
    let refusals = refusals_of(&config);
    assert_eq!(refusals.len(), 6, "{refusals:?}");
    assert!(refusals.contains(&PackRefusal::Unusable {
        field: "torch_dtype"
    }));
    assert!(refusals.contains(&PackRefusal::Missing {
        field: "hidden_size"
    }));
    assert!(refusals.contains(&PackRefusal::Unusable { field: "bits" }));
    assert!(refusals.contains(&PackRefusal::Unsupported {
        what: "the core runs a variable number of times"
    }));
    let message = PackDescription::from_config(&config)
        .expect_err("refused")
        .to_string();
    assert!(message.contains("shared experts") && message.contains("head shapes"));
}

#[test]
fn should_refuse_a_core_or_a_sliding_layer_outside_the_layers() {
    let mut core_past_the_end = published_config();
    core_past_the_end["text_config"]["loop_config"]["core_end"] = json!(25);
    assert_eq!(
        refusals_of(&core_past_the_end),
        vec![PackRefusal::Unusable {
            field: "loop_config core range"
        }]
    );
    let mut sliding_layer_past_the_end = published_config();
    sliding_layer_past_the_end["text_config"]["local_layer_ids"] = json!([0, 24]);
    assert_eq!(
        refusals_of(&sliding_layer_past_the_end),
        vec![PackRefusal::Unusable {
            field: "local_layer_ids"
        }]
    );
}

#[test]
fn should_refuse_a_core_that_starts_inside_a_residual_block_and_serve_one_that_opens_it() {
    let mut inside_a_block = published_config();
    inside_a_block["text_config"]["loop_config"]["core_start"] = json!(7);
    assert_eq!(
        refusals_of(&inside_a_block),
        vec![PackRefusal::Unsupported {
            what: "the repeated core starts inside a residual block"
        }]
    );
    let mut opening_a_block = published_config();
    opening_a_block["text_config"]["loop_config"]["core_start"] = json!(12);
    let description = PackDescription::from_config(&opening_a_block).expect("served");
    assert_eq!(description.core.map(|core| core.layers), Some(12..18));
}

#[test]
fn should_accept_nvfp4_top_mode_with_per_tensor_affine_overrides_and_refuse_invalid_overrides() {
    let mut optiq_config = published_config();
    optiq_config["quantization"] = json!({
        "mode": "nvfp4",
        "bits": 4,
        "group_size": 16,
        "model.language_model.embed_tokens": { "mode": "affine", "bits": 8, "group_size": 64 },
        "model.language_model.layers.0.self_attn.q_proj": { "mode": "affine", "bits": 8, "group_size": 64 },
        "lm_head": { "mode": "affine", "bits": 4, "group_size": 64 }
    });
    let description = PackDescription::from_config(&optiq_config).expect("OptiQ pack served");
    assert_eq!(
        description
            .affine_packing_for("model.language_model.embed_tokens")
            .bits,
        8
    );
    assert_eq!(description.affine_packing_for("lm_head").bits, 4);
    assert_eq!(description.affine_packing_for("lm_head").group_size, 64);

    let mut nvfp4_without_overrides = published_config();
    nvfp4_without_overrides["quantization"] =
        json!({ "mode": "nvfp4", "bits": 4, "group_size": 16 });
    assert_eq!(
        refusals_of(&nvfp4_without_overrides),
        vec![PackRefusal::Unsupported {
            what: "the projections are not packed as affine codes"
        }]
    );

    let mut non_affine_override = optiq_config.clone();
    non_affine_override["quantization"]["lm_head"] =
        json!({ "mode": "mxfp8", "bits": 8, "group_size": 32 });
    assert_eq!(
        refusals_of(&non_affine_override),
        vec![PackRefusal::Unsupported {
            what: "a per-tensor quantization override is not affine"
        }]
    );
}

#[test]
fn should_refuse_a_folder_without_a_readable_configuration() {
    let missing = PackDescription::read(std::path::Path::new("/nonexistent-inkling2-pack"));
    assert!(missing.is_err());
    assert_eq!(
        refusals_of(&json!({})).first(),
        Some(&PackRefusal::Missing {
            field: "num_hidden_layers"
        })
    );
}
