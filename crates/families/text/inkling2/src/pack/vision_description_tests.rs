use serde_json::{Value, json};

use crate::pack::PackDescription;
use crate::pack::refusal::PackRefusal;

fn published_config() -> Value {
    serde_json::from_str(include_str!("../fixtures/pack_config.json"))
        .expect("the pack config fixture is JSON")
}

fn refusals_with_vision_field(field: &str, stated: Value) -> Vec<PackRefusal> {
    let mut config = published_config();
    config["vision_config"][field] = stated;
    PackDescription::from_config(&config)
        .expect_err("the pack is refused")
        .refusals
}

#[test]
fn should_describe_the_published_tower_with_the_references_defaults() {
    let description = PackDescription::from_config(&published_config()).expect("served");
    let vision = description
        .vision
        .expect("the published pack carries a tower");
    assert_eq!((vision.patch_edge_pixels, vision.merge_size), (20, 2));
    assert_eq!(vision.sub_patches_per_region(), 4);
    assert_eq!(vision.sub_patch_value_count(), 20 * 20 * 3);
    assert_eq!(vision.head_dimension(), 64);
    assert_eq!(vision.mlp_hidden_size, 4096);
    assert_eq!(vision.layer_count, 23);
    assert_eq!(vision.position_grid_size, 32);
    assert!(!vision.projector_has_bias);
    // The published section states neither, so the reference's values hold.
    assert_eq!(vision.rotation_base, 10_000.0);
    assert_eq!(vision.stated_image_token_id, None);
}

#[test]
fn should_describe_a_pack_without_a_vision_section_as_text_only() {
    let mut config = published_config();
    config
        .as_object_mut()
        .expect("an object")
        .remove("vision_config");
    let description = PackDescription::from_config(&config).expect("served");
    assert_eq!(description.vision, None);
}

#[test]
fn should_read_an_image_token_id_the_pack_states() {
    let mut config = published_config();
    config["image_token_id"] = json!(200_054);
    let description = PackDescription::from_config(&config).expect("served");
    assert_eq!(
        description.vision.expect("a tower").stated_image_token_id,
        Some(200_054)
    );
}

#[test]
fn should_refuse_a_tower_whose_rows_are_not_the_text_models_width() {
    assert_eq!(
        refusals_with_vision_field("text_hidden_size", json!(4608)),
        vec![PackRefusal::Unusable {
            field: "vision_config text_hidden_size"
        }]
    );
}

#[test]
fn should_refuse_heads_that_do_not_divide_the_towers_width() {
    assert_eq!(
        refusals_with_vision_field("num_attention_heads", json!(15)),
        vec![PackRefusal::Unusable {
            field: "vision_config num_attention_heads"
        }]
    );
}

#[test]
fn should_refuse_a_tower_reading_other_than_three_channels() {
    assert_eq!(
        refusals_with_vision_field("num_channels", json!(4)),
        vec![PackRefusal::Unsupported {
            what: "the vision tower reads other than three colour channels"
        }]
    );
}

#[test]
fn should_list_a_towers_refusals_beside_the_text_models() {
    let mut config = published_config();
    config["vision_config"]
        .as_object_mut()
        .expect("an object")
        .remove("native_patch_size");
    config["vision_config"]["mlp_ratio"] = json!(0.0);
    config["text_config"]
        .as_object_mut()
        .expect("an object")
        .remove("rms_norm_eps");
    let refusals = PackDescription::from_config(&config)
        .expect_err("the pack is refused")
        .refusals;
    assert!(refusals.contains(&PackRefusal::Missing {
        field: "native_patch_size"
    }));
    assert!(refusals.contains(&PackRefusal::Unusable { field: "mlp_ratio" }));
    assert!(refusals.contains(&PackRefusal::Missing {
        field: "rms_norm_eps"
    }));
}
