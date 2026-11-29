use serde_json::json;

use super::{FULL_ATTENTION_PHYSICAL_LAYERS, InklingLoopConfigError, VISIT_COUNT, parsed_loop};
use crate::family_description::recognizes_inkling2_model_type;

const PACK_LOOP: &str = include_str!("fixtures/inkling2_loop_config.json");

fn pack_config() -> serde_json::Value {
    serde_json::from_str(PACK_LOOP).expect("the pack fixture is json")
}

#[test]
fn should_schedule_the_pack_as_forty_eight_visits() {
    let parsed = parsed_loop(&pack_config()).expect("the pack is a fixed loop");
    assert_eq!(parsed.visits.len(), VISIT_COUNT);
    assert_eq!(parsed.unpadded_vocabulary_size, 200_058);
    assert_eq!(parsed.end_of_sequence_token_id, 200_006);
    assert_eq!(parsed.target_layer_ids, vec![5, 23, 41, 48]);
    let full_visits: Vec<usize> = parsed
        .visits
        .iter()
        .filter(|visit| visit.is_full_attention)
        .map(|visit| visit.visit_index)
        .collect();
    assert_eq!(full_visits, vec![5, 11, 17, 23, 29, 35, 41, 47]);
    let full_layers: Vec<usize> = parsed
        .visits
        .iter()
        .filter(|visit| visit.is_full_attention)
        .map(|visit| visit.physical_layer)
        .collect();
    assert!(
        full_layers
            .iter()
            .all(|layer| FULL_ATTENTION_PHYSICAL_LAYERS.contains(layer))
    );
    assert_eq!(
        parsed
            .visits
            .iter()
            .filter(|visit| visit.physical_layer == 11)
            .count(),
        3
    );
    assert!(
        parsed.target_layer_ids.contains(&48)
            && parsed.visits.iter().all(|visit| visit.visit_index != 48)
    );
}

#[test]
fn should_refuse_a_variable_loop() {
    let mut config = pack_config();
    config["text_config"]["loop_config"]["is_varloop"] = json!(true);
    assert_eq!(
        parsed_loop(&config),
        Err(InklingLoopConfigError::VariableLoop)
    );
}

#[test]
fn should_treat_the_first_visit_as_the_layer_without_an_attention_query() {
    let parsed = parsed_loop(&pack_config()).expect("the pack is a fixed loop");
    assert!(!parsed.visits[0].has_attention_input_query);
    assert!(parsed.visits[1].has_attention_input_query);
    assert_eq!(parsed.visits[0].physical_layer, 0);
    assert_eq!(parsed.visits[6].physical_layer, 6);
    assert_eq!(parsed.visits[6].pass_index, 0);
    assert_eq!(parsed.visits[18].pass_index, 1);
    assert_eq!(parsed.visits[47].physical_layer, 23);
}

#[test]
fn should_not_recognize_a_folder_that_is_not_this_model() {
    assert!(!recognizes_inkling2_model_type(Some("qwen3_5")));
    assert!(!recognizes_inkling2_model_type(None));
    assert!(recognizes_inkling2_model_type(Some("inkling2_loop")));
    assert_eq!(
        parsed_loop(&json!({"model_type": "qwen3_5"})),
        Err(InklingLoopConfigError::NotThisModel)
    );
}
