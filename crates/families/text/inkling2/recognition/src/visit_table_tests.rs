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

/// A folder holding the pack fixture's config and stand-ins for the files
/// discovery looks for. The caller removes it.
fn pack_folder(folder_name: &str, with_tokenizer: bool) -> std::path::PathBuf {
    let pack_directory = std::env::temp_dir().join(format!(
        "inkling2-recognition-{folder_name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&pack_directory).expect("the pack folder is created");
    std::fs::write(pack_directory.join("config.json"), PACK_LOOP).expect("config is written");
    std::fs::write(pack_directory.join("model.safetensors.index.json"), "{}")
        .expect("the weight index is written");
    std::fs::write(
        pack_directory.join("model-00001-of-00001.safetensors"),
        [0_u8; 5],
    )
    .expect("a weight file is written");
    if with_tokenizer {
        std::fs::write(pack_directory.join("tokenizer.json"), "{}")
            .expect("the tokenizer is written");
    }
    pack_directory
}

#[test]
fn should_discover_a_text_model_with_the_packs_own_context_and_size() {
    let pack_directory = pack_folder("complete", true);
    let discovered = crate::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    let discovered = discovered.expect("a complete folder is discovered");
    assert_eq!(discovered.model_size_bytes, 5);
    let model_discovery::ModelCapabilities::Chat(chat) = discovered.capabilities else {
        panic!("Inkling 2 is a chat model");
    };
    assert_eq!(chat.context_window, 1_048_576);
    assert_eq!(chat.max_input_tokens, 1_048_575);
    // Only what the engine serves is advertised (issue #2772).
    assert!(chat.supports_reasoning);
    assert!(!chat.supports_vision && !chat.supports_tool_calls);
}

#[test]
fn should_not_discover_a_folder_without_its_tokenizer() {
    let pack_directory = pack_folder("no-tokenizer", false);
    let discovered = crate::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    assert!(discovered.is_none());
}
