//! What the Inkling 2 Mini journey needs to find the pack and read its
//! reference fixture (issue #2775).

use std::path::PathBuf;

use config::AstronomicalConfig;

/// The pack's folder under a model directory: publisher, then name.
const PACK_FOLDER: &str = "mlx-community/Inkling-2-Mini-4bit";

/// Finds the pack under the configured model directories.
pub(super) fn inkling2_model_directory() -> PathBuf {
    let astronomical_config = AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration should load for model acceptance");
    for model_directory_root in astronomical_config.model_directories() {
        let pack_directory = model_directory_root.join(PACK_FOLDER);
        if pack_directory.join("config.json").is_file() {
            return pack_directory;
        }
    }
    panic!("no configured model directory contains {PACK_FOLDER}");
}

/// The token ids one entry of the reference fixture lists.
pub(super) fn reference_token_ids(token_id_list: &serde_json::Value) -> Vec<u32> {
    let listed_token_ids = token_id_list.as_array().expect("a token id list");
    let mut token_ids = Vec::with_capacity(listed_token_ids.len());
    for listed_token_id in listed_token_ids {
        let token_id = listed_token_id.as_u64().expect("a token id is a number");
        token_ids.push(u32::try_from(token_id).expect("a token id fits u32"));
    }
    token_ids
}

/// One user question, decoded greedily, built from the JSON the daemon
/// sends. A thinking budget of zero asks for a direct answer.
pub(super) fn greedy_chat_command(
    model_id: &str,
    question: &str,
    thinking_budget: Option<u16>,
) -> ipc_protocol::ChatGenerationCommand {
    serde_json::from_value(serde_json::json!({
        "request_id": 1,
        "model": model_id,
        "messages": [{"role": "user", "content": question}],
        "tools": [],
        "tool_choice": {"kind": "auto"},
        "settings": {
            "max_output_tokens": 128,
            "temperature_thousandths": 0,
            "top_p_thousandths": null,
            "seed": null,
            "thinking_budget": thinking_budget,
        },
    }))
    .expect("the chat command is well formed")
}
