use super::recognizes_inkling2_model_type;

/// The least of a pack's `config.json` discovery reads.
const PACK_CONFIG: &str =
    r#"{"model_type": "inkling2_loop", "text_config": {"model_max_length": 1048576}}"#;

#[test]
fn should_recognize_only_this_familys_model_type() {
    assert!(recognizes_inkling2_model_type(Some("inkling2_loop")));
    assert!(!recognizes_inkling2_model_type(Some("qwen3_5")));
    assert!(!recognizes_inkling2_model_type(None));
}

/// A folder holding the pack fixture's config and stand-ins for the files
/// discovery looks for. The caller removes it.
fn pack_folder(folder_name: &str, with_tokenizer: bool) -> std::path::PathBuf {
    let pack_directory = std::env::temp_dir().join(format!(
        "inkling2-discovery-{folder_name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&pack_directory).expect("the pack folder is created");
    std::fs::write(pack_directory.join("config.json"), PACK_CONFIG).expect("config is written");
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
    // Only what the engine serves is advertised (issue #2775).
    assert!(chat.supports_reasoning);
    assert!(chat.supports_tool_calls);
    assert!(!chat.supports_vision);
}

#[test]
fn should_not_discover_a_folder_without_its_tokenizer() {
    let pack_directory = pack_folder("no-tokenizer", false);
    let discovered = crate::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    assert!(discovered.is_none());
}

#[test]
fn should_not_discover_a_pack_that_states_no_usable_context_length() {
    let pack_directory = pack_folder("no-context", true);
    std::fs::write(
        pack_directory.join("config.json"),
        r#"{"model_type": "inkling2_loop", "text_config": {"model_max_length": 1}}"#,
    )
    .expect("config is rewritten");
    let discovered = crate::discover_inkling2_model(&pack_directory, "publisher/pack");
    std::fs::remove_dir_all(&pack_directory).expect("the pack folder is removed");
    assert!(discovered.is_none());
}
