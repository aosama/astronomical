use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;

use super::{Inkling2ChatStart, Inkling2StartupError, start_inkling2_chat};

fn chat_start(model_directory: std::path::PathBuf) -> Inkling2ChatStart {
    Inkling2ChatStart {
        model_directory,
        model_id: "publisher/pack".to_owned(),
        active_memory_limit_bytes: 1_073_741_824,
        mlx_buffer_cache_limit_bytes: 1_073_741_824,
        maximum_context_tokens: 4_096,
        maximum_output_tokens: 256,
        chunking: worker_chunking_with_prompt_chunks(None, 4_096),
        performance_attribution_enabled: false,
        astro_ssd_prompt_cache: None,
    }
}

/// A folder under the system's temporary directory. The caller removes it.
fn empty_folder(folder_name: &str) -> std::path::PathBuf {
    let folder = std::env::temp_dir().join(format!(
        "inkling2-startup-{folder_name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&folder).expect("the folder is created");
    folder
}

#[test]
fn should_refuse_a_folder_without_a_tokenizer() {
    let folder = empty_folder("no-tokenizer");
    let startup = start_inkling2_chat(chat_start(folder.clone()));
    std::fs::remove_dir_all(&folder).expect("the folder is removed");
    assert!(matches!(
        startup.err(),
        Some(Inkling2StartupError::ChatFormat(_))
    ));
}

#[test]
fn should_refuse_a_tokenizer_without_the_chat_formats_control_tokens() {
    let folder = empty_folder("foreign-tokenizer");
    // A valid tokenizer of another model: one ordinary token, no control
    // tokens.
    let foreign_tokenizer = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"a":0},"merges":[]}}"#;
    crate::chat::chat_test_support::write_chat_format_files(&folder);
    std::fs::write(folder.join("tokenizer.json"), foreign_tokenizer)
        .expect("the tokenizer is written");
    let startup = start_inkling2_chat(chat_start(folder.clone()));
    std::fs::remove_dir_all(&folder).expect("the folder is removed");
    let Some(Inkling2StartupError::ChatFormat(reason)) = startup.err() else {
        panic!("a foreign tokenizer is refused as an unusable chat format");
    };
    assert!(reason.contains("token"), "{reason}");
}

#[test]
fn should_refuse_a_folder_whose_config_is_not_this_model() {
    let folder = empty_folder("foreign-config");
    crate::chat::chat_test_support::write_chat_format_files(&folder);
    std::fs::write(folder.join("config.json"), r#"{"model_type":"qwen3_5"}"#)
        .expect("the config is written");
    let startup = start_inkling2_chat(chat_start(folder.clone()));
    std::fs::remove_dir_all(&folder).expect("the folder is removed");
    assert!(matches!(
        startup.err(),
        Some(Inkling2StartupError::Artifact(_))
    ));
}

#[test]
fn should_refuse_a_folder_with_a_tokenizer_but_no_chat_template() {
    let folder = empty_folder("no-template");
    crate::chat::chat_test_support::write_chat_format_files(&folder);
    std::fs::remove_file(folder.join("chat_template.jinja")).expect("the template is removed");
    let startup = start_inkling2_chat(chat_start(folder.clone()));
    std::fs::remove_dir_all(&folder).expect("the folder is removed");
    let Some(Inkling2StartupError::ChatFormat(reason)) = startup.err() else {
        panic!("a pack without a chat template is refused as an unusable chat format");
    };
    assert!(reason.contains("chat template"), "{reason}");
}
