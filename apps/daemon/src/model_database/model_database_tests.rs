use std::fs;

use config::{ChatModelCapabilities, DiscoveredModel, ModelCapabilities};
use ipc_protocol::{ChatMessage, ChatPinnedPrefixBreakpoint, MAX_PINNED_PREFIX_BREAKPOINTS};
use model_sql_contract::patch::{ConflictResolution, KnowledgeEntryKind};
use tempfile::tempdir;

use super::disk_schema::describe_discovered_model_schema;
use super::pack_registry::{
    KnowledgePackError, KnowledgePackRegistry, UpsertKnowledgeEntryRequest,
};
use super::serving_attachment::apply_attached_knowledge_pack;

fn entry_req(
    entry_kind: KnowledgeEntryKind,
    subject: &str,
    relation: &str,
    value: &str,
    on_conflict: ConflictResolution,
) -> UpsertKnowledgeEntryRequest {
    UpsertKnowledgeEntryRequest {
        model: None,
        entry_kind,
        subject: subject.to_owned(),
        relation: relation.to_owned(),
        value: value.to_owned(),
        on_conflict,
    }
}

#[test]
fn should_persist_knowledge_pack_enforce_unique_conflicts_and_reject_empty_attachment() {
    let temp = tempdir().expect("tempdir");
    let registry = KnowledgePackRegistry::for_state_directory(temp.path());

    assert!(matches!(
        registry.set_attachment("qwen4-test", "qwen4", true),
        Err(KnowledgePackError::InvalidEntry(_))
    ));

    let inserted = registry
        .upsert_entry(
            "qwen4-test",
            "qwen4",
            &entry_req(
                KnowledgeEntryKind::SingleFact,
                "The king of Zotopia",
                "is",
                "Rakoon",
                ConflictResolution::Abort,
            ),
        )
        .expect("insert single fact");
    assert_eq!(inserted.store.records.len(), 1);

    let conflict = registry.upsert_entry(
        "qwen4-test",
        "qwen4",
        &entry_req(
            KnowledgeEntryKind::SingleFact,
            "The king of Zotopia",
            "is",
            "Fox",
            ConflictResolution::Abort,
        ),
    );
    assert!(matches!(
        conflict,
        Err(KnowledgePackError::UniqueConflict { record_id: 1, .. })
    ));

    let updated = registry
        .upsert_entry(
            "qwen4-test",
            "qwen4",
            &entry_req(
                KnowledgeEntryKind::SingleFact,
                "The king of Zotopia",
                "is",
                "Fox",
                ConflictResolution::Update,
            ),
        )
        .expect("update single fact");
    assert_eq!(updated.store.records.len(), 1);
    assert_eq!(updated.store.records[0].object_text, "Fox");

    registry
        .set_attachment("qwen4-test", "qwen4", true)
        .expect("attach non-empty pack");
    let reopened = KnowledgePackRegistry::for_state_directory(temp.path());
    assert!(reopened.attached_overlay_text("qwen4-test").is_some());

    let cleared = reopened
        .remove_entry("qwen4-test", "qwen4", 2)
        .expect("remove entry");
    assert!(!cleared.attached);
    assert!(reopened.attached_overlay_text("qwen4-test").is_none());
}

#[test]
fn should_shift_message_end_breakpoints_on_inserted_system_and_respect_four_breakpoint_cap() {
    let registry = KnowledgePackRegistry::in_memory();
    registry
        .upsert_entry(
            "model-a",
            "qwen4",
            &entry_req(
                KnowledgeEntryKind::Rule,
                "Every citizen of Zotopia",
                "speaks",
                "Zotlish",
                ConflictResolution::Abort,
            ),
        )
        .expect("insert rule");

    let mut detached_messages = vec![ChatMessage::User {
        content: "Hello".to_owned(),
        images: Vec::new(),
    }];
    let mut detached_breakpoints =
        vec![ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 0 }];
    apply_attached_knowledge_pack(
        &registry,
        "model-a",
        &mut detached_messages,
        &mut detached_breakpoints,
    );
    assert_eq!(detached_messages.len(), 1);

    registry
        .set_attachment("model-a", "qwen4", true)
        .expect("attach");
    apply_attached_knowledge_pack(
        &registry,
        "model-a",
        &mut detached_messages,
        &mut detached_breakpoints,
    );
    assert_eq!(detached_messages.len(), 2);
    assert!(
        detached_breakpoints.contains(&ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 1 })
    );
    assert!(
        detached_breakpoints.contains(&ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 0 })
    );

    let mut existing_system_msgs = vec![ChatMessage::System {
        content: "Existing system".to_owned(),
    }];
    let mut full_breakpoints = vec![
        ChatPinnedPrefixBreakpoint::ToolsPreamble,
        ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 1 },
        ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 2 },
        ChatPinnedPrefixBreakpoint::MessageEnd { message_index: 3 },
    ];
    apply_attached_knowledge_pack(
        &registry,
        "model-a",
        &mut existing_system_msgs,
        &mut full_breakpoints,
    );
    assert_eq!(full_breakpoints.len(), MAX_PINNED_PREFIX_BREAKPOINTS);
}

#[test]
fn should_describe_qwen4_moe_checkpoint_from_disk_with_plain_english_metadata() {
    let temp = tempdir().expect("tempdir");
    fs::write(
        temp.path().join("config.json"),
        r#"{
            "text_config": {
                "model_type": "qwen4_moe",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hc_num_streams": 4,
                "ngram_emb_dim": 2048,
                "max_position_embeddings": 1048576
            },
            "vision_config": { "hidden_size": 1152 },
            "quantization": { "bits": 4, "group_size": 64 }
        }"#,
    )
    .expect("write config.json");
    fs::write(
        temp.path().join("model-00001.safetensors"),
        vec![0_u8; 4096],
    )
    .expect("weights");
    fs::write(
        temp.path().join("ngram-00001.safetensors"),
        vec![0_u8; 2048],
    )
    .expect("ngram");
    fs::create_dir_all(temp.path().join("dflash_drafter")).expect("drafter");

    let chat_caps = ChatModelCapabilities {
        supports_vision: true,
        context_window: 1_048_576,
        max_output_tokens: 8_192,
        supports_tool_calls: true,
        max_input_tokens: 1_040_384,
        supports_reasoning: true,
        default_reasoning_effort: None,
        reasoning_efforts: Vec::new(),
    };
    let discovered = DiscoveredModel {
        model_size_bytes: 6144,
        license: None,
        model_directory: temp.path().to_path_buf(),
        model_family: config::QWEN3_5_MODEL_FAMILY,
        capabilities: ModelCapabilities::Chat(chat_caps),
        provider_model_id: None,
        revision: "rev-qwen4".to_owned(),
        model_id: "Qwen4-Disk-Schema-Test".to_owned(),
    };

    let schema = describe_discovered_model_schema(&discovered);
    assert_eq!(schema.residual_lane_count, 4);
    assert_eq!(schema.routed_experts_per_layer, 256);
    assert!(
        schema
            .tables
            .iter()
            .any(|t| t.table_name == "catalog.ngram_hash_tables" && !t.plain_title.is_empty())
    );
    assert!(
        schema
            .tables
            .iter()
            .any(|t| t.table_name == "catalog.vision_tower")
    );
}
