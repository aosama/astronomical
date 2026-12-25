use crate::binary_units::BYTES_PER_BINARY_GB;

use super::{
    ColumnDescriptor, DatabaseSchema, MemoryFootprintSummary, StorageTier, TableDescriptor,
    render_schema_ddl, render_schema_json,
};

fn sample_schema() -> DatabaseSchema {
    DatabaseSchema {
        model_name: "Qwen4-35B-A3B-Test".to_owned(),
        architecture_family: "Qwen4MoE (qwen4_moe)".to_owned(),
        model_directory: "/models/qwen4-test".to_owned(),
        vocabulary_size: 248_320,
        hidden_size: 2_048,
        layer_count: 40,
        maximum_context_tokens: 1_048_576,
        active_experts_per_token: 8,
        routed_experts_per_layer: 256,
        residual_lane_count: 4,
        footprint: MemoryFootprintSummary {
            total_checkpoint_bytes: 33 * BYTES_PER_BINARY_GB,
            resident_text_bytes: 21 * BYTES_PER_BINARY_GB,
            always_resident_core_bytes: 5 * BYTES_PER_BINARY_GB,
            astro_expert_cache_complete_bytes: 16 * BYTES_PER_BINARY_GB,
            ssd_ngram_table_bytes: 12 * BYTES_PER_BINARY_GB,
            vision_tower_bytes: 0,
            fixed_recurrent_state_bytes: 60 * 1_048_576,
            kv_state_bytes_per_token: 20_480,
        },
        tables: vec![
            TableDescriptor {
                tier: StorageTier::FrozenCatalog,
                table_name: "catalog.embed_tokens".to_owned(),
                plain_title: "Word Dictionary".to_owned(),
                plain_summary: "Turns input token IDs into initial meaning vectors.".to_owned(),
                tour_topics: vec!["facts_vs_reasoning".to_owned()],
                sql_role: "PK LOOKUP".to_owned(),
                formal_memory_area: "always-resident core weights".to_owned(),
                row_count_description: "248,320 rows".to_owned(),
                quantization_summary: "4-bit affine (group=64)".to_owned(),
                storage_bytes: Some(256 * 1_048_576),
                per_token_or_fixed_note: None,
                columns: vec![
                    ColumnDescriptor {
                        column_name: "token_id".to_owned(),
                        sql_type: "UINT32".to_owned(),
                        constraint: Some("PRIMARY KEY".to_owned()),
                        comment: "Tokenizer vocabulary ID".to_owned(),
                    },
                    ColumnDescriptor {
                        column_name: "embedding_vector".to_owned(),
                        sql_type: "VECTOR(2048)".to_owned(),
                        constraint: None,
                        comment: "Initial token meaning".to_owned(),
                    },
                ],
                partitioning_note: None,
            },
            TableDescriptor {
                tier: StorageTier::MutableSession,
                table_name: "session.deltanet_state".to_owned(),
                plain_title: "Rolling Conversation Summary".to_owned(),
                plain_summary:
                    "Keeps a fixed-size running summary that never grows with chat length."
                        .to_owned(),
                tour_topics: vec!["million_token_memory".to_owned()],
                sql_role: "ROLLING UPSERT".to_owned(),
                formal_memory_area: "astro_decoder_state_cache".to_owned(),
                row_count_description: "30 layers x 32 heads".to_owned(),
                quantization_summary: "FP32 recurrent state".to_owned(),
                storage_bytes: Some(60 * 1_048_576),
                per_token_or_fixed_note: Some(
                    "Fixed 2.00 MiB/layer regardless of prompt length".to_owned(),
                ),
                columns: vec![ColumnDescriptor {
                    column_name: "state_matrix".to_owned(),
                    sql_type: "MATRIX(128, 128)".to_owned(),
                    constraint: None,
                    comment: "Fixed-size rolling associative summary".to_owned(),
                }],
                partitioning_note: Some("PARTITION BY LIST (layer_id)".to_owned()),
            },
        ],
    }
}

#[test]
fn should_render_sql_ddl_with_formal_memory_areas_and_binary_gb() {
    let schema = sample_schema();
    let ddl = render_schema_ddl(&schema);

    assert!(ddl.contains("-- DESCRIBE SCHEMA: Qwen4-35B-A3B-Test"));
    assert!(ddl.contains("-- Plain Name:  Word Dictionary"));
    assert!(ddl.contains("CREATE TABLE catalog.embed_tokens ("));
    assert!(ddl.contains("PRIMARY KEY"));
    assert!(ddl.contains("CREATE TABLE session.deltanet_state ("));
    assert!(ddl.contains("PARTITION BY LIST (layer_id);"));
    assert!(ddl.contains("astro_expert_cache (all routed shards): 16.00 GB"));
    assert!(ddl.contains("SSD n-gram shards (streamed + NgramRowMemo): 12.00 GB"));
    assert!(ddl.contains("astro_decoder_state_cache fixed DeltaNet: 60.00 MiB"));
}

#[test]
fn should_omit_empty_tiers_and_zero_optional_footprints() {
    let schema = sample_schema();
    let ddl = render_schema_ddl(&schema);

    assert!(!ddl.contains("TIER 3: IN-FLIGHT PIPELINE TUPLES"));
    assert!(!ddl.contains("Vision tower (lazy on image requests)"));
}

#[test]
fn should_round_trip_schema_through_json_rendering() {
    let schema = sample_schema();
    let json_text = render_schema_json(&schema).expect("schema should serialize cleanly");
    let decoded: DatabaseSchema =
        serde_json::from_str(&json_text).expect("serialized schema should deserialize cleanly");
    assert_eq!(decoded, schema);
}
