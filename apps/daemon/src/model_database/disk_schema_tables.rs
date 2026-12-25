//! Data-driven 4-tier [`TableDescriptor`] catalog builder for discovered models
//! (`#3519` / `#3520`).

use model_sql_contract::binary_units::format_binary_size;
use model_sql_contract::schema::{
    ColumnDescriptor, MemoryFootprintSummary, StorageTier, TableDescriptor,
};

use super::disk_schema::ParsedCheckpointConfig;

struct DiskTableSpec<'a> {
    tier: StorageTier,
    name: &'a str,
    title: String,
    summary: String,
    tours: &'a [&'a str],
    sql_role: String,
    memory_area: &'a str,
    rows: String,
    quant: String,
    bytes: Option<u64>,
    note: Option<String>,
    partition: Option<&'a str>,
    columns: Vec<ColumnDescriptor>,
}

fn make_table(spec: DiskTableSpec<'_>) -> TableDescriptor {
    TableDescriptor {
        tier: spec.tier,
        table_name: spec.name.to_owned(),
        plain_title: spec.title,
        plain_summary: spec.summary,
        tour_topics: spec.tours.iter().map(|t| (*t).to_owned()).collect(),
        sql_role: spec.sql_role,
        formal_memory_area: spec.memory_area.to_owned(),
        row_count_description: spec.rows,
        quantization_summary: spec.quant,
        storage_bytes: spec.bytes,
        per_token_or_fixed_note: spec.note,
        columns: spec.columns,
        partitioning_note: spec.partition.map(str::to_owned),
    }
}

fn col(name: &str, sql_type: impl Into<String>, pk: bool, comment: &str) -> ColumnDescriptor {
    ColumnDescriptor {
        column_name: name.to_owned(),
        sql_type: sql_type.into(),
        constraint: pk.then(|| "PRIMARY KEY".to_owned()),
        comment: comment.to_owned(),
    }
}

pub(super) fn build_tables_for_parsed_checkpoint(
    parsed: &ParsedCheckpointConfig,
    footprint: &MemoryFootprintSummary,
) -> Vec<TableDescriptor> {
    let mut tables = build_catalog_tier_tables(parsed, footprint);
    tables.extend(build_runtime_tier_tables(parsed, footprint));
    tables
}

fn build_catalog_tier_tables(
    parsed: &ParsedCheckpointConfig,
    footprint: &MemoryFootprintSummary,
) -> Vec<TableDescriptor> {
    let q = &parsed.quantization_summary;
    let mut out = vec![make_table(DiskTableSpec {
        tier: StorageTier::FrozenCatalog,
        name: "catalog.embed_tokens",
        title: "Word Dictionary".to_owned(),
        summary: "Maps each incoming token ID to an initial semantic vector.".to_owned(),
        tours: &["facts_vs_reasoning"],
        sql_role: "PK LOOKUP — integer token ID to initial embedding vector".to_owned(),
        memory_area: "always-resident core weights",
        rows: format!("{} vocabulary rows", parsed.vocabulary_size),
        quant: q.clone(),
        bytes: None,
        note: None,
        partition: None,
        columns: vec![
            col("token_id", "UINT32", true, "Vocabulary ID"),
            col(
                "embedding_vector",
                format!("VECTOR({})", parsed.hidden_size),
                false,
                "Initial token vector",
            ),
        ],
    })];
    if parsed.has_ngram_table {
        out.push(make_table(DiskTableSpec {
            tier: StorageTier::FrozenCatalog,
            name: "catalog.ngram_hash_tables",
            title: "Phrase Lookup Table on Storage".to_owned(),
            summary: "Streams 2- and 3-word phrase features from SSD shards without taking active memory room.".to_owned(),
            tours: &["facts_vs_reasoning", "million_token_memory"],
            sql_role: "NGRAM HASH LOOKUP — multi-head prime-hashed phrase table".to_owned(),
            memory_area: "SSD n-gram shards + NgramRowMemo (262,144-slot 8-way LRU)",
            rows: "Prime-hashed phrase buckets on SSD".to_owned(),
            quant: "4-bit packed SSD shards".to_owned(),
            bytes: Some(footprint.ssd_ngram_table_bytes),
            note: Some("Zero bytes charged against active memory ceiling".to_owned()),
            partition: Some("PARTITION BY RANGE (shard_id)"),
            columns: vec![
                col("head_id", "UINT8", true, "Bigram/trigram hash head"),
                col("hash_bucket", "UINT64", true, "Prime-modulo bucket"),
                col("ngram_fragment", "VECTOR(per_head_width)", false, "Phrase feature vector"),
            ],
        }));
    }
    append_feed_forward_tables(&mut out, parsed, footprint);
    append_projection_and_vision_tables(&mut out, parsed, footprint);
    out
}

fn append_feed_forward_tables(
    out: &mut Vec<TableDescriptor>,
    parsed: &ParsedCheckpointConfig,
    footprint: &MemoryFootprintSummary,
) {
    if parsed.routed_experts_per_layer > 0 {
        append_sparse_moe_tables(out, parsed, footprint);
    } else {
        out.push(make_table(DiskTableSpec {
            tier: StorageTier::FrozenCatalog,
            name: "catalog.feed_forward_layers",
            title: "Knowledge & Reasoning Layers".to_owned(),
            summary:
                "Dense feed-forward tables storing factual associations and reasoning transforms."
                    .to_owned(),
            tours: &["facts_vs_reasoning", "knowledge_packs"],
            sql_role: "DENSE FFN SCAN — associative feed-forward transform".to_owned(),
            memory_area: "always-resident core weights",
            rows: format!("{} dense layers", parsed.layer_count),
            quant: parsed.quantization_summary.clone(),
            bytes: Some(footprint.always_resident_core_bytes),
            note: None,
            partition: None,
            columns: vec![
                col("layer_id", "UINT8", true, "Layer index"),
                col(
                    "swiglu_weights",
                    "FFN_WEIGHTS",
                    false,
                    "Dense associative weights",
                ),
            ],
        }));
    }
}

fn append_sparse_moe_tables(
    out: &mut Vec<TableDescriptor>,
    parsed: &ParsedCheckpointConfig,
    footprint: &MemoryFootprintSummary,
) {
    let q = &parsed.quantization_summary;
    out.push(make_table(DiskTableSpec {
        tier: StorageTier::FrozenCatalog,
        name: "catalog.routed_experts",
        title: "Specialist Knowledge Shards".to_owned(),
        summary: format!(
            "{} specialist shards per layer; top {} activate per word for domain recall.",
            parsed.routed_experts_per_layer, parsed.active_experts_per_token
        ),
        tours: &["facts_vs_reasoning", "knowledge_packs"],
        sql_role: format!(
            "SHARD ROUTER LIMIT {} — sparse WHERE_KEY -> SET_VALUE shards",
            parsed.active_experts_per_token
        ),
        memory_area: "astro_expert_cache",
        rows: format!(
            "{} layers x {} experts",
            parsed.layer_count, parsed.routed_experts_per_layer
        ),
        quant: q.clone(),
        bytes: Some(footprint.astro_expert_cache_complete_bytes),
        note: None,
        partition: Some("PARTITION BY LIST (layer_id, expert_id)"),
        columns: vec![
            col("layer_id", "UINT8", true, "Layer index"),
            col("expert_id", "UINT16", true, "Expert shard ID"),
            col(
                "where_gate_key",
                "MATRIX(intermediate, hidden)",
                false,
                "Predicate match",
            ),
            col(
                "set_value_payload",
                "MATRIX(hidden, intermediate)",
                false,
                "Recalled payload",
            ),
        ],
    }));
    out.push(make_table(DiskTableSpec {
        tier: StorageTier::FrozenCatalog,
        name: "catalog.shared_experts",
        title: "Always-On Reasoning & Grammar Core".to_owned(),
        summary: "Runs on every word alongside routed specialists to handle logic and syntax."
            .to_owned(),
        tours: &["facts_vs_reasoning"],
        sql_role: "SHARED EXPERT ADD — always-active reasoning & grammar FFN".to_owned(),
        memory_area: "always-resident core weights",
        rows: format!("{} layers x 1 shared expert", parsed.layer_count),
        quant: q.clone(),
        bytes: None,
        note: None,
        partition: None,
        columns: vec![
            col("layer_id", "UINT8", true, "Layer index"),
            col(
                "shared_swiglu",
                "FFN_WEIGHTS",
                false,
                "Shared reasoning transform",
            ),
        ],
    }));
}

fn append_projection_and_vision_tables(
    out: &mut Vec<TableDescriptor>,
    parsed: &ParsedCheckpointConfig,
    footprint: &MemoryFootprintSummary,
) {
    let q = &parsed.quantization_summary;
    if parsed.residual_lane_count > 1 {
        out.push(make_table(DiskTableSpec {
            tier: StorageTier::FrozenCatalog,
            name: "catalog.hyper_connections",
            title: format!("{}-Lane Highway Switches", parsed.residual_lane_count),
            summary: format!(
                "Routes each layer's reads and writes across {} parallel lanes.",
                parsed.residual_lane_count
            ),
            tours: &["facts_vs_reasoning"],
            sql_role: "BUS READ / WRITE-BACK — multi-lane routing controllers".to_owned(),
            memory_area: "always-resident core weights",
            rows: format!("{} controllers", parsed.layer_count * 2 + 1),
            quant: q.clone(),
            bytes: None,
            note: None,
            partition: None,
            columns: vec![
                col("controller_id", "TEXT", true, "Switch controller ID"),
                col(
                    "lane_mix_weights",
                    "LOWRANK_MATRIX",
                    false,
                    "Lane read/write weights",
                ),
            ],
        }));
    }
    out.push(make_table(DiskTableSpec {
        tier: StorageTier::FrozenCatalog,
        name: "catalog.lm_head",
        title: "Next-Word Scoreboard".to_owned(),
        summary: "Ranks every vocabulary word against the final state to choose the next word."
            .to_owned(),
        tours: &["facts_vs_reasoning", "knowledge_packs"],
        sql_role: "FULL-CATALOG RANK — vocabulary output projection".to_owned(),
        memory_area: "always-resident core weights",
        rows: format!("{} output rows", parsed.vocabulary_size),
        quant: q.clone(),
        bytes: None,
        note: None,
        partition: None,
        columns: vec![
            col("token_id", "UINT32", true, "Output token ID"),
            col(
                "logit_weight_row",
                format!("VECTOR({})", parsed.hidden_size),
                false,
                "Vocabulary scoring row",
            ),
        ],
    }));
    if parsed.supports_vision {
        out.push(make_table(DiskTableSpec {
            tier: StorageTier::FrozenCatalog,
            name: "catalog.vision_tower",
            title: "On-Demand Image Reader".to_owned(),
            summary: "Encodes attached images on demand and stays unloaded for text-only chats."
                .to_owned(),
            tours: &["million_token_memory"],
            sql_role: "IMAGE PATCH ENCODER — visual patch projector".to_owned(),
            memory_area: "lazy vision weights",
            rows: "Vision Transformer + spatial merger".to_owned(),
            quant: "BF16 vision encoder".to_owned(),
            bytes: Some(footprint.vision_tower_bytes),
            note: None,
            partition: None,
            columns: vec![
                col("patch_id", "UINT32", true, "Merged patch index"),
                col(
                    "visual_embedding",
                    "VECTOR(hidden_size)",
                    false,
                    "Projected image vector",
                ),
            ],
        }));
    }
}

fn build_runtime_tier_tables(
    parsed: &ParsedCheckpointConfig,
    footprint: &MemoryFootprintSummary,
) -> Vec<TableDescriptor> {
    let mut out = Vec::new();
    if parsed.linear_attention_layers > 0 {
        out.push(make_table(DiskTableSpec {
            tier: StorageTier::MutableSession,
            name: "session.deltanet_state",
            title: "Rolling Conversation Summary".to_owned(),
            summary: format!(
                "Fixed-size running summary across {} layers that never grows with prompt length.",
                parsed.linear_attention_layers
            ),
            tours: &["million_token_memory"],
            sql_role: "ROLLING UPSERT — O(1) recurrent session state".to_owned(),
            memory_area: "astro_decoder_state_cache",
            rows: format!("{} linear-attention layers", parsed.linear_attention_layers),
            quant: "FP32 state + BF16 conv window".to_owned(),
            bytes: Some(footprint.fixed_recurrent_state_bytes),
            note: Some("Constant memory footprint even at 1M tokens".to_owned()),
            partition: Some("PARTITION BY LIST (layer_id)"),
            columns: vec![
                col("layer_id", "UINT8", true, "Linear layer index"),
                col(
                    "recurrent_matrix",
                    "TENSOR(heads, k_dim, v_dim)",
                    false,
                    "Rolling summary matrix",
                ),
            ],
        }));
    }
    out.push(make_table(DiskTableSpec {
        tier: StorageTier::MutableSession,
        name: "session.sparse_attention_kv",
        title: "Indexed Verbatim History".to_owned(),
        summary: format!(
            "Exact word-for-word history across {} attention layers powering rules and Knowledge Packs.",
            parsed.full_attention_layers
        ),
        tours: &["million_token_memory", "knowledge_packs"],
        sql_role: "INDEXED HISTORY JOIN — exact KV log read by Copy Heads".to_owned(),
        memory_area: "astro_decoder_state_cache",
        rows: format!("{} attention layers (up to {} tokens)", parsed.full_attention_layers, parsed.maximum_context_tokens),
        quant: "BF16 / quantized KV + block index".to_owned(),
        bytes: None,
        note: Some(format!("~{}/token across {} layers", format_binary_size(footprint.kv_state_bytes_per_token), parsed.full_attention_layers)),
        partition: Some("INDEX USING BRIN (block_key)"),
        columns: vec![
            col("layer_id", "UINT8", true, "Attention layer index"),
            col("token_pos", "UINT32", true, "Token position"),
            col("key_value_heads", "KV_TENSOR", false, "Verbatim history"),
        ],
    }));
    append_ssd_prompt_cache_table(&mut out);
    append_pipeline_and_speculative_tables(&mut out, parsed);
    out
}

fn append_ssd_prompt_cache_table(out: &mut Vec<TableDescriptor>) {
    out.push(make_table(DiskTableSpec {
        tier: StorageTier::MutableSession,
        name: "session.astro_ssd_prompt_cache",
        title: "Saved Prefix Snapshots".to_owned(),
        summary:
            "Persists processed prompt and Knowledge Pack states on SSD for millisecond reuse."
                .to_owned(),
        tours: &["million_token_memory", "knowledge_packs"],
        sql_role: "MATERIALIZED VIEW SNAPSHOT — SSD prefix boundary cache".to_owned(),
        memory_area: "astro_ssd_prompt_cache",
        rows: "Prefix-hashed snapshots on storage".to_owned(),
        quant: "Serialized session boundary states".to_owned(),
        bytes: None,
        note: Some("Restores attached Knowledge Pack prefixes in milliseconds".to_owned()),
        partition: None,
        columns: vec![
            col(
                "prefix_hash",
                "BYTES(32)",
                true,
                "Prefix + Knowledge Pack hash",
            ),
            col(
                "boundary_state",
                "BLOB",
                false,
                "Saved astro_decoder_state_cache",
            ),
        ],
    }));
}

fn append_pipeline_and_speculative_tables(
    out: &mut Vec<TableDescriptor>,
    parsed: &ParsedCheckpointConfig,
) {
    out.push(make_table(DiskTableSpec {
        tier: StorageTier::InFlightPipeline,
        name: "pipeline.residual_bus",
        title: format!("{}-Lane Working Highway", parsed.residual_lane_count),
        summary: "Carries the active step's working vectors through all layers and recycles buffers immediately.".to_owned(),
        tours: &["facts_vs_reasoning"],
        sql_role: "IN-FLIGHT TUPLE BUS — active working activations".to_owned(),
        memory_area: "mlx_working_buffers (reclaimed via mlx_buffer_cache)",
        rows: "1 row per active token in flight".to_owned(),
        quant: "BF16 working activations".to_owned(),
        bytes: None,
        note: None,
        partition: None,
        columns: vec![
            col("token_offset", "UINT32", true, "Batch token offset"),
            col("working_lanes", format!("MATRIX({}, {})", parsed.residual_lane_count, parsed.hidden_size), false, "Working lanes"),
        ],
    }));
    out.push(make_table(DiskTableSpec {
        tier: StorageTier::SpeculativeSavepoint,
        name: "speculative.draft_tree_savepoint",
        title: "Draft-and-Verify Accelerator".to_owned(),
        summary: "Proposes upcoming words with a fast drafter and commits exact target matches in one pass.".to_owned(),
        tours: &["million_token_memory"],
        sql_role: "OPTIMISTIC BATCH COMMIT / ROLLBACK — lossless draft verification".to_owned(),
        memory_area: "mlx_working_buffers + astro_decoder_state_cache rollback tail",
        rows: "Up to 15-node draft tree per round".to_owned(),
        quant: "4-bit speculative drafter + exact target check".to_owned(),
        bytes: None,
        note: Some(if parsed.has_bundled_drafter {
            "Bundled DFlash2 drafter detected".to_owned()
        } else {
            "Lossless single-pass target verification".to_owned()
        }),
        partition: None,
        columns: vec![
            col("tree_node_id", "UINT8", true, "Draft tree node"),
            col("accepted", "BOOLEAN", false, "Committed on exact target match"),
        ],
    }));
}
