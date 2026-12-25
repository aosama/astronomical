//! Builds Tiers 2–4 runtime [`TableDescriptor`] definitions (mutable session
//! state, in-flight pipeline tuples, and speculative savepoints) for Qwen 4.

use std::path::Path;

use qwen35::qwen3_5_core::configuration::{Qwen3_5Config, Qwen4ExpArchitecture};

use crate::binary_units::format_binary_size;
use crate::schema::{MemoryFootprintSummary, StorageTier, TableDescriptor};

use super::schema_inspector_tables::column;

/// Constructs the Tiers 2–4 runtime tables for a Qwen 4 checkpoint.
pub(super) fn build_qwen4_runtime_tables(
    config: &Qwen3_5Config,
    model_directory: &Path,
    architecture: Qwen4ExpArchitecture,
    footprint: &MemoryFootprintSummary,
) -> Vec<TableDescriptor> {
    vec![
        build_deltanet_state_table(config, footprint),
        build_sparse_attention_kv_table(config, architecture, footprint),
        build_astro_ssd_prompt_cache_table(),
        build_residual_bus_table(config, architecture),
        build_speculative_savepoint_table(model_directory),
    ]
}

fn build_deltanet_state_table(
    config: &Qwen3_5Config,
    footprint: &MemoryFootprintSummary,
) -> TableDescriptor {
    let full_count = config.full_attention_decoder_layer_indexes().len() as u32;
    let linear_count = config.layer_count().saturating_sub(full_count);
    let per_layer_bytes = footprint.fixed_recurrent_state_bytes / u64::from(linear_count.max(1));
    TableDescriptor {
        tier: StorageTier::MutableSession,
        table_name: "session.deltanet_state".to_owned(),
        plain_title: "Rolling Conversation Summary".to_owned(),
        plain_summary:
            "Maintains a compact fixed-size running summary across 30 layers that never grows even in a 1M-token chat."
                .to_owned(),
        tour_topics: vec!["million_token_memory".to_owned()],
        sql_role: "ROLLING UPSERT — O(1) fixed-size associative session summary updated per token"
            .to_owned(),
        formal_memory_area: "astro_decoder_state_cache".to_owned(),
        row_count_description: format!(
            "{linear_count} linear-attention layers x {} value heads",
            config.linear_value_head_count()
        ),
        quantization_summary: "FP32 recurrent state + BF16 short-conv window".to_owned(),
        storage_bytes: Some(footprint.fixed_recurrent_state_bytes),
        per_token_or_fixed_note: Some(format!(
            "Fixed {}/layer regardless of context length",
            format_binary_size(per_layer_bytes)
        )),
        columns: vec![
            column(
                "layer_id",
                "UINT8",
                Some("PRIMARY KEY"),
                "Linear-attention layer index (L % 4 != 3)",
            ),
            column(
                "recurrent_matrix",
                format!(
                    "TENSOR({}, {}, {})",
                    config.linear_value_head_count(),
                    config.linear_key_head_dimension(),
                    config.linear_value_head_dimension()
                ),
                None,
                "Decayed by exp(g) and overwritten by delta * beta",
            ),
            column(
                "conv_window",
                format!(
                    "MATRIX({}, {})",
                    config
                        .linear_convolution_kernel_dimension()
                        .saturating_sub(1),
                    config.linear_convolution_dimension()
                ),
                None,
                "Rolling local token window",
            ),
        ],
        partitioning_note: Some("PARTITION BY LIST (layer_id)".to_owned()),
    }
}

fn build_sparse_attention_kv_table(
    config: &Qwen3_5Config,
    architecture: Qwen4ExpArchitecture,
    footprint: &MemoryFootprintSummary,
) -> TableDescriptor {
    let full_layers = config.full_attention_decoder_layer_indexes();
    let kept_blocks = architecture.indexer_selected_block_count();
    TableDescriptor {
        tier: StorageTier::MutableSession,
        table_name: "session.sparse_attention_kv".to_owned(),
        plain_title: "Indexed Verbatim History".to_owned(),
        plain_summary:
            "Stores exact word-for-word history in 10 layers with a 4-token block index for multi-hop rules and Knowledge Packs."
                .to_owned(),
        tour_topics: vec![
            "million_token_memory".to_owned(),
            "knowledge_packs".to_owned(),
        ],
        sql_role: format!(
            "BRIN-INDEXED HISTORY JOIN — exact KV log pruned to top {} blocks ({} tokens) past budget",
            kept_blocks, architecture.indexer_token_budget
        ),
        formal_memory_area: "astro_decoder_state_cache".to_owned(),
        row_count_description: format!(
            "{} full-attention layers (append-only up to {} tokens)",
            full_layers.len(),
            config.maximum_position_count()
        ),
        quantization_summary: "BF16 KV (or quantized KV when configured) + BRIN block-key index"
            .to_owned(),
        storage_bytes: None,
        per_token_or_fixed_note: Some(format!(
            "Grows {}/token across {} layers | BRIN block_size={} tokens | budget={} tokens ({kept_blocks} blocks)",
            format_binary_size(footprint.kv_state_bytes_per_token),
            full_layers.len(),
            architecture.indexer_compress_ratio,
            architecture.indexer_token_budget
        )),
        columns: vec![
            column(
                "layer_id",
                "UINT8",
                Some("PRIMARY KEY"),
                format!("Full-attention layers {:?}", full_layers),
            ),
            column(
                "token_pos",
                "UINT32",
                Some("PRIMARY KEY"),
                "Append-only sequence position",
            ),
            column(
                "key_value_heads",
                format!(
                    "KV({} heads x {})",
                    config.key_value_head_count(),
                    config.head_dimension()
                ),
                None,
                "Verbatim token history read by Copy/Induction heads",
            ),
            column(
                "brin_block_key",
                format!("VECTOR({})", architecture.indexer_head_dimension),
                None,
                format!(
                    "Mean key every {} tokens for fast top-{kept_blocks} block pruning",
                    architecture.indexer_compress_ratio
                ),
            ),
        ],
        partitioning_note: Some("INDEX USING BRIN (brin_block_key)".to_owned()),
    }
}

fn build_astro_ssd_prompt_cache_table() -> TableDescriptor {
    TableDescriptor {
        tier: StorageTier::MutableSession,
        table_name: "session.astro_ssd_prompt_cache".to_owned(),
        plain_title: "Saved Prefix Snapshots".to_owned(),
        plain_summary:
            "Saves processed prompt and Knowledge Pack states on SSD so repeat conversations start in milliseconds."
                .to_owned(),
        tour_topics: vec![
            "million_token_memory".to_owned(),
            "knowledge_packs".to_owned(),
        ],
        sql_role: "MATERIALIZED VIEW SNAPSHOT — reusable prefix state blocks persisted on SSD"
            .to_owned(),
        formal_memory_area: "astro_ssd_prompt_cache".to_owned(),
        row_count_description: "Prefix-hashed block snapshots on storage".to_owned(),
        quantization_summary: "Serialized DeltaNet + Sparse KV + N-gram boundary states".to_owned(),
        storage_bytes: None,
        per_token_or_fixed_note: Some(
            "Skipped on cold prefill; restores prefix state in milliseconds on repeat queries"
                .to_owned(),
        ),
        columns: vec![
            column(
                "prefix_hash",
                "BYTES(32)",
                Some("PRIMARY KEY"),
                "Deterministic prompt prefix identity",
            ),
            column(
                "boundary_state",
                "BLOB",
                None,
                "Restorable snapshot of astro_decoder_state_cache",
            ),
        ],
        partitioning_note: None,
    }
}

fn build_residual_bus_table(
    config: &Qwen3_5Config,
    architecture: Qwen4ExpArchitecture,
) -> TableDescriptor {
    TableDescriptor {
        tier: StorageTier::InFlightPipeline,
        table_name: "pipeline.residual_bus".to_owned(),
        plain_title: "4-Lane Working Highway".to_owned(),
        plain_summary:
            "Carries 4 parallel streams of working features for the active step through all 40 layers."
                .to_owned(),
        tour_topics: vec!["facts_vs_reasoning".to_owned()],
        sql_role: "IN-FLIGHT TUPLE BUS — carries 4 parallel feature lanes through all 40 layers"
            .to_owned(),
        formal_memory_area: "mlx_working_buffers (reclaimed via mlx_buffer_cache)".to_owned(),
        row_count_description: "1 row per in-flight token in the active step".to_owned(),
        quantization_summary: format!("{} activations", config.activation_dtype()),
        storage_bytes: None,
        per_token_or_fixed_note: Some(format!(
            "{} lanes x {} dims = {} elements/token",
            architecture.residual_lane_count,
            config.hidden_size(),
            architecture.residual_lane_count * config.hidden_size()
        )),
        columns: vec![
            column(
                "token_offset",
                "UINT32",
                Some("PRIMARY KEY"),
                "Position inside the current prefill or decode batch",
            ),
            column(
                "lane_0_to_3",
                format!(
                    "MATRIX({}, {})",
                    architecture.residual_lane_count,
                    config.hidden_size()
                ),
                None,
                "Read and written by HyperConnection controllers",
            ),
        ],
        partitioning_note: None,
    }
}

fn build_speculative_savepoint_table(model_directory: &Path) -> TableDescriptor {
    let has_bundled_drafter = model_directory.join("dflash_drafter").is_dir()
        || model_directory.join("drafter").is_dir()
        || model_directory.join("speculator").is_dir();
    let drafter_note = if has_bundled_drafter {
        "Bundled DFlash2 drafter folder detected beside checkpoint"
    } else {
        "Optional external DFlash2 or MTP drafter; single-token commit when absent"
    };
    TableDescriptor {
        tier: StorageTier::SpeculativeSavepoint,
        table_name: "speculative.draft_tree_savepoint".to_owned(),
        plain_title: "Draft-and-Verify Accelerator".to_owned(),
        plain_summary:
            "Guesses up to 15 upcoming words with a tiny drafter and commits exact matches in a single pass."
                .to_owned(),
        tour_topics: vec!["million_token_memory".to_owned()],
        sql_role:
            "OPTIMISTIC BATCH COMMIT / ROLLBACK — proposes draft tokens and verifies in one pass"
                .to_owned(),
        formal_memory_area: "mlx_working_buffers + astro_decoder_state_cache rollback tail"
            .to_owned(),
        row_count_description: "Up to 15-node draft tree per verification round".to_owned(),
        quantization_summary: "4-bit DFlash2 drafter (or MTP head) + exact target verification"
            .to_owned(),
        storage_bytes: None,
        per_token_or_fixed_note: Some(drafter_note.to_owned()),
        columns: vec![
            column(
                "tree_node_id",
                "UINT8",
                Some("PRIMARY KEY"),
                "Candidate token node in the optimistic batch",
            ),
            column(
                "parent_node_id",
                "UINT8",
                None,
                "Parent link defining the draft tree ancestry",
            ),
            column(
                "accepted",
                "BOOLEAN",
                None,
                "Committed on lossless match; rejected suffix rolls back state",
            ),
        ],
        partitioning_note: None,
    }
}
