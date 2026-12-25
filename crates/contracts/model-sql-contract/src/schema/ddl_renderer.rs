//! Renders a [`DatabaseSchema`] as readable SQL DDL with binary-GB footprint
//! annotations or as machine-readable JSON.

use std::fmt::Write as _;

use crate::binary_units::{format_binary_gb, format_binary_size};

use super::catalog_schema::{DatabaseSchema, StorageTier, TableDescriptor};

const ALL_STORAGE_TIERS: [StorageTier; 4] = [
    StorageTier::FrozenCatalog,
    StorageTier::MutableSession,
    StorageTier::InFlightPipeline,
    StorageTier::SpeculativeSavepoint,
];

/// Formats `schema` as Postgres-inspired SQL DDL grouped by the four storage
/// tiers, followed by an exact binary-GB (`2^30`) memory footprint summary.
#[must_use]
pub fn render_schema_ddl(schema: &DatabaseSchema) -> String {
    let mut rendered_sql = String::new();
    append_schema_header(&mut rendered_sql, schema);
    for storage_tier in ALL_STORAGE_TIERS {
        let tier_tables: Vec<&TableDescriptor> = schema
            .tables
            .iter()
            .filter(|table| table.tier == storage_tier)
            .collect();
        if tier_tables.is_empty() {
            continue;
        }
        let _ = writeln!(
            rendered_sql,
            "-- ============================================================================"
        );
        let _ = writeln!(rendered_sql, "-- {}", storage_tier.banner_title());
        let _ = writeln!(
            rendered_sql,
            "-- ============================================================================\n"
        );
        for table in tier_tables {
            append_table_ddl(&mut rendered_sql, table);
        }
    }
    append_footprint_summary(&mut rendered_sql, schema);
    rendered_sql
}

/// Serializes `schema` as pretty-printed JSON for scripts and Observatory tools.
pub fn render_schema_json(schema: &DatabaseSchema) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(schema)
}

fn append_schema_header(output: &mut String, schema: &DatabaseSchema) {
    let _ = writeln!(output, "-- DESCRIBE SCHEMA: {}", schema.model_name);
    let _ = writeln!(output, "-- Architecture:    {}", schema.architecture_family);
    let _ = writeln!(
        output,
        "-- Geometry:        vocab={} | hidden={} | layers={} | lanes={} | experts=TOP {} of {} | max_context={}",
        schema.vocabulary_size,
        schema.hidden_size,
        schema.layer_count,
        schema.residual_lane_count,
        schema.active_experts_per_token,
        schema.routed_experts_per_layer,
        schema.maximum_context_tokens,
    );
    let _ = writeln!(
        output,
        "-- Units:           1 GB = 2^30 = 1,073,741,824 bytes\n"
    );
}

fn append_table_ddl(output: &mut String, table: &TableDescriptor) {
    if !table.plain_title.is_empty() {
        let _ = writeln!(output, "-- Plain Name:  {}", table.plain_title);
    }
    if !table.plain_summary.is_empty() {
        let _ = writeln!(output, "-- Plain Guide: {}", table.plain_summary);
    }
    let _ = writeln!(output, "-- Role:        {}", table.sql_role);
    let _ = writeln!(output, "-- Memory Area: {}", table.formal_memory_area);
    let _ = writeln!(
        output,
        "-- Rows/Shape:  {} | Storage: {}",
        table.row_count_description, table.quantization_summary
    );
    if let Some(storage_bytes) = table.storage_bytes {
        let _ = writeln!(
            output,
            "-- Footprint:   {}",
            format_binary_size(storage_bytes)
        );
    }
    if let Some(note) = &table.per_token_or_fixed_note {
        let _ = writeln!(output, "-- Sizing:      {note}");
    }
    let _ = writeln!(output, "CREATE TABLE {} (", table.table_name);
    for (column_index, column) in table.columns.iter().enumerate() {
        let trailing_comma = if column_index + 1 == table.columns.len() {
            ""
        } else {
            ","
        };
        let constraint_fragment = column
            .constraint
            .as_deref()
            .map_or_else(String::new, |constraint| format!(" {constraint}"));
        let _ = writeln!(
            output,
            "    {:<24} {}{}{} -- {}",
            column.column_name,
            column.sql_type,
            constraint_fragment,
            trailing_comma,
            column.comment
        );
    }
    match &table.partitioning_note {
        Some(partitioning) => {
            let _ = writeln!(output, ") {partitioning};\n");
        }
        None => {
            let _ = writeln!(output, ");\n");
        }
    }
}

fn append_footprint_summary(output: &mut String, schema: &DatabaseSchema) {
    let footprint = &schema.footprint;
    let _ = writeln!(
        output,
        "-- ============================================================================"
    );
    let _ = writeln!(output, "-- MEASURED FOOTPRINT SUMMARY (1 GB = 2^30 bytes)");
    let _ = writeln!(
        output,
        "-- ============================================================================"
    );
    let _ = writeln!(
        output,
        "-- Total checkpoint on disk:                 {}",
        format_binary_gb(footprint.total_checkpoint_bytes)
    );
    let _ = writeln!(
        output,
        "-- Resident text model (whole in memory):    {}",
        format_binary_gb(footprint.resident_text_bytes)
    );
    let _ = writeln!(
        output,
        "--   Always-resident core weights:           {}",
        format_binary_gb(footprint.always_resident_core_bytes)
    );
    let _ = writeln!(
        output,
        "--   astro_expert_cache (all routed shards): {}",
        format_binary_gb(footprint.astro_expert_cache_complete_bytes)
    );
    if footprint.ssd_ngram_table_bytes > 0 {
        let _ = writeln!(
            output,
            "-- SSD n-gram shards (streamed + NgramRowMemo): {}",
            format_binary_gb(footprint.ssd_ngram_table_bytes)
        );
    }
    if footprint.vision_tower_bytes > 0 {
        let _ = writeln!(
            output,
            "-- Vision tower (lazy on image requests):    {}",
            format_binary_gb(footprint.vision_tower_bytes)
        );
    }
    let _ = writeln!(
        output,
        "-- astro_decoder_state_cache fixed DeltaNet: {}",
        format_binary_size(footprint.fixed_recurrent_state_bytes)
    );
    let _ = writeln!(
        output,
        "-- astro_decoder_state_cache KV growth:      {}/token",
        format_binary_size(footprint.kv_state_bytes_per_token)
    );
}
