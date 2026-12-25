//! Builds the four-tier [`TableDescriptor`] catalog for a validated Qwen 4 MoE
//! checkpoint, keeping table construction separate from artifact validation.

use std::path::Path;

use qwen35::ValidatedQwen3_5Artifact;
use qwen35::qwen3_5_core::configuration::{Qwen3_5Config, Qwen4ExpArchitecture};
use qwen35::qwen4_exp::ngram_table_geometry::NgramTableGeometry;

use crate::schema::{ColumnDescriptor, MemoryFootprintSummary, StorageTier, TableDescriptor};

use super::schema_inspector::format_quantization_profile;
use super::schema_runtime_tables::build_qwen4_runtime_tables;

/// Constructs every logical database table exposed by a Qwen 4 checkpoint.
pub(super) fn build_qwen4_tables(
    validated_artifact: &ValidatedQwen3_5Artifact,
    model_directory: &Path,
    architecture: Qwen4ExpArchitecture,
    footprint: &MemoryFootprintSummary,
) -> Vec<TableDescriptor> {
    let config = validated_artifact.config();
    let mut tables = vec![
        build_embed_tokens_table(config),
        build_ngram_hash_table(architecture, footprint),
        build_routed_experts_table(config, footprint),
        build_shared_experts_table(config),
        build_hyper_connections_table(config, architecture),
        build_lm_head_table(config),
    ];
    if validated_artifact.supports_image_input() {
        tables.push(build_vision_tower_table(footprint));
    }
    tables.extend(build_qwen4_runtime_tables(
        config,
        model_directory,
        architecture,
        footprint,
    ));
    tables
}

fn routed_expert_projection_profile(
    config: &Qwen3_5Config,
    projection_suffix: &str,
) -> qwen35::qwen3_5_core::quantizations::mlx_quantization::ModuleQuantizationProfile {
    // Checkpoints use either `switch_mlp` (MLX/Unsloth) or `experts` naming
    // in `quantized_module_profiles`; inspect explicit overrides before falling
    // back to the model-wide default quantization profile.
    let candidates = [
        format!("language_model.model.layers.0.mlp.switch_mlp.{projection_suffix}"),
        format!("language_model.model.layers.0.mlp.experts.{projection_suffix}"),
    ];
    for candidate_module in &candidates {
        if let Some(profile) = config.quantized_module_profiles().get(candidate_module) {
            return *profile;
        }
    }
    config.quantization_profile_for_module(&candidates[0])
}

pub(super) fn column(
    column_name: &str,
    sql_type: impl Into<String>,
    constraint: Option<&str>,
    comment: impl Into<String>,
) -> ColumnDescriptor {
    ColumnDescriptor {
        column_name: column_name.to_owned(),
        sql_type: sql_type.into(),
        constraint: constraint.map(str::to_owned),
        comment: comment.into(),
    }
}

fn build_embed_tokens_table(config: &Qwen3_5Config) -> TableDescriptor {
    let quant = format_quantization_profile(
        config.quantization_profile_for_module("language_model.model.embed_tokens"),
    );
    TableDescriptor {
        tier: StorageTier::FrozenCatalog,
        table_name: "catalog.embed_tokens".to_owned(),
        plain_title: "Word Dictionary".to_owned(),
        plain_summary: "Looks up each input word ID and turns it into an initial meaning vector."
            .to_owned(),
        tour_topics: vec!["facts_vs_reasoning".to_owned()],
        sql_role: "PK LOOKUP — maps integer token IDs to initial semantic vectors".to_owned(),
        formal_memory_area: "always-resident core weights".to_owned(),
        row_count_description: format!("{} vocabulary rows", config.vocabulary_size()),
        quantization_summary: quant,
        storage_bytes: None,
        per_token_or_fixed_note: None,
        columns: vec![
            column(
                "token_id",
                "UINT32",
                Some("PRIMARY KEY"),
                "Tokenizer vocabulary ID",
            ),
            column(
                "embedding_vector",
                format!("VECTOR({})", config.hidden_size()),
                None,
                "Context-free token vector replicated into residual lanes",
            ),
        ],
        partitioning_note: None,
    }
}

fn build_ngram_hash_table(
    architecture: Qwen4ExpArchitecture,
    footprint: &MemoryFootprintSummary,
) -> TableDescriptor {
    let geometry = NgramTableGeometry::for_architecture(&architecture);
    let head_count = architecture.ngram_head_count();
    let per_head_width = architecture.ngram_embedding_width / head_count.max(1);
    TableDescriptor {
        tier: StorageTier::FrozenCatalog,
        table_name: "catalog.ngram_hash_tables".to_owned(),
        plain_title: "Phrase Lookup Table on Storage".to_owned(),
        plain_summary:
            "Recognizes common 2- and 3-word phrases directly from storage shards without keeping 10+ GB in memory."
                .to_owned(),
        tour_topics: vec![
            "facts_vs_reasoning".to_owned(),
            "million_token_memory".to_owned(),
        ],
        sql_role: format!(
            "NGRAM HASH LOOKUP (Layer {}) — {}-head prime-hashed bigram/trigram fact memory",
            architecture.ngram_layer_index, head_count
        ),
        formal_memory_area: "SSD n-gram shards + in-process NgramRowMemo (262,144-slot 8-way LRU)"
            .to_owned(),
        row_count_description: format!(
            "{} padded rows across {} SSD shards",
            geometry.padded_row_count(),
            geometry.shard_count()
        ),
        quantization_summary: "4-bit packed SSD shards (read row-by-row)".to_owned(),
        storage_bytes: Some(footprint.ssd_ngram_table_bytes),
        per_token_or_fixed_note: Some(format!(
            "First prime={} | last prime={} | kernel_size={}",
            geometry
                .head_vocabulary_sizes()
                .first()
                .copied()
                .unwrap_or(0),
            geometry
                .head_vocabulary_sizes()
                .last()
                .copied()
                .unwrap_or(0),
            architecture.ngram_convolution_kernel_size
        )),
        columns: vec![
            column(
                "head_id",
                "UINT8",
                Some("PRIMARY KEY"),
                format!("0..{} (bigrams + trigrams)", head_count.saturating_sub(1)),
            ),
            column(
                "hash_bucket",
                "UINT64",
                Some("PRIMARY KEY"),
                "Multiplicative-XOR hash mod prime[head_id]",
            ),
            column(
                "ngram_fragment",
                format!("VECTOR({per_head_width})"),
                None,
                "Gated into the 4 residual lanes via per-lane relevance scores",
            ),
        ],
        partitioning_note: Some(format!(
            "PARTITION BY RANGE (shard_id 0..{})",
            geometry.shard_count().saturating_sub(1)
        )),
    }
}

fn build_routed_experts_table(
    config: &Qwen3_5Config,
    footprint: &MemoryFootprintSummary,
) -> TableDescriptor {
    let gate_q = format_quantization_profile(routed_expert_projection_profile(config, "gate_proj"));
    let down_q = format_quantization_profile(routed_expert_projection_profile(config, "down_proj"));
    let quant_summary = if gate_q == down_q {
        gate_q
    } else {
        format!("gate/up: {gate_q} | down_proj: {down_q}")
    };
    TableDescriptor {
        tier: StorageTier::FrozenCatalog,
        table_name: "catalog.routed_experts".to_owned(),
        plain_title: "Specialist Knowledge Shards".to_owned(),
        plain_summary:
            "Holds 256 specialist tables per layer; only the top 8 wake up per word to recall facts and domain patterns."
                .to_owned(),
        tour_topics: vec![
            "facts_vs_reasoning".to_owned(),
            "knowledge_packs".to_owned(),
        ],
        sql_role: format!(
            "SHARD ROUTER LIMIT {} — sparse associative (WHERE_KEY -> SET_VALUE) specialist shards",
            config.experts_per_token()
        ),
        formal_memory_area: "astro_expert_cache (resident when whole, or paged from SSD)"
            .to_owned(),
        row_count_description: format!(
            "{} layers x {} experts ({} total shards, {} active/token)",
            config.layer_count(),
            config.expert_count(),
            u64::from(config.layer_count()) * u64::from(config.expert_count()),
            config.experts_per_token()
        ),
        quantization_summary: quant_summary,
        storage_bytes: Some(footprint.astro_expert_cache_complete_bytes),
        per_token_or_fixed_note: None,
        columns: vec![
            column(
                "layer_id",
                "UINT8",
                Some("PRIMARY KEY"),
                format!("0..{}", config.layer_count().saturating_sub(1)),
            ),
            column(
                "expert_id",
                "UINT16",
                Some("PRIMARY KEY"),
                format!("0..{}", config.expert_count().saturating_sub(1)),
            ),
            column(
                "where_gate_key",
                format!(
                    "MATRIX({}, {})",
                    config.expert_intermediate_size(),
                    config.hidden_size()
                ),
                None,
                "SwiGLU WHERE-predicate match (gate_proj)",
            ),
            column(
                "where_up_key",
                format!(
                    "MATRIX({}, {})",
                    config.expert_intermediate_size(),
                    config.hidden_size()
                ),
                None,
                "SwiGLU payload selector (up_proj)",
            ),
            column(
                "set_value_payload",
                format!(
                    "MATRIX({}, {})",
                    config.hidden_size(),
                    config.expert_intermediate_size()
                ),
                None,
                "Output fact/feature payload written to residual (down_proj)",
            ),
        ],
        partitioning_note: Some("PARTITION BY LIST (layer_id, expert_id)".to_owned()),
    }
}

fn build_shared_experts_table(config: &Qwen3_5Config) -> TableDescriptor {
    let quant = format_quantization_profile(config.quantization_profile_for_module(
        "language_model.model.layers.0.mlp.shared_expert.down_proj",
    ));
    TableDescriptor {
        tier: StorageTier::FrozenCatalog,
        table_name: "catalog.shared_experts".to_owned(),
        plain_title: "Always-On Reasoning & Grammar Core".to_owned(),
        plain_summary:
            "Runs on every single word alongside specialists to handle logic, deduction, and sentence structure."
                .to_owned(),
        tour_topics: vec!["facts_vs_reasoning".to_owned()],
        sql_role:
            "SHARED EXPERT ADD — always-on reasoning & syntax backbone modulated by a sigmoid gate"
                .to_owned(),
        formal_memory_area: "always-resident core weights".to_owned(),
        row_count_description: format!("{} layers x 1 always-on expert", config.layer_count()),
        quantization_summary: quant,
        storage_bytes: None,
        per_token_or_fixed_note: None,
        columns: vec![
            column(
                "layer_id",
                "UINT8",
                Some("PRIMARY KEY"),
                "One always-on shared expert per layer",
            ),
            column(
                "shared_expert_gate",
                format!("VECTOR({})", config.hidden_size()),
                None,
                "Sigmoid scalar gate controlling shared contribution",
            ),
            column(
                "shared_swiglu",
                format!(
                    "FFN({} -> {} -> {})",
                    config.hidden_size(),
                    config.shared_expert_intermediate_size(),
                    config.hidden_size()
                ),
                None,
                "Always-active SwiGLU reasoning/grammar weights",
            ),
        ],
        partitioning_note: None,
    }
}

fn build_hyper_connections_table(
    config: &Qwen3_5Config,
    architecture: Qwen4ExpArchitecture,
) -> TableDescriptor {
    let controller_count = config.layer_count() * 2 + 1;
    let lane_width = config.hidden_size() * architecture.residual_lane_count;
    let quant = format_quantization_profile(config.quantization_profile_for_module(
        "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down",
    ));
    TableDescriptor {
        tier: StorageTier::FrozenCatalog,
        table_name: "catalog.hyper_connections".to_owned(),
        plain_title: "4-Lane Highway Switches".to_owned(),
        plain_summary:
            "Controls how each layer reads from and writes back onto the 4 parallel working lanes."
                .to_owned(),
        tour_topics: vec!["facts_vs_reasoning".to_owned()],
        sql_role:
            "BUS READ / WRITE-BACK — replaces standalone RMSNorms with 4-lane routing switches"
                .to_owned(),
        formal_memory_area: "always-resident core weights".to_owned(),
        row_count_description: format!(
            "{controller_count} controllers ({} attn + {} mlp + 1 final mixer)",
            config.layer_count(),
            config.layer_count()
        ),
        quantization_summary: quant,
        storage_bytes: None,
        per_token_or_fixed_note: Some(format!(
            "Bus width={lane_width} ({} lanes x {}) | low_rank={}",
            architecture.residual_lane_count,
            config.hidden_size(),
            architecture.hyper_connection_low_rank
        )),
        columns: vec![
            column(
                "controller_id",
                "TEXT",
                Some("PRIMARY KEY"),
                "layer.{L}.{attn|mlp}_hyper_connection or hyper_connection_mixer",
            ),
            column(
                "hc_norm_weight",
                format!("VECTOR({lane_width})"),
                None,
                "Grouped RMSNorm across all residual lanes",
            ),
            column(
                "input_mix_lowrank",
                format!(
                    "LOWRANK({lane_width} -> {} -> {lane_width})",
                    architecture.hyper_connection_low_rank
                ),
                None,
                "Computes per-lane read weights",
            ),
            column(
                "block_inject_weight",
                format!("MATRIX({}, {lane_width})", architecture.residual_lane_count),
                None,
                "Explicit [w0..w3] lane write-back weights (NULL on final mixer)",
            ),
        ],
        partitioning_note: None,
    }
}

fn build_lm_head_table(config: &Qwen3_5Config) -> TableDescriptor {
    let quant = format_quantization_profile(
        config.quantization_profile_for_module("language_model.lm_head"),
    );
    TableDescriptor {
        tier: StorageTier::FrozenCatalog,
        table_name: "catalog.lm_head".to_owned(),
        plain_title: "Next-Word Scoreboard".to_owned(),
        plain_summary:
            "Scores every word in the vocabulary against the final working state to pick the next word."
                .to_owned(),
        tour_topics: vec![
            "facts_vs_reasoning".to_owned(),
            "knowledge_packs".to_owned(),
        ],
        sql_role: "FULL-CATALOG RANK — scores all vocabulary rows to emit next-token probabilities"
            .to_owned(),
        formal_memory_area: "always-resident core weights".to_owned(),
        row_count_description: format!("{} vocabulary output rows", config.vocabulary_size()),
        quantization_summary: quant,
        storage_bytes: None,
        per_token_or_fixed_note: None,
        columns: vec![
            column("token_id", "UINT32", Some("PRIMARY KEY"), "Output token ID"),
            column(
                "logit_weight_row",
                format!("VECTOR({})", config.hidden_size()),
                None,
                "Dot-product against final merged hidden state",
            ),
        ],
        partitioning_note: None,
    }
}

fn build_vision_tower_table(footprint: &MemoryFootprintSummary) -> TableDescriptor {
    TableDescriptor {
        tier: StorageTier::FrozenCatalog,
        table_name: "catalog.vision_tower".to_owned(),
        plain_title: "On-Demand Image Reader".to_owned(),
        plain_summary:
            "Turns attached images into visual meaning tokens on demand and stays unloaded during text-only chats."
                .to_owned(),
        tour_topics: vec!["million_token_memory".to_owned()],
        sql_role:
            "IMAGE PATCH ENCODER — projects image patches into token embedding space on demand"
                .to_owned(),
        formal_memory_area: "lazy vision weights (loaded only while encoding images)".to_owned(),
        row_count_description: "Vision Transformer + spatial merger".to_owned(),
        quantization_summary: "BF16 unquantized".to_owned(),
        storage_bytes: Some(footprint.vision_tower_bytes),
        per_token_or_fixed_note: None,
        columns: vec![
            column(
                "patch_id",
                "UINT32",
                Some("PRIMARY KEY"),
                "Spatially merged image patch index",
            ),
            column(
                "visual_embedding",
                "VECTOR(hidden_size)",
                None,
                "Injected at <|image_pad|> positions before Layer 0",
            ),
        ],
        partitioning_note: None,
    }
}
