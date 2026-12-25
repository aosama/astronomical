use super::{
    BrinJoinStats, DeltaNetGateStats, ExplainAnalyzeReport, LogitLensLayerSnapshot, NgramLookupRow,
    OperatorKind, PredictedTokenCandidate, QueryPlanNode, RoutedExpertSelection,
    render_explain_json, render_explain_text,
};

fn sample_ngram_node() -> QueryPlanNode {
    QueryPlanNode {
        operator: OperatorKind::NgramHashLookup,
        layer_index: Some(1),
        table_name: "catalog.ngram_hash_tables".to_owned(),
        elapsed_millis: 0.40,
        weight_bytes_scanned: 4_096,
        effective_bandwidth_gb_per_second: 0.01,
        summary_detail: "16 prime-hashed rows fetched".to_owned(),
        routed_experts: Vec::new(),
        shared_expert_gate: None,
        lane_write_back_weights: None,
        ngram_lookup_rows: Some(vec![NgramLookupRow {
            head_index: 0,
            ngram_order: 2,
            global_row_id: 42,
            shard_index: 0,
            shard_local_row: 42,
        }]),
        deltanet_gate_stats: None,
        brin_join_stats: None,
    }
}

fn sample_deltanet_node() -> QueryPlanNode {
    QueryPlanNode {
        operator: OperatorKind::RollingUpsert,
        layer_index: Some(1),
        table_name: "session.deltanet_state".to_owned(),
        elapsed_millis: 0.25,
        weight_bytes_scanned: 16 * 1_048_576,
        effective_bandwidth_gb_per_second: 62.5,
        summary_detail: "Gated DeltaNet recurrence".to_owned(),
        routed_experts: Vec::new(),
        shared_expert_gate: None,
        lane_write_back_weights: Some(vec![0.4, 0.2, -0.1, 0.3]),
        ngram_lookup_rows: None,
        deltanet_gate_stats: Some(DeltaNetGateStats {
            head_count: 32,
            retention_mean: 0.85,
            retention_min: 0.40,
            retention_max: 0.99,
            write_beta_mean: 0.22,
            write_beta_max: 0.61,
        }),
        brin_join_stats: None,
    }
}

fn sample_brin_node() -> QueryPlanNode {
    QueryPlanNode {
        operator: OperatorKind::BrinHistoryJoin,
        layer_index: Some(3),
        table_name: "session.sparse_attention_kv".to_owned(),
        elapsed_millis: 0.30,
        weight_bytes_scanned: 12 * 1_048_576,
        effective_bandwidth_gb_per_second: 39.1,
        summary_detail: "Sparse full attention".to_owned(),
        routed_experts: Vec::new(),
        shared_expert_gate: None,
        lane_write_back_weights: None,
        ngram_lookup_rows: None,
        deltanet_gate_stats: None,
        brin_join_stats: Some(BrinJoinStats {
            total_context_tokens: 5,
            indexer_budget_tokens: 2_048,
            compress_ratio_tokens: 4,
            brin_pruning_engaged: false,
            complete_blocks_available: 1,
            blocks_kept: 1,
        }),
    }
}

fn sample_router_node() -> QueryPlanNode {
    QueryPlanNode {
        operator: OperatorKind::ShardRouterLimitK,
        layer_index: Some(1),
        table_name: "catalog.routed_experts".to_owned(),
        elapsed_millis: 0.55,
        weight_bytes_scanned: 18 * 1_048_576,
        effective_bandwidth_gb_per_second: 32.0,
        summary_detail: "Top-8 of 256 routed experts".to_owned(),
        routed_experts: vec![
            RoutedExpertSelection {
                expert_id: 142,
                router_weight: 0.41,
            },
            RoutedExpertSelection {
                expert_id: 87,
                router_weight: 0.19,
            },
        ],
        shared_expert_gate: Some(0.73),
        lane_write_back_weights: Some(vec![0.5, 0.1, 0.2, 0.2]),
        ngram_lookup_rows: None,
        deltanet_gate_stats: None,
        brin_join_stats: None,
    }
}

fn sample_report() -> ExplainAnalyzeReport {
    ExplainAnalyzeReport {
        model_name: "Qwen4-35B-A3B-Test".to_owned(),
        architecture_family: "Qwen4 MoE (qwen4_moe)".to_owned(),
        prompt: "The capital of France is".to_owned(),
        prompt_token_ids: vec![785, 6722, 315, 9625, 374],
        prompt_token_texts: vec![
            "The".to_owned(),
            " capital".to_owned(),
            " of".to_owned(),
            " France".to_owned(),
            " is".to_owned(),
        ],
        inspected_token_position: 4,
        total_elapsed_millis: 12.5,
        total_weight_bytes_scanned: 2 * 1_073_741_824,
        aggregate_bandwidth_gb_per_second: 160.0,
        plan_nodes: vec![
            sample_ngram_node(),
            sample_deltanet_node(),
            sample_brin_node(),
            sample_router_node(),
        ],
        final_predictions: vec![PredictedTokenCandidate {
            rank: 1,
            token_id: 12095,
            decoded_text: " Paris".to_owned(),
            logit: 21.4,
            probability: 0.96,
        }],
        logit_lens: vec![LogitLensLayerSnapshot {
            layer_index: 1,
            top_candidates: vec![PredictedTokenCandidate {
                rank: 1,
                token_id: 12095,
                decoded_text: " Paris".to_owned(),
                logit: 14.0,
                probability: 0.55,
            }],
        }],
    }
}

#[test]
fn should_render_postgres_style_explain_plan_with_sql_operators_and_logit_lens() {
    let report = sample_report();
    let rendered = render_explain_text(&report);

    assert!(rendered.contains("EXPLAIN ANALYZE — Qwen4-35B-A3B-Test"));
    assert!(rendered.contains("NGRAM HASH LOOKUP"));
    assert!(rendered.contains("ROLLING UPSERT"));
    assert!(rendered.contains("BRIN-INDEXED HISTORY JOIN"));
    assert!(rendered.contains("SHARD ROUTER LIMIT K"));
    assert!(rendered.contains("Routed shards: #142(0.41) #087(0.19) | shared_gate=0.730"));
    assert!(rendered.contains("LOGIT LENS"));
    assert!(rendered.contains("\" Paris\""));
    assert!(rendered.contains("Total Weights Scanned: 2.00 GB"));
}

#[test]
fn should_round_trip_explain_report_through_json() {
    let report = sample_report();
    let json = render_explain_json(&report).expect("report should serialize");
    let parsed: ExplainAnalyzeReport =
        serde_json::from_str(&json).expect("serialized report should deserialize");
    assert_eq!(parsed, report);
}
