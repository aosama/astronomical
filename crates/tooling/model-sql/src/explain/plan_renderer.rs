//! Renders an [`ExplainAnalyzeReport`] as a Postgres-style `EXPLAIN ANALYZE`
//! execution plan tree or structured JSON.

use std::fmt::Write as _;

use crate::binary_units::format_binary_size;

use super::query_plan::{
    ExplainAnalyzeReport, LogitLensLayerSnapshot, PredictedTokenCandidate, QueryPlanNode,
};

/// Formats `report` as an intention-revealing Postgres-style execution plan.
#[must_use]
pub fn render_explain_text(report: &ExplainAnalyzeReport) -> String {
    let mut rendered = String::new();
    append_report_header(&mut rendered, report);
    append_plan_nodes(&mut rendered, &report.plan_nodes);
    append_final_predictions(&mut rendered, &report.final_predictions);
    if !report.logit_lens.is_empty() {
        append_logit_lens(&mut rendered, &report.logit_lens);
    }
    append_totals_footer(&mut rendered, report);
    rendered
}

/// Serializes `report` as pretty-printed JSON.
pub fn render_explain_json(report: &ExplainAnalyzeReport) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(report)
}

fn append_report_header(output: &mut String, report: &ExplainAnalyzeReport) {
    let _ = writeln!(
        output,
        "EXPLAIN ANALYZE — {} ({})",
        report.model_name, report.architecture_family
    );
    let _ = writeln!(
        output,
        "Prompt ({} tokens): {:?}",
        report.prompt_token_ids.len(),
        report.prompt
    );
    let inspected_text = report
        .prompt_token_texts
        .get(report.inspected_token_position)
        .map(String::as_str)
        .unwrap_or("");
    let inspected_id = report
        .prompt_token_ids
        .get(report.inspected_token_position)
        .copied()
        .unwrap_or(0);
    let _ = writeln!(
        output,
        "Inspected position: token[{}] = id {} ({:?})",
        report.inspected_token_position, inspected_id, inspected_text
    );
    let _ = writeln!(output, "Units: 1 GB = 2^30 = 1,073,741,824 bytes\n");
    let _ = writeln!(output, "QUERY PLAN");
    let _ = writeln!(
        output,
        "----------------------------------------------------------------------------------------"
    );
}

fn append_plan_nodes(output: &mut String, nodes: &[QueryPlanNode]) {
    for node in nodes {
        let layer_tag = node.layer_index.map_or_else(
            || "     ".to_owned(),
            |layer_index| format!("L{layer_index:02}  "),
        );
        let _ = writeln!(
            output,
            "-> {layer_tag}{:<26} on {:<28} (actual time={:>6.2} ms | scanned={:>9} | {:>6.1} GB/s)",
            node.operator.display_name(),
            node.table_name,
            node.elapsed_millis,
            format_binary_size(node.weight_bytes_scanned),
            node.effective_bandwidth_gb_per_second
        );
        if !node.summary_detail.is_empty() {
            let _ = writeln!(output, "        Detail: {}", node.summary_detail);
        }
        append_node_telemetry(output, node);
    }
}

fn append_node_telemetry(output: &mut String, node: &QueryPlanNode) {
    if let Some(weights) = &node.lane_write_back_weights {
        let formatted: Vec<String> = weights
            .iter()
            .map(|weight| format!("{weight:+.3}"))
            .collect();
        let _ = writeln!(
            output,
            "        Bus write-back [w0..w{}]: [{}]",
            weights.len().saturating_sub(1),
            formatted.join(", ")
        );
    }
    if let Some(deltanet) = &node.deltanet_gate_stats {
        let _ = writeln!(
            output,
            "        DeltaNet ({} heads): retain exp(g) mean={:.3} [min={:.3}, max={:.3}] | upsert beta mean={:.3} [max={:.3}]",
            deltanet.head_count,
            deltanet.retention_mean,
            deltanet.retention_min,
            deltanet.retention_max,
            deltanet.write_beta_mean,
            deltanet.write_beta_max
        );
    }
    if let Some(brin) = &node.brin_join_stats {
        let pruning_label = if brin.brin_pruning_engaged {
            "ENGAGED"
        } else {
            "FULL CAUSAL (within budget)"
        };
        let _ = writeln!(
            output,
            "        BRIN Index: context={} tok vs budget={} tok -> {} (blocks={}/{})",
            brin.total_context_tokens,
            brin.indexer_budget_tokens,
            pruning_label,
            brin.blocks_kept,
            brin.complete_blocks_available
        );
    }
    if !node.routed_experts.is_empty() {
        let expert_list: Vec<String> = node
            .routed_experts
            .iter()
            .map(|expert| format!("#{:03}({:.2})", expert.expert_id, expert.router_weight))
            .collect();
        let shared_suffix = node
            .shared_expert_gate
            .map_or_else(String::new, |gate| format!(" | shared_gate={gate:.3}"));
        let _ = writeln!(
            output,
            "        Routed shards: {}{shared_suffix}",
            expert_list.join(" ")
        );
    }
    if let Some(ngram_rows) = &node.ngram_lookup_rows {
        let preview: Vec<String> = ngram_rows
            .iter()
            .take(8)
            .map(|row| {
                format!(
                    "h{}(n{},shard#{}:row{})",
                    row.head_index, row.ngram_order, row.shard_index, row.shard_local_row
                )
            })
            .collect();
        let ellipsis = if ngram_rows.len() > 8 {
            format!(" ... (+{} more heads)", ngram_rows.len() - 8)
        } else {
            String::new()
        };
        let _ = writeln!(
            output,
            "        N-gram lookups: {}{ellipsis}",
            preview.join(" ")
        );
    }
}

fn append_final_predictions(output: &mut String, candidates: &[PredictedTokenCandidate]) {
    let heading = format!(
        "\nSELECT TOP {} NEXT_TOKEN FROM catalog.lm_head ORDER BY probability DESC:",
        candidates.len()
    );
    append_predicted_candidates_section(output, &heading, candidates);
}

/// Formats a ranked list of next-token candidates under `heading`, shared
/// between `EXPLAIN ANALYZE` and `SELECT` reports.
pub fn append_predicted_candidates_section(
    output: &mut String,
    heading: &str,
    candidates: &[PredictedTokenCandidate],
) {
    let _ = writeln!(output, "{heading}");
    for candidate in candidates {
        let _ = writeln!(
            output,
            "  #{:<2} id={:<6} prob={:>6.2}%  logit={:>7.2}  text={:?}",
            candidate.rank,
            candidate.token_id,
            candidate.probability * 100.0,
            candidate.logit,
            candidate.decoded_text
        );
    }
}

fn append_logit_lens(output: &mut String, snapshots: &[LogitLensLayerSnapshot]) {
    let _ = writeln!(
        output,
        "\nLOGIT LENS (SELECT TOP 3 AFTER EACH LAYER via hyper_connection_mixer -> lm_head):"
    );
    for snapshot in snapshots {
        let formatted_top: Vec<String> = snapshot
            .top_candidates
            .iter()
            .take(3)
            .map(|candidate| {
                format!(
                    "{:?} ({:.1}%)",
                    candidate.decoded_text,
                    candidate.probability * 100.0
                )
            })
            .collect();
        let _ = writeln!(
            output,
            "  Layer {:02}: {}",
            snapshot.layer_index,
            formatted_top.join(" | ")
        );
    }
}

fn append_totals_footer(output: &mut String, report: &ExplainAnalyzeReport) {
    let _ = writeln!(
        output,
        "\nExecution Time: {:.2} ms",
        report.total_elapsed_millis
    );
    let _ = writeln!(
        output,
        "Total Weights Scanned: {} (aggregate {:.1} GB/s)",
        format_binary_size(report.total_weight_bytes_scanned),
        report.aggregate_bandwidth_gb_per_second
    );
}
