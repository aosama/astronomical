//! Plain-English and JSON formatting for `astronomical ngram` outputs (`1 GB = 2^30` bytes).

use std::io::Write;

use ngram_database_contract::{
    FactInputShape, InferenceReplyReport, NgramAblationReport, NgramDatabaseOverview,
    PhraseXrayReport, SqlExecutionOutput, VerifiedSelectedFact,
};

const BINARY_GIGABYTE_BYTES: f64 = 1_073_741_824.0;

pub fn format_ngram_output(
    model_id: &str,
    output: &SqlExecutionOutput,
    output_json: bool,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    if output_json {
        let serialized = serde_json::to_string_pretty(output).unwrap_or_else(|_| "{}".to_owned());
        return writeln!(stdout, "{serialized}");
    }
    match output {
        SqlExecutionOutput::Overview(overview) => write_overview(overview, stdout),
        SqlExecutionOutput::Selected { facts } => write_selected_facts(model_id, facts, stdout),
        SqlExecutionOutput::Mutated {
            verb,
            affected_facts,
            restored_row_count,
            compile_status,
            status_message,
        } => {
            writeln!(
                stdout,
                "[{model_id}] {verb} ({compile_status:?}): {status_message} (affected={}, restored_rows={restored_row_count})",
                affected_facts.len()
            )
        }
        SqlExecutionOutput::PhraseProbe(report) => write_phrase_probe(model_id, report, stdout),
        SqlExecutionOutput::Ablation(report) => write_ablation(model_id, report, stdout),
        SqlExecutionOutput::InferenceReply(report) => write_inference_reply(report, stdout),
        SqlExecutionOutput::Refined {
            refined_phrase_groups,
        } => writeln!(
            stdout,
            "[{model_id}] Completed background refinement across {refined_phrase_groups} phrase group(s)."
        ),
        SqlExecutionOutput::CustomModelCreated(summary) => writeln!(
            stdout,
            "Created custom N-gram model '{}' (cloned from '{}') at {}.\nSelect '{}' directly in Chat, /v1/models, or `astronomical ngram --model {}`.",
            summary.model_id,
            summary.base_model_id.as_deref().unwrap_or("base"),
            summary.model_directory,
            summary.model_id,
            summary.model_id
        ),
    }
}

fn write_overview(overview: &NgramDatabaseOverview, stdout: &mut dyn Write) -> std::io::Result<()> {
    let ngram_gb = overview.ssd_ngram_bytes as f64 / BINARY_GIGABYTE_BYTES;
    let language_gb = overview.resident_language_bytes as f64 / BINARY_GIGABYTE_BYTES;
    let role = if overview.is_custom_ngram_model {
        format!(
            "custom N-gram model (cloned from `{}`) — writable & selectable in Chat",
            overview.base_model_id.as_deref().unwrap_or("base")
        )
    } else {
        "read-only base checkpoint (run `astronomical ngram create --name <custom-name>` to compile facts)"
            .to_owned()
    };
    writeln!(stdout, "Model:               {}", overview.model_id)?;
    writeln!(stdout, "Model role:          {role}")?;
    writeln!(
        stdout,
        "N-Gram geometry:     Layer {} · {}-gram · {} heads ({} per order) · {} shards",
        overview.ngram_layer_index,
        overview.ngram_size,
        overview.head_count,
        overview.heads_per_order,
        overview.shard_count
    )?;
    writeln!(
        stdout,
        "Physical rows:       {} padded ({} unpadded) × {} B/row ({} dims/head)",
        overview.total_padded_rows,
        overview.total_unpadded_rows,
        overview.row_stride_bytes,
        overview.head_row_width
    )?;
    writeln!(
        stdout,
        "Footprint:           {ngram_gb:.2} GB N-gram shards · {language_gb:.2} GB language weights"
    )?;
    writeln!(
        stdout,
        "Active facts:        {} fact(s) across {} modified shard row(s)",
        overview.active_fact_count, overview.modified_row_count
    )
}

fn write_selected_facts(
    model_id: &str,
    facts: &[VerifiedSelectedFact],
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    if facts.is_empty() {
        return writeln!(stdout, "[{model_id}] 0 facts stored in N-gram catalog.");
    }
    for item in facts {
        let label = match &item.stored.fact {
            FactInputShape::Triple {
                entity,
                relation,
                value,
            } => format!("{entity} / {relation} -> {value}"),
            FactInputShape::PhraseFact { phrase, fact_text } => format!("{phrase} -> {fact_text}"),
        };
        let integrity = if item.all_disk_rows_intact {
            "SHA-256 intact"
        } else {
            "DISK MISMATCH"
        };
        writeln!(
            stdout,
            "#{} [rev {}, {:?}, {}, {} rows, p={:.3}] {}",
            item.stored.id,
            item.stored.revision,
            item.stored.compile_status,
            integrity,
            item.stored.touched_rows.len(),
            item.stored.target_probability,
            label
        )?;
    }
    Ok(())
}

fn write_phrase_probe(
    model_id: &str,
    report: &PhraseXrayReport,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(
        stdout,
        "[{model_id}] 360° Layer-1 PLE X-Ray for {:?} ({} tokens):",
        report.phrase,
        report.tokens.len()
    )?;
    for tok in &report.tokens {
        let edited_heads = tok.heads.iter().filter(|h| h.is_modified).count();
        writeln!(
            stdout,
            "  [{:02}] {:?} (id={}) gates=[{:.2}, {:.2}, {:.2}, {:.2}] |z|={:.2} edited_heads={}/{}",
            tok.token_position,
            tok.token_text,
            tok.token_id,
            tok.lane_gates[0],
            tok.lane_gates[1],
            tok.lane_gates[2],
            tok.lane_gates[3],
            tok.combined_embedding_l2_norm,
            edited_heads,
            tok.heads.len()
        )?;
    }
    Ok(())
}

fn write_ablation(
    model_id: &str,
    report: &NgramAblationReport,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(
        stdout,
        "[{model_id}] Causal N-Gram Ablation for {:?}:",
        report.question
    )?;
    writeln!(
        stdout,
        "  With N-Gram shards:    {}",
        report.with_ngram.reply_text
    )?;
    writeln!(
        stdout,
        "  N-Gram shards zeroed:  {}",
        report.ablated_ngram.reply_text
    )
}

fn write_inference_reply(
    report: &InferenceReplyReport,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(stdout, "{}", report.reply_text)?;
    let hit_count: usize = report
        .prompt_telemetry
        .iter()
        .map(|tok| tok.touched_modified_rows.len())
        .sum();
    writeln!(
        stdout,
        "({} prompt tokens, {hit_count} edited row hits, {:.1} tok/s)",
        report.prompt_token_count, report.decode_tokens_per_second
    )
}
