//! Plain-English and JSON formatting for `astronomical ngram` outputs (`1 GB = 2^30` bytes).

use std::io::Write;

use ngram_database_contract::{
    FactCompileStatus, FactInputShape, NgramDatabaseOverview, NgramModelSlotSummary,
    PhrasingSuiteRole, PhrasingVerificationRecord, ShardAtlasEntry, SqlExecutionOutput,
    StoredNgramFact, VerifiedSelectedFact,
};

use crate::verbs::ngram::ngram_arguments::{NgramDisplayOptions, NgramFactStatusFilter};
use crate::verbs::ngram::ngram_inspect_formatting::{
    write_ablation, write_inference_reply, write_inspected_row, write_phrase_probe, write_shards,
};

const BINARY_GIGABYTE_BYTES: f64 = 1_073_741_824.0;

pub fn format_ngram_output(
    model_id: &str,
    output: &SqlExecutionOutput,
    options: &NgramDisplayOptions,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    if options.output_json {
        return write_filtered_json(output, options, stdout);
    }
    match output {
        SqlExecutionOutput::Models { models } => write_models_list(models, stdout),
        SqlExecutionOutput::Overview(overview) => write_overview(overview, stdout),
        SqlExecutionOutput::Selected { facts } => {
            let visible = filter_selected_facts(facts, options);
            write_selected_facts(model_id, facts, &visible, options.show_fact_details, stdout)
        }
        SqlExecutionOutput::Shards { shards } => {
            let visible = filter_shards(shards, options.modified_shards_only);
            write_shards(
                model_id,
                shards,
                &visible,
                options.modified_shards_only,
                stdout,
            )
        }
        SqlExecutionOutput::InspectedRow(row) => write_inspected_row(model_id, row, stdout),
        SqlExecutionOutput::Mutated {
            verb,
            affected_facts,
            restored_row_count,
            compile_status,
            status_message,
        } => write_mutated_report(
            model_id,
            verb,
            affected_facts,
            *restored_row_count,
            *compile_status,
            status_message,
            stdout,
        ),
        SqlExecutionOutput::PhraseProbe(report) => write_phrase_probe(model_id, report, stdout),
        SqlExecutionOutput::Ablation(report) => write_ablation(model_id, report, stdout),
        SqlExecutionOutput::InferenceReply(report) => write_inference_reply(report, stdout),
        SqlExecutionOutput::Refined {
            refined_phrase_groups,
            remaining_pending_groups,
        } => {
            if *remaining_pending_groups > 0 {
                writeln!(
                    stdout,
                    "[{model_id}] Finished polishing pending facts across {refined_phrase_groups} topic group(s). {remaining_pending_groups} pending group(s) remain — run again, pass --limit N / --all, or target one with --id FACT_ID."
                )
            } else {
                writeln!(
                    stdout,
                    "[{model_id}] Finished polishing pending facts across {refined_phrase_groups} topic group(s)."
                )
            }
        }
        SqlExecutionOutput::CustomModelCreated(summary) => writeln!(
            stdout,
            "Created custom model '{}' (copied from '{}') at {}.\nSelect '{}' directly in Chat, /v1/models, or `astronomical ngram ... --model {}`.",
            summary.model_id,
            summary.base_model_id.as_deref().unwrap_or("original"),
            summary.model_directory,
            summary.model_id,
            summary.model_id
        ),
    }
}

fn write_filtered_json(
    output: &SqlExecutionOutput,
    options: &NgramDisplayOptions,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    let serialized = match output {
        SqlExecutionOutput::Selected { facts } => {
            let filtered = SqlExecutionOutput::Selected {
                facts: filter_selected_facts(facts, options),
            };
            serde_json::to_string_pretty(&filtered).unwrap_or_else(|_| "{}".to_owned())
        }
        SqlExecutionOutput::Shards { shards } if options.modified_shards_only => {
            let filtered = SqlExecutionOutput::Shards {
                shards: filter_shards(shards, true),
            };
            serde_json::to_string_pretty(&filtered).unwrap_or_else(|_| "{}".to_owned())
        }
        other => serde_json::to_string_pretty(other).unwrap_or_else(|_| "{}".to_owned()),
    };
    writeln!(stdout, "{serialized}")
}

pub(crate) fn filter_selected_facts(
    facts: &[VerifiedSelectedFact],
    options: &NgramDisplayOptions,
) -> Vec<VerifiedSelectedFact> {
    let query = options
        .fact_text_filter
        .as_deref()
        .map(|text| text.trim().to_ascii_lowercase())
        .filter(|text| !text.is_empty());
    facts
        .iter()
        .filter(|entry| {
            if let Some(target_id) = options.fact_id_filter
                && entry.stored.id != target_id
            {
                return false;
            }
            match options.fact_status_filter {
                NgramFactStatusFilter::All => {}
                target_bucket => {
                    if classify_fact_status(entry) != target_bucket {
                        return false;
                    }
                }
            }
            if let Some(needle) = query.as_deref() {
                let haystack = format_fact_label(&entry.stored.fact).to_ascii_lowercase();
                if !haystack.contains(needle) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect()
}

fn filter_shards(shards: &[ShardAtlasEntry], modified_only: bool) -> Vec<ShardAtlasEntry> {
    if !modified_only {
        return shards.to_vec();
    }
    shards
        .iter()
        .filter(|shard| shard.modified_row_count > 0)
        .cloned()
        .collect()
}

fn write_models_list(
    models: &[NgramModelSlotSummary],
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    if models.is_empty() {
        return writeln!(
            stdout,
            "No Qwen4 Layer-1 N-gram models are currently installed."
        );
    }
    writeln!(stdout, "Available Qwen4 N-gram models ({}):", models.len())?;
    for slot in models {
        let role = if slot.is_custom_ngram_model {
            format!(
                "Custom ({} facts, {} edited rows)",
                slot.active_fact_count, slot.modified_row_count
            )
        } else {
            "Original (read-only)".to_owned()
        };
        writeln!(stdout, "  {}  [{}]", slot.model_id, role)?;
        writeln!(stdout, "    {}", slot.model_directory)?;
    }
    Ok(())
}

fn write_overview(overview: &NgramDatabaseOverview, stdout: &mut dyn Write) -> std::io::Result<()> {
    let ngram_gb = overview.ssd_ngram_bytes as f64 / BINARY_GIGABYTE_BYTES;
    let language_gb = overview.resident_language_bytes as f64 / BINARY_GIGABYTE_BYTES;
    let role = if overview.is_custom_ngram_model {
        format!(
            "custom model (copied from `{}`) — writable & selectable in Chat",
            overview.base_model_id.as_deref().unwrap_or("original")
        )
    } else {
        "read-only original model (run `astronomical ngram create --name <custom-name>` to teach facts)"
            .to_owned()
    };
    writeln!(stdout, "Model:               {}", overview.model_id)?;
    writeln!(stdout, "Model role:          {role}")?;
    writeln!(
        stdout,
        "Memory table:        Layer {} · {}-gram · {} channels ({} per order) · {} files",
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
        "Storage used:        {ngram_gb:.2} GB memory files · {language_gb:.2} GB language weights"
    )?;
    writeln!(
        stdout,
        "Saved facts:         {} fact(s) across {} edited memory row(s)",
        overview.active_fact_count, overview.modified_row_count
    )
}

fn write_selected_facts(
    model_id: &str,
    all_facts: &[VerifiedSelectedFact],
    visible_facts: &[VerifiedSelectedFact],
    show_details: bool,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    if all_facts.is_empty() {
        return writeln!(stdout, "[{model_id}] 0 saved facts in this model.");
    }
    let mut ready_count = 0_usize;
    let mut needs_polish_count = 0_usize;
    let mut overwritten_count = 0_usize;
    for item in all_facts {
        match classify_fact_status(item) {
            NgramFactStatusFilter::Ready => ready_count += 1,
            NgramFactStatusFilter::NeedsPolish => needs_polish_count += 1,
            NgramFactStatusFilter::Overwritten => overwritten_count += 1,
            NgramFactStatusFilter::All => {}
        }
    }
    writeln!(
        stdout,
        "[{model_id}] Showing {} of {} saved fact(s) ({ready_count} ready, {needs_polish_count} needs polish, {overwritten_count} overwritten):",
        visible_facts.len(),
        all_facts.len()
    )?;
    if visible_facts.is_empty() {
        return writeln!(stdout, "  No saved facts matched your filter.");
    }
    for item in visible_facts {
        write_single_selected_fact(item, show_details, stdout)?;
    }
    Ok(())
}

fn write_single_selected_fact(
    item: &VerifiedSelectedFact,
    show_details: bool,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    let stored = &item.stored;
    let status = format_status_label(stored.compile_status, item.all_disk_rows_intact);
    let integrity = format_row_integrity_note(item);
    let suite_text = summarize_phrasings(&stored.verified_phrasings, stored.target_probability);
    writeln!(
        stdout,
        "  #{} (v{}) [{}] {}",
        stored.id,
        stored.revision,
        status,
        format_fact_label(&stored.fact)
    )?;
    writeln!(
        stdout,
        "     {suite_text} · {} rows ({integrity}) · {:.1}s",
        stored.touched_rows.len(),
        stored.compile_elapsed_ms / 1000.0
    )?;
    if show_details {
        write_stored_fact_details(stored, stdout)?;
    }
    Ok(())
}

fn classify_fact_status(entry: &VerifiedSelectedFact) -> NgramFactStatusFilter {
    if !entry.all_disk_rows_intact {
        return NgramFactStatusFilter::Overwritten;
    }
    match entry.stored.compile_status {
        FactCompileStatus::Locked => NgramFactStatusFilter::Ready,
        FactCompileStatus::Refining => NgramFactStatusFilter::NeedsPolish,
    }
}

fn format_row_integrity_note(item: &VerifiedSelectedFact) -> String {
    let total_rows = item.stored.touched_rows.len();
    let peers = format_fact_id_list(&item.colliding_fact_ids);
    if !item.all_disk_rows_intact {
        let overwritten = item.overwritten_row_count.max(1);
        if peers.is_empty() {
            return format!("{overwritten}/{total_rows} rows overwritten on disk");
        }
        return format!("{overwritten}/{total_rows} rows overwritten by {peers}");
    }
    if !peers.is_empty() {
        return format!("Verified on disk · shares rows with {peers}");
    }
    "Verified on disk".to_owned()
}

fn format_fact_id_list(ids: &[u64]) -> String {
    ids.iter()
        .map(|fact_id| format!("#{fact_id}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn write_mutated_report(
    model_id: &str,
    verb: &str,
    affected_facts: &[StoredNgramFact],
    restored_row_count: usize,
    compile_status: FactCompileStatus,
    status_message: &str,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    let status = format_status_label(compile_status, true);
    writeln!(stdout, "[{model_id}] {verb} ({status}): {status_message}")?;
    if restored_row_count > 0 {
        writeln!(
            stdout,
            "  Restored {restored_row_count} memory row(s) to original untouched bytes."
        )?;
    }
    for fact in affected_facts {
        let suite_text = summarize_phrasings(&fact.verified_phrasings, fact.target_probability);
        writeln!(
            stdout,
            "  Fact #{} (v{}): {}",
            fact.id,
            fact.revision,
            format_fact_label(&fact.fact)
        )?;
        writeln!(
            stdout,
            "  Time: {:.1}s · Confidence: {:.1}% · {suite_text} · {} rows",
            fact.compile_elapsed_ms / 1000.0,
            fact.target_probability * 100.0,
            fact.touched_rows.len()
        )?;
        write_stored_fact_details(fact, stdout)?;
    }
    Ok(())
}

fn write_stored_fact_details(
    stored: &StoredNgramFact,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    if let Some(locality) = &stored.locality_check {
        let note = if locality.regressions.is_empty() {
            format!(
                "0 other facts affected ({} checked)",
                locality.probed_fact_ids.len()
            )
        } else {
            format!("{} other fact(s) affected", locality.regressions.len())
        };
        writeln!(stdout, "     Safety check: {note}")?;
    }
    if !stored.verified_phrasings.is_empty() {
        writeln!(stdout, "     How the model answered:")?;
        for rec in &stored.verified_phrasings {
            let role = match rec.suite_role {
                PhrasingSuiteRole::Template => "Standard",
                PhrasingSuiteRole::GeneratedSupervised => "Extra",
                PhrasingSuiteRole::GeneratedHeldOut => "Unseen",
            };
            let verdict = if rec.passed { "Pass" } else { "Fail" };
            writeln!(
                stdout,
                "       [{role} · {verdict}] {} -> {}",
                rec.question,
                clean_verification_reply(&rec.reply_text)
            )?;
        }
    }
    if !stored.touched_rows.is_empty() {
        let row_labels: Vec<String> = stored
            .touched_rows
            .iter()
            .map(|row| format!("#{} (S{})", row.global_row_id, row.shard_index))
            .collect();
        writeln!(stdout, "     Edited rows: {}", row_labels.join(", "))?;
    }
    Ok(())
}

fn format_fact_label(shape: &FactInputShape) -> String {
    match shape {
        FactInputShape::Triple {
            entity,
            relation,
            value,
        } => format!("{entity} · {relation} -> {value}"),
        FactInputShape::PhraseFact { phrase, fact_text } => format!("{phrase} -> {fact_text}"),
    }
}

fn format_status_label(
    compile_status: FactCompileStatus,
    all_disk_rows_intact: bool,
) -> &'static str {
    if !all_disk_rows_intact {
        return "Overwritten";
    }
    match compile_status {
        FactCompileStatus::Locked => "Ready",
        FactCompileStatus::Refining => "Needs Polish",
    }
}

fn summarize_phrasings(
    phrasings: &[PhrasingVerificationRecord],
    target_probability: f32,
) -> String {
    if phrasings.is_empty() {
        return format!(
            "Not verified yet ({:.1}% train confidence)",
            target_probability * 100.0
        );
    }
    let supervised_total = phrasings
        .iter()
        .filter(|rec| rec.suite_role != PhrasingSuiteRole::GeneratedHeldOut)
        .count();
    let supervised_passed = phrasings
        .iter()
        .filter(|rec| rec.suite_role != PhrasingSuiteRole::GeneratedHeldOut && rec.passed)
        .count();
    let held_total = phrasings.len().saturating_sub(supervised_total);
    let held_passed = phrasings
        .iter()
        .filter(|rec| rec.suite_role == PhrasingSuiteRole::GeneratedHeldOut && rec.passed)
        .count();
    if held_total > 0 {
        format!(
            "{supervised_passed}/{supervised_total} test questions passed · {held_passed}/{held_total} new phrasings"
        )
    } else {
        format!("{supervised_passed}/{supervised_total} test questions passed")
    }
}

fn clean_verification_reply(raw_reply: &str) -> String {
    let trimmed = raw_reply.trim();
    if trimmed.is_empty() {
        return "(empty reply)".to_owned();
    }
    if let Some(after_prefix) = trimmed.strip_prefix("off(")
        && let Some(quote_start) = after_prefix.find("): '")
    {
        let body = &after_prefix[quote_start + 4..];
        if let Some(quote_end) = body.find("' | high(") {
            return body[..quote_end].trim().to_owned();
        }
    }
    trimmed.to_owned()
}
