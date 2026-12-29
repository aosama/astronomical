//! Plain-English formatters for `astronomical ngram` inspection outputs:
//! Test Recall (`ask`), Inspect Phrase (`probe`), Memory On vs. Off (`ablate`),
//! Storage Files (`shards`), and 72-byte Memory Row inspection (`row`).

use std::io::Write;

use ngram_database_contract::{
    InferenceReplyReport, InspectedHeadRow, NgramAblationReport, PhraseXrayReport, ShardAtlasEntry,
};

const BINARY_MEGABYTE_BYTES: f64 = 1_048_576.0;
const BINARY_GIGABYTE_BYTES: f64 = 1_073_741_824.0;
const MAX_TOP_STARTING_WORDS: usize = 6;

pub(crate) fn write_phrase_probe(
    model_id: &str,
    report: &PhraseXrayReport,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(
        stdout,
        "[{model_id}] Phrase inspection for {:?} ({} word pieces):",
        report.phrase,
        report.tokens.len()
    )?;
    for tok in &report.tokens {
        let modified_rows: Vec<String> = tok
            .heads
            .iter()
            .filter(|head| head.is_modified)
            .map(|head| format!("H{}:#{}", head.hit.head_index, head.hit.global_row_id))
            .collect();
        writeln!(
            stdout,
            "  [{:02}] {:?} (id={}) 2g={:?} 3g={:?} gates=[{:.2}, {:.2}, {:.2}, {:.2}] edited={}/{}",
            tok.token_position,
            tok.token_text,
            tok.token_id,
            tok.bigram_text,
            tok.trigram_text,
            tok.lane_gates[0],
            tok.lane_gates[1],
            tok.lane_gates[2],
            tok.lane_gates[3],
            modified_rows.len(),
            tok.heads.len()
        )?;
        if !modified_rows.is_empty() {
            writeln!(stdout, "       modified rows: {}", modified_rows.join(", "))?;
        }
    }
    Ok(())
}

pub(crate) fn write_ablation(
    model_id: &str,
    report: &NgramAblationReport,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(
        stdout,
        "[{model_id}] Memory On vs. Off for {:?} (read-only A/B test):",
        report.question
    )?;
    writeln!(
        stdout,
        "  Memory On ({:.1} tok/s):         {}",
        report.with_ngram.decode_tokens_per_second, report.with_ngram.reply_text
    )?;
    writeln!(
        stdout,
        "  Memory Turned Off ({:.1} tok/s): {}",
        report.ablated_ngram.decode_tokens_per_second, report.ablated_ngram.reply_text
    )
}

pub(crate) fn write_inference_reply(
    report: &InferenceReplyReport,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    writeln!(stdout, "{}", report.reply_text)?;
    let mut triggered_rows: Vec<String> = Vec::new();
    for tok in &report.prompt_telemetry {
        for &row_id in &tok.touched_modified_rows {
            triggered_rows.push(format!("{:?} -> #{row_id}", tok.token_text));
        }
    }
    writeln!(
        stdout,
        "({} ms · {:.1} tok/s · {} prompt tokens · {} edited row hit(s))",
        report.total_elapsed_ms.round() as u64,
        report.decode_tokens_per_second,
        report.prompt_token_count,
        triggered_rows.len()
    )?;
    if !report.first_token_top_candidates.is_empty() {
        let top_words: Vec<String> = report
            .first_token_top_candidates
            .iter()
            .take(MAX_TOP_STARTING_WORDS)
            .map(|cand| format!("{:?} {:.1}%", cand.token_text, cand.probability * 100.0))
            .collect();
        writeln!(stdout, "Top starting words: {}", top_words.join(" · "))?;
    }
    if !triggered_rows.is_empty() {
        writeln!(stdout, "Saved rows used:    {}", triggered_rows.join(", "))?;
    }
    Ok(())
}

pub(crate) fn write_shards(
    model_id: &str,
    all_shards: &[ShardAtlasEntry],
    visible_shards: &[ShardAtlasEntry],
    modified_only: bool,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    let edited_files = all_shards
        .iter()
        .filter(|shard| shard.modified_row_count > 0)
        .count();
    let total_bytes: u64 = all_shards.iter().map(|shard| shard.total_bytes).sum();
    writeln!(
        stdout,
        "[{model_id}] Storage files: {} total ({:.2} GB) · {} containing saved facts{}",
        all_shards.len(),
        total_bytes as f64 / BINARY_GIGABYTE_BYTES,
        edited_files,
        if modified_only {
            " (showing edited only)"
        } else {
            ""
        }
    )?;
    if visible_shards.is_empty() {
        return writeln!(stdout, "  No edited memory files in this model yet.");
    }
    for shard in visible_shards {
        let size_mb = shard.total_bytes as f64 / BINARY_MEGABYTE_BYTES;
        let last_row = shard
            .first_global_row
            .saturating_add(shard.row_count.saturating_sub(1));
        writeln!(
            stdout,
            "  S{:03}  {}  rows {}..={} ({:.1} MB)  edited={}",
            shard.shard_index,
            shard.shard_file_name,
            shard.first_global_row,
            last_row,
            size_mb,
            shard.modified_row_count
        )?;
    }
    Ok(())
}

pub(crate) fn write_inspected_row(
    model_id: &str,
    row: &InspectedHeadRow,
    stdout: &mut dyn Write,
) -> std::io::Result<()> {
    let coord = row.coordinate;
    let head_note = match (coord.head_index, coord.ngram_order) {
        (Some(head), Some(order)) => format!(" · Head {head} ({order}-gram)"),
        (Some(head), None) => format!(" · Head {head}"),
        _ => String::new(),
    };
    writeln!(
        stdout,
        "[{model_id}] Row #{} · Shard {}{head_note}",
        coord.global_row_id, coord.shard_index
    )?;
    writeln!(
        stdout,
        "  File:       {} @ byte offset {} (shard row {})",
        row.shard_file_name, row.weight_file_offset, coord.shard_local_row
    )?;
    writeln!(
        stdout,
        "  Stats:      L2 norm {:.4} · range [{:.4}, {:.4}] · {} values",
        row.l2_norm,
        row.min_value,
        row.max_value,
        row.dequantized_values.len()
    )?;
    writeln!(
        stdout,
        "  Raw bytes:  {} B total (64 B packed 4-bit weights, 4 B BF16 scales, 4 B BF16 biases)",
        row.raw_bytes.total_byte_len()
    )?;
    writeln!(
        stdout,
        "  Weights:    {}",
        format_hex_bytes(&row.raw_bytes.packed_weight_bytes)
    )?;
    writeln!(
        stdout,
        "  Scales:     {}",
        format_hex_bytes(&row.raw_bytes.scale_bytes)
    )?;
    writeln!(
        stdout,
        "  Biases:     {}",
        format_hex_bytes(&row.raw_bytes.bias_bytes)
    )
}

fn format_hex_bytes(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<String>>()
        .join(" ")
}
