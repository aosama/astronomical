//! The table of the reference set: one row a model, its size on disk, and
//! what a release does under each memory limit of the ladder.
//!
//! It is printed from the two files that decide it, the reference set for
//! the ladder and each model's smallest limit, and the catalog for the size
//! and the memory a model needs, so the answer to "which models are
//! measured, under what memory" is a command's output and never somebody's
//! recollection.
//!
//! Where a model's climb stops is an estimate here: the first limit the
//! catalog says holds the whole model. Measuring follows the engine instead
//! (`measurement_cases::smaller_limit_holding_the_whole_model`): it goes on
//! to the next limit while the engine still streams and stops once the
//! engine reports the whole model in memory, so a model that needs nearly
//! all of a limit may be measured one limit further than the table shows.

use std::fmt::Write as _;

use crate::measure_speed::reference_set::ReferenceSet;
use crate::measure_speed::speed_catalog::{CatalogSize, catalog_size};

/// AGENTS.md, "One Gigabyte Everywhere": the gigabyte Apple uses for memory.
const BYTES_PER_GIGABYTE: u64 = 1_073_741_824;
const MEASURED_MARK: &str = "✓";

/// The markdown table, or the first model the catalog gives no size for: a
/// reference model outside the catalog could not be downloaded to measure.
pub fn reference_set_table(
    reference_set: &ReferenceSet,
    catalog_text: &str,
) -> Result<String, String> {
    let mut table_text = header_rows(&reference_set.memory_ladder_gb);
    let mut measured_case_count = 0_usize;
    for model_id in model_ids_in_order(reference_set) {
        let model_size = catalog_size(catalog_text, model_id).ok_or_else(|| {
            format!("the catalog gives no size on disk and memory for {model_id}")
        })?;
        let mut row_text = format!(
            "| {model_id} | {} |",
            gigabytes_title(model_size.size_on_disk_bytes)
        );
        for memory_limit_gb in &reference_set.memory_ladder_gb {
            let cell_text = limit_cell(reference_set, model_id, model_size, *memory_limit_gb);
            if cell_text == MEASURED_MARK {
                measured_case_count += 1;
            }
            let _ = write!(row_text, " {cell_text} |");
        }
        let _ = writeln!(table_text, "{row_text}");
    }
    let model_count = model_ids_in_order(reference_set).len();
    let _ = writeln!(
        table_text,
        "\n{model_count} models, {measured_case_count} cases. {MEASURED_MARK}: measured and reported under that limit. Same as N GB: the whole model is in memory under N GB, so nothing larger is measured. Empty: below the smallest limit the model is reported under."
    );
    Ok(table_text)
}

/// Empty below the model's smallest limit, a mark up to the first limit that
/// holds the whole model, and a pointer at that limit above it.
fn limit_cell(
    reference_set: &ReferenceSet,
    model_id: &str,
    model_size: CatalogSize,
    memory_limit_gb: u64,
) -> String {
    let is_a_reference_case = reference_set.cases.iter().any(|reference_case| {
        reference_case.model_id == model_id
            && reference_case.maximum_mlx_memory_gb == Some(memory_limit_gb)
    });
    if !is_a_reference_case {
        return String::new();
    }
    let mut limit_holding_the_whole_model_gb: Option<u64> = None;
    for reference_case in &reference_set.cases {
        if reference_case.model_id != model_id {
            continue;
        }
        if let Some(case_limit_gb) = reference_case.maximum_mlx_memory_gb
            && model_size.memory_needed_bytes <= case_limit_gb * BYTES_PER_GIGABYTE
        {
            limit_holding_the_whole_model_gb = Some(case_limit_gb);
            break;
        }
    }
    match limit_holding_the_whole_model_gb {
        Some(whole_model_limit_gb) if memory_limit_gb > whole_model_limit_gb => {
            format!("same as {whole_model_limit_gb} GB")
        }
        _ => MEASURED_MARK.to_owned(),
    }
}

fn header_rows(memory_ladder_gb: &[u64]) -> String {
    let mut header_text = String::from("| Model | Size on Disk |");
    let mut divider_text = String::from("|---|---:|");
    for memory_limit_gb in memory_ladder_gb {
        let _ = write!(header_text, " {memory_limit_gb} GB |");
        divider_text.push_str(":-:|");
    }
    format!("{header_text}\n{divider_text}\n")
}

fn model_ids_in_order(reference_set: &ReferenceSet) -> Vec<&str> {
    let mut model_ids: Vec<&str> = Vec::new();
    for reference_case in &reference_set.cases {
        if !model_ids.contains(&reference_case.model_id.as_str()) {
            model_ids.push(&reference_case.model_id);
        }
    }
    model_ids
}

/// One decimal, as the Models page and the home page state a model's size.
#[expect(
    clippy::cast_precision_loss,
    reason = "a model's size in bytes is far below 2^53"
)]
fn gigabytes_title(byte_count: u64) -> String {
    format!("{:.1} GB", byte_count as f64 / BYTES_PER_GIGABYTE as f64)
}

#[cfg(test)]
#[path = "reference_set_table_tests.rs"]
mod reference_set_table_tests;
