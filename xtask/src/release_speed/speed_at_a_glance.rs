//! The grid a release's "Speed" section opens with: one row a model, one
//! column a memory limit, tokens a second writing code in each cell.
//!
//! People read release notes for a model name and a speed, and what sets
//! Astronomical apart is the memory column: the same model under 8, 16 and
//! 24 GB. So the grid shows only the reply speed of the long-prompt task,
//! the one workload every limit is measured on, with an arrow where a figure
//! moved outside its spread since the previous release. Every other figure
//! stays in the full table below it.
//!
//! Which cells hold a figure is decided by the reference set, never here and
//! never by whoever measures: a limit a model does not list there reads "not
//! reported", and a case it does list but the ledger lacks reads "not
//! measured", which a release may not publish.

use std::collections::BTreeSet;
use std::fmt::Write as _;

use super::speed_comparison::matching_measurement;
use super::speed_ledger::{FigureSpread, MacosFileCache, ReleaseSpeedLedger, SpeedMeasurement};
use crate::measure_speed::reference_set::ReferenceCase;

/// A limit the reference set leaves out for this model, on purpose.
const NOT_REPORTED: &str = "not reported";
/// A case the reference set lists, or a model outside the set, with no
/// figure in the ledger.
const NOT_MEASURED: &str = "not measured";

/// The one task every memory limit is measured on.
const GRID_TASK: &str = "code_long_prompt";

/// The grid and the line under it that says what a cell holds.
#[must_use]
pub fn speed_at_a_glance(
    previous_ledger: &ReleaseSpeedLedger,
    current_ledger: &ReleaseSpeedLedger,
    reference_cases: &[ReferenceCase],
) -> String {
    let grid_measurements: Vec<&SpeedMeasurement> = current_ledger
        .measurements
        .iter()
        .filter(|measurement| measurement.task == GRID_TASK)
        .collect();
    if grid_measurements.is_empty() {
        return String::new();
    }
    let memory_columns = memory_columns(&grid_measurements);
    let is_same_machine = previous_ledger.machine == current_ledger.machine;
    let mut grid_text = header_row(&memory_columns);
    for model_id in model_rows(&grid_measurements) {
        let mut row_text = format!("| {model_id} |");
        for memory_column in &memory_columns {
            let cell_measurement = grid_measurements.iter().find(|measurement| {
                measurement.model_id == model_id
                    && measurement.maximum_mlx_memory_gb == *memory_column
            });
            let cell_text = cell_measurement.map_or_else(
                || unmeasured_cell(reference_cases, model_id, *memory_column).to_owned(),
                |measurement| {
                    reply_cell(
                        matching_measurement(previous_ledger, measurement),
                        measurement,
                        is_same_machine,
                    )
                },
            );
            let _ = write!(row_text, " {cell_text} |");
        }
        let _ = writeln!(grid_text, "{row_text}");
    }
    let _ = writeln!(grid_text, "\n{}", legend(&grid_measurements));
    if grid_text.contains(NOT_REPORTED) {
        // Readers do not share the author's shorthand, so the grid says what
        // its one non-figure cell means.
        let _ = writeln!(
            grid_text,
            "\nNot reported: no figure is published for the model under that limit, because it would help nobody choose (too slow to be worth using there, or one case already tells its speed)."
        );
    }
    grid_text
}

/// What a cell without a figure says. A model the reference set does not
/// hold (two builds compared in one sitting) has no declared limits, so its
/// gaps read as not measured.
fn unmeasured_cell(
    reference_cases: &[ReferenceCase],
    model_id: &str,
    memory_column: Option<u64>,
) -> &'static str {
    let mut is_model_in_the_set = false;
    for reference_case in reference_cases {
        if reference_case.model_id != model_id {
            continue;
        }
        if reference_case.maximum_mlx_memory_gb == memory_column {
            return NOT_MEASURED;
        }
        is_model_in_the_set = true;
    }
    if is_model_in_the_set {
        NOT_REPORTED
    } else {
        NOT_MEASURED
    }
}

/// The reference cases the ledger has no long-prompt figure for, as "model
/// at limit": what must still be measured before the grid may be published.
#[must_use]
pub fn reference_cases_without_a_figure(
    current_ledger: &ReleaseSpeedLedger,
    reference_cases: &[ReferenceCase],
) -> Vec<String> {
    let mut missing_case_names = Vec::new();
    for reference_case in reference_cases {
        let has_a_figure = current_ledger.measurements.iter().any(|measurement| {
            measurement.task == GRID_TASK
                && measurement.model_id == reference_case.model_id
                && measurement.maximum_mlx_memory_gb == reference_case.maximum_mlx_memory_gb
        });
        if !has_a_figure {
            let limit_name = reference_case.maximum_mlx_memory_gb.map_or_else(
                || "this Mac's own memory".to_owned(),
                |memory_gb| format!("{memory_gb} GB"),
            );
            missing_case_names.push(format!("{} at {limit_name}", reference_case.model_id));
        }
    }
    missing_case_names
}

/// Memory limits from smallest to largest, the Mac's own last: the ladder
/// reads from the tightest limit up.
fn memory_columns(grid_measurements: &[&SpeedMeasurement]) -> Vec<Option<u64>> {
    let limited_columns: BTreeSet<u64> = grid_measurements
        .iter()
        .filter_map(|measurement| measurement.maximum_mlx_memory_gb)
        .collect();
    let mut memory_columns: Vec<Option<u64>> = limited_columns.into_iter().map(Some).collect();
    if grid_measurements
        .iter()
        .any(|measurement| measurement.maximum_mlx_memory_gb.is_none())
    {
        memory_columns.push(None);
    }
    memory_columns
}

/// Models in the order the reference set measures them.
fn model_rows<'ledger>(grid_measurements: &[&'ledger SpeedMeasurement]) -> Vec<&'ledger str> {
    let mut model_ids: Vec<&str> = Vec::new();
    for measurement in grid_measurements {
        if !model_ids.contains(&measurement.model_id.as_str()) {
            model_ids.push(&measurement.model_id);
        }
    }
    model_ids
}

fn header_row(memory_columns: &[Option<u64>]) -> String {
    // Lead with the unit so a casual reader sees "tokens/sec" before any figure.
    let mut header_text = String::from("| Model |");
    let mut divider_text = String::from("|---|");
    for memory_column in memory_columns {
        let column_name = memory_column.map_or_else(
            || "No memory limit (tok/s)".to_owned(),
            |memory_gb| format!("{memory_gb} GB (tok/s)"),
        );
        let _ = write!(header_text, " {column_name} |");
        divider_text.push_str("---:|");
    }
    format!("{header_text}\n{divider_text}\n")
}

/// Tokens a second, whole, with ↑ or ↓ when it moved outside the previous
/// release's spread on the same Mac. A change on another Mac would be the
/// Mac's, so it gets no arrow.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a rounded figure of tokens a second, far inside i64"
)]
fn reply_cell(
    previous_measurement: Option<&SpeedMeasurement>,
    current_measurement: &SpeedMeasurement,
    is_same_machine: bool,
) -> String {
    let current_spread: &FigureSpread = &current_measurement.figures.reply_tokens_per_second;
    // Repeat the unit in every cell: column headers alone are easy to miss.
    let figure_text = format!("{} tok/s", current_spread.median.round() as i64);
    let Some(previous_measurement) = previous_measurement else {
        return figure_text;
    };
    let previous_spread = &previous_measurement.figures.reply_tokens_per_second;
    if !is_same_machine || !current_spread.is_apart_from(previous_spread) {
        return figure_text;
    }
    if current_spread.median > previous_spread.median {
        format!("{figure_text} ↑")
    } else {
        format!("{figure_text} ↓")
    }
}

/// What a cell holds, read from the measurements themselves.
fn legend(grid_measurements: &[&SpeedMeasurement]) -> String {
    let reply_tokens = grid_measurements
        .iter()
        .map(|measurement| measurement.reply_tokens_requested)
        .max()
        .unwrap_or_default();
    let temperature = grid_measurements
        .first()
        .map_or(0.7, |measurement| measurement.temperature);
    let mut legend_text = format!(
        "Tokens a second writing code: {reply_tokens} tokens at temperature {temperature:.1} after a long prompt of code. ↑ or ↓: moved outside its spread since the previous release."
    );
    if grid_measurements
        .iter()
        .any(|measurement| measurement.macos_file_cache == MacosFileCache::Cold)
    {
        legend_text.push_str(" Under a memory limit the model's files were kept out of macOS's file cache, so a limit shows what a Mac with that much memory does, not one with memory to spare.");
    }
    legend_text
}

#[cfg(test)]
#[path = "speed_at_a_glance_tests.rs"]
mod speed_at_a_glance_tests;
