//! `cargo xtask ci-build-summary [--timings-dir PATH] [--archives-dir PATH]`
//!
//! Summarizes Cargo `--timings` critical-path crate compile durations and
//! nextest archive sizes (in binary `GB` of 2^30 bytes and `MiB` of 2^20
//! bytes) to standard output and, when `GITHUB_STEP_SUMMARY` is set, appends
//! the Markdown report to the workflow step summary (issue #3430).

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

const BYTES_PER_MIB: f64 = 1_048_576.0;
const BYTES_PER_GIGABYTE: f64 = 1_073_741_824.0;
const DEFAULT_TIMINGS_DIR: &str = "target/cargo-timings";
const DEFAULT_ARCHIVES_DIR: &str = "target/nextest-archives";
const UNIT_DATA_PREFIX: &str = "const UNIT_DATA = ";
const TOP_CRATE_COUNT: usize = 10;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CrateCompileTiming {
    pub(crate) crate_name: String,
    pub(crate) target_label: String,
    pub(crate) duration_seconds: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ArchiveSizeEntry {
    pub(crate) file_name: String,
    pub(crate) size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BuildSummaryOptions {
    pub(crate) timings_directory: PathBuf,
    pub(crate) archives_directory: PathBuf,
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let options = parse_options(repository_root, arguments)?;
    let crate_timings = read_top_crate_timings(&options.timings_directory, TOP_CRATE_COUNT);
    let archive_sizes = read_archive_sizes(&options.archives_directory);
    let summary_markdown = render_build_summary(&crate_timings, &archive_sizes);
    print!("{summary_markdown}");
    append_github_step_summary(&summary_markdown)
}

pub(crate) fn parse_options(
    repository_root: &Path,
    arguments: &[String],
) -> Result<BuildSummaryOptions, String> {
    let mut timings_directory = repository_root.join(DEFAULT_TIMINGS_DIR);
    let mut archives_directory = repository_root.join(DEFAULT_ARCHIVES_DIR);
    let mut argument_index = 0;
    while argument_index < arguments.len() {
        match arguments[argument_index].as_str() {
            "--timings-dir" => {
                let timings_path = arguments
                    .get(argument_index + 1)
                    .ok_or("--timings-dir requires a path")?;
                timings_directory = PathBuf::from(timings_path);
                argument_index += 2;
            }
            "--archives-dir" => {
                let archives_path = arguments
                    .get(argument_index + 1)
                    .ok_or("--archives-dir requires a path")?;
                archives_directory = PathBuf::from(archives_path);
                argument_index += 2;
            }
            unknown_flag => {
                return Err(format!(
                    "unknown option {unknown_flag}; usage: cargo xtask ci-build-summary [--timings-dir PATH] [--archives-dir PATH]"
                ));
            }
        }
    }
    Ok(BuildSummaryOptions {
        timings_directory,
        archives_directory,
    })
}

/// Parses Cargo's `const UNIT_DATA = [...];` JSON array embedded in
/// `cargo-timing.html`, returning the slowest `limit` compilation units.
pub(crate) fn parse_cargo_timing_html(html_text: &str, limit: usize) -> Vec<CrateCompileTiming> {
    let Some(after_prefix) = html_text.split_once(UNIT_DATA_PREFIX).map(|(_, rest)| rest) else {
        return Vec::new();
    };
    let Some(json_array_text) = after_prefix.split_once(";\n").map(|(array, _)| array) else {
        return Vec::new();
    };
    let Ok(unit_values) = serde_json::from_str::<Vec<serde_json::Value>>(json_array_text) else {
        return Vec::new();
    };
    let mut compile_timings: Vec<CrateCompileTiming> = unit_values
        .iter()
        .filter_map(|unit_value| {
            let crate_name = unit_value.get("name")?.as_str()?.to_owned();
            let target_label = unit_value
                .get("target")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let duration_seconds = unit_value.get("duration")?.as_f64()?;
            (duration_seconds.is_finite() && duration_seconds >= 0.0).then_some(
                CrateCompileTiming {
                    crate_name,
                    target_label,
                    duration_seconds,
                },
            )
        })
        .collect();
    compile_timings.sort_by(|left, right| {
        right
            .duration_seconds
            .total_cmp(&left.duration_seconds)
            .then_with(|| left.crate_name.cmp(&right.crate_name))
    });
    compile_timings.truncate(limit);
    compile_timings
}

fn read_top_crate_timings(timings_directory: &Path, limit: usize) -> Vec<CrateCompileTiming> {
    let timing_html_path = timings_directory.join("cargo-timing.html");
    let Ok(html_text) = std::fs::read_to_string(timing_html_path) else {
        return Vec::new();
    };
    parse_cargo_timing_html(&html_text, limit)
}

pub(crate) fn read_archive_sizes(archives_directory: &Path) -> Vec<ArchiveSizeEntry> {
    let Ok(directory_entries) = std::fs::read_dir(archives_directory) else {
        return Vec::new();
    };
    let mut archive_entries: Vec<ArchiveSizeEntry> = directory_entries
        .filter_map(Result::ok)
        .filter_map(|directory_entry| {
            let file_name = directory_entry.file_name().into_string().ok()?;
            if !file_name.ends_with(".tar.zst") {
                return None;
            }
            let size_bytes = directory_entry.metadata().ok()?.len();
            Some(ArchiveSizeEntry {
                file_name,
                size_bytes,
            })
        })
        .collect();
    archive_entries.sort_by(|left, right| left.file_name.cmp(&right.file_name));
    archive_entries
}

pub(crate) fn render_build_summary(
    crate_timings: &[CrateCompileTiming],
    archive_sizes: &[ArchiveSizeEntry],
) -> String {
    let mut report = String::from("## CI Build Performance Summary\n\n");
    if !archive_sizes.is_empty() {
        let total_archive_bytes: u64 = archive_sizes
            .iter()
            .map(|archive_entry| archive_entry.size_bytes)
            .sum();
        let _ = writeln!(report, "### Nextest Archive Sizes\n");
        let _ = writeln!(report, "| Archive | Size (MiB) | Size (GB, 2^30) |");
        let _ = writeln!(report, "|---|---:|---:|");
        for archive_entry in archive_sizes {
            let _ = writeln!(
                report,
                "| `{}` | {:.2} MiB | {:.3} GB |",
                archive_entry.file_name,
                archive_entry.size_bytes as f64 / BYTES_PER_MIB,
                archive_entry.size_bytes as f64 / BYTES_PER_GIGABYTE
            );
        }
        let _ = writeln!(
            report,
            "| **Total** | **{:.2} MiB** | **{:.3} GB** |\n",
            total_archive_bytes as f64 / BYTES_PER_MIB,
            total_archive_bytes as f64 / BYTES_PER_GIGABYTE
        );
    }
    if !crate_timings.is_empty() {
        let _ = writeln!(
            report,
            "### Slowest Compilation Units (`cargo --timings`)\n"
        );
        let _ = writeln!(report, "| Crate | Target | Duration |");
        let _ = writeln!(report, "|---|---|---:|");
        for timing in crate_timings {
            let target_cell = if timing.target_label.is_empty() {
                "lib"
            } else {
                timing.target_label.as_str()
            };
            let _ = writeln!(
                report,
                "| `{}` | `{}` | {:.2} s |",
                timing.crate_name, target_cell, timing.duration_seconds
            );
        }
        report.push('\n');
    }
    if archive_sizes.is_empty() && crate_timings.is_empty() {
        let _ = writeln!(report, "_No timing reports or nextest archives found._\n");
    }
    report
}

/// Appends `markdown_text` to the file named by `GITHUB_STEP_SUMMARY` when set
/// inside a GitHub Actions runner; no-op outside GitHub Actions.
pub(crate) fn append_github_step_summary(markdown_text: &str) -> Result<(), String> {
    let Ok(step_summary_path) = std::env::var("GITHUB_STEP_SUMMARY") else {
        return Ok(());
    };
    if step_summary_path.is_empty() {
        return Ok(());
    }
    let summary_path = Path::new(&step_summary_path);
    let mut summary_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(summary_path)
        .map_err(|open_error| format!("could not open {}: {open_error}", summary_path.display()))?;
    writeln!(summary_file, "\n{markdown_text}")
        .map_err(|write_error| format!("could not write {}: {write_error}", summary_path.display()))
}
