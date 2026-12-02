//! `cargo xtask draft-vocabulary --tokenizer FILE --corpus DIRECTORY
//! [--corpus DIRECTORY ...] [--rows N] --output FILE` — ranks a tokenizer's
//! tokens by how often they appear in source code and writes the most
//! frequent N as their token strings.
//!
//! A drafting head that scores only these rows instead of the whole
//! vocabulary reads a fraction of the output head's bytes on every draft
//! step: on Tiel Coder, 32,768 of 248,320 rows took the 8-bit output head
//! from 2.07 to 0.40 ms (`cargo measure-draft-output-head-rows-verdict`),
//! while covering 94 to 99% of held-out code's tokens. The list holds
//! strings, not ids, so the engine maps it through each model's own
//! tokenizer and a model whose tokenizer lacks the strings never uses it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tokenizers::Tokenizer;

const STATUS_PREFIX: &str = "[draft-vocabulary]";
const DEFAULT_ROW_COUNT: usize = 32_768;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);
/// Source files larger than this are generated or vendored, not code a
/// person writes, and would weigh the ranking toward one file.
const MAXIMUM_SOURCE_FILE_BYTES: u64 = 200 * 1024;
const SOURCE_EXTENSIONS: [&str; 16] = [
    "rs", "py", "js", "ts", "tsx", "jsx", "swift", "go", "java", "kt", "c", "h", "cpp", "hpp",
    "cc", "m",
];
/// Folders of build output, dependencies and test fixtures, whose files are
/// not code a person writes.
const SKIPPED_FOLDER_NAMES: [&str; 6] = [
    "target",
    "node_modules",
    ".git",
    "fixtures",
    ".venv",
    "build",
];

/// What to rank and where to write it.
#[derive(Debug, PartialEq, Eq)]
pub struct DraftVocabularyOptions {
    pub tokenizer_path: PathBuf,
    pub corpus_directories: Vec<PathBuf>,
    pub row_count: usize,
    pub output_path: PathBuf,
}

impl DraftVocabularyOptions {
    pub fn parse(arguments: &[String]) -> Result<Self, String> {
        let mut tokenizer_path = None;
        let mut corpus_directories = Vec::new();
        let mut row_count = DEFAULT_ROW_COUNT;
        let mut output_path = None;
        let mut remaining_arguments = arguments.iter();
        while let Some(argument) = remaining_arguments.next() {
            let mut value = || {
                remaining_arguments
                    .next()
                    .cloned()
                    .ok_or_else(|| format!("{argument} needs a value"))
            };
            match argument.as_str() {
                "--tokenizer" => tokenizer_path = Some(PathBuf::from(value()?)),
                "--corpus" => corpus_directories.push(PathBuf::from(value()?)),
                "--output" => output_path = Some(PathBuf::from(value()?)),
                "--rows" => {
                    let row_text = value()?;
                    row_count =
                        row_text
                            .parse()
                            .ok()
                            .filter(|rows| *rows > 0)
                            .ok_or_else(|| {
                                format!("--rows takes a whole number above 0, not {row_text}")
                            })?;
                }
                unknown => return Err(format!("unknown argument {unknown}")),
            }
        }
        if corpus_directories.is_empty() {
            return Err("name at least one --corpus directory".to_owned());
        }
        Ok(Self {
            tokenizer_path: tokenizer_path.ok_or("--tokenizer names the model's tokenizer.json")?,
            corpus_directories,
            row_count,
            output_path: output_path.ok_or("--output names the file to write")?,
        })
    }
}

pub fn run(arguments: &[String]) -> Result<(), String> {
    let options = DraftVocabularyOptions::parse(arguments)?;
    let tokenizer = Tokenizer::from_file(&options.tokenizer_path).map_err(|load_error| {
        format!("{STATUS_PREFIX} status=failed reason=tokenizer {load_error}")
    })?;
    let mut source_files = Vec::new();
    for corpus_directory in &options.corpus_directories {
        collect_source_files(corpus_directory, &mut source_files);
    }
    source_files.sort();
    eprintln!(
        "{STATUS_PREFIX} status=start source_files={}",
        source_files.len()
    );
    let token_counts = count_tokens(&tokenizer, &source_files);
    let ranked_token_ids = ranked_token_ids(&token_counts, options.row_count);
    let ranked_tokens = token_strings(&tokenizer, &ranked_token_ids)?;
    let corpus_token_count: u64 = token_counts.values().sum();
    let covered_token_count: u64 = ranked_token_ids.iter().map(|id| token_counts[id]).sum();
    let document = serde_json::json!({
        "format_version": 1,
        "description": "The most frequent tokens of source code, most frequent first, as the tokenizer spells them. A drafting head scores only these rows.",
        "corpus_token_count": corpus_token_count,
        "ranked_tokens": ranked_tokens,
    });
    let document_text = serde_json::to_string_pretty(&document).map_err(|encode_error| {
        format!("{STATUS_PREFIX} status=failed reason=encode {encode_error}")
    })?;
    std::fs::write(&options.output_path, document_text + "\n").map_err(|write_error| {
        format!("{STATUS_PREFIX} status=failed reason=write {write_error}")
    })?;
    eprintln!(
        "{STATUS_PREFIX} status=success rows={} distinct_tokens={} corpus_tokens={corpus_token_count} corpus_coverage_percent={:.2} output={}",
        ranked_tokens.len(),
        token_counts.len(),
        covered_token_count as f64 * 100.0 / corpus_token_count.max(1) as f64,
        options.output_path.display()
    );
    Ok(())
}

/// Every source file under `directory`, outside build output, dependencies
/// and fixtures, small enough to be written by a person.
pub fn collect_source_files(directory: &Path, source_files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_dir() {
            if !is_skipped_folder(&path) {
                collect_source_files(&path, source_files);
            }
        } else if file_type.is_file() && is_source_file(&path) {
            source_files.push(path);
        }
    }
}

fn is_skipped_folder(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| SKIPPED_FOLDER_NAMES.contains(&name))
}

pub fn is_source_file(path: &Path) -> bool {
    let has_source_extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| SOURCE_EXTENSIONS.contains(&extension));
    has_source_extension
        && std::fs::metadata(path).is_ok_and(|metadata| metadata.len() <= MAXIMUM_SOURCE_FILE_BYTES)
}

/// How often each token appears across `source_files`, reporting progress
/// and time left every five seconds.
fn count_tokens(tokenizer: &Tokenizer, source_files: &[PathBuf]) -> HashMap<u32, u64> {
    let mut token_counts = HashMap::new();
    let started_at = Instant::now();
    let mut last_report_at = Instant::now();
    for (file_index, source_file) in source_files.iter().enumerate() {
        if let Ok(source_text) = std::fs::read_to_string(source_file)
            && let Ok(encoding) = tokenizer.encode(source_text, false)
        {
            for token_id in encoding.get_ids() {
                *token_counts.entry(*token_id).or_insert(0) += 1;
            }
        }
        if last_report_at.elapsed() >= PROGRESS_INTERVAL {
            report_progress(file_index + 1, source_files.len(), started_at.elapsed());
            last_report_at = Instant::now();
        }
    }
    token_counts
}

fn report_progress(done_file_count: usize, total_file_count: usize, elapsed: Duration) {
    let seconds_a_file = elapsed.as_secs_f64() / done_file_count as f64;
    let seconds_left = seconds_a_file * (total_file_count - done_file_count) as f64;
    eprintln!(
        "{STATUS_PREFIX} status=tokenizing files={done_file_count}/{total_file_count} percent={} eta_seconds={seconds_left:.0}",
        done_file_count * 100 / total_file_count.max(1)
    );
}

/// The `row_count` most frequent token ids, most frequent first; a tie goes
/// to the lower id, so the same corpus always gives the same list.
pub fn ranked_token_ids(token_counts: &HashMap<u32, u64>, row_count: usize) -> Vec<u32> {
    let mut counted_tokens: Vec<(u32, u64)> = token_counts
        .iter()
        .map(|(token_id, count)| (*token_id, *count))
        .collect();
    counted_tokens.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
    counted_tokens
        .into_iter()
        .take(row_count)
        .map(|(token_id, _count)| token_id)
        .collect()
}

fn token_strings(tokenizer: &Tokenizer, token_ids: &[u32]) -> Result<Vec<String>, String> {
    token_ids
        .iter()
        .map(|token_id| {
            tokenizer.id_to_token(*token_id).ok_or_else(|| {
                format!("{STATUS_PREFIX} status=failed reason=token {token_id} has no string")
            })
        })
        .collect()
}

#[cfg(test)]
#[path = "draft_vocabulary_tests.rs"]
mod draft_vocabulary_tests;
