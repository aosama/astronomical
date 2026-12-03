//! Every check the skill's own files must pass, gathered for `skill-site`:
//! the engine embeds exactly the skill's files, the commands and flags it
//! names exist in the CLI, and its index keeps the Agent Skills rules. All
//! of them read files only, so the Linux contracts lane proves a change to
//! the skill alone and the macOS lanes can skip it (`skill_only` in
//! `classify_scope`).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use super::cli_references::{CLI_HELP_TEXT_FILE, skill_text_problems};
use super::embedded_skill_files::{
    EMBEDDING_SOURCE_FILE, embedded_list_problems, embedded_skill_list,
};
use super::skill_index_rules::index_problems;
use super::{REFERENCES_FOLDER_NAME, SKILL_INDEX_FILE_NAME};

const PROBLEM_PREFIX: &str = "[skill-site]";

/// Every problem the skill has, one line each and prefixed for the log;
/// `skill_files` maps each path inside the skill to its bytes.
pub fn skill_problems(
    repository_root: &Path,
    skill_files: &BTreeMap<String, Vec<u8>>,
) -> Result<Vec<String>, String> {
    let embedding_source_text = read_repository_text(repository_root, EMBEDDING_SOURCE_FILE)?;
    let help_text = read_repository_text(repository_root, CLI_HELP_TEXT_FILE)?;
    let mut skill_file_paths = BTreeSet::new();
    let mut reference_file_names = BTreeSet::new();
    let references_prefix = format!("{REFERENCES_FOLDER_NAME}/");
    let mut problems = Vec::new();
    for (skill_file_path, file_bytes) in skill_files {
        skill_file_paths.insert(skill_file_path.clone());
        if let Some(reference_file_name) = skill_file_path.strip_prefix(&references_prefix) {
            reference_file_names.insert(reference_file_name.to_owned());
        }
        let skill_text = String::from_utf8_lossy(file_bytes);
        for text_problem in skill_text_problems(&skill_text, &help_text) {
            problems.push(format!(
                "{PROBLEM_PREFIX} {skill_file_path}: {text_problem}"
            ));
        }
    }
    let index_text = match skill_files.get(SKILL_INDEX_FILE_NAME) {
        Some(index_bytes) => String::from_utf8_lossy(index_bytes).into_owned(),
        None => String::new(),
    };
    for index_problem in index_problems(&index_text, &reference_file_names) {
        problems.push(format!("{PROBLEM_PREFIX} {index_problem}"));
    }
    let embedded_list = embedded_skill_list(&embedding_source_text);
    for embedding_problem in embedded_list_problems(&embedded_list, &skill_file_paths) {
        problems.push(format!("{PROBLEM_PREFIX} {embedding_problem}"));
    }
    Ok(problems)
}

fn read_repository_text(repository_root: &Path, relative_path: &str) -> Result<String, String> {
    fs::read_to_string(repository_root.join(relative_path))
        .map_err(|read_error| format!("cannot read {relative_path}: {read_error}"))
}
