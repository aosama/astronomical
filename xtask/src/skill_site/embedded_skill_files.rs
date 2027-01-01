//! The engine's own list of the skill files it compiles in.
//!
//! `apps/daemon-supervisor/src/astronomical_skill.rs` embeds every file of
//! `skill/astronomical` with `include_str!`, listed in `EMBEDDED_SKILL_FILES`
//! with its length. A page added or removed without that list changing fails
//! only when the engine compiles, which happens on the macOS lanes alone.
//! Reading the list from the source here lets the Linux contracts lane prove
//! it, so a change to the skill alone needs no macOS lane (`skill_only` in
//! `classify_scope`).

use std::collections::BTreeSet;

/// The engine's file that embeds the skill, relative to the repository root.
pub const EMBEDDING_SOURCE_FILE: &str = "apps/daemon-supervisor/src/astronomical_skill.rs";
const EMBEDDED_FILE_MACRO: &str = "skill_file!(\"";
const EMBEDDED_LIST_DECLARATION: &str = "EMBEDDED_SKILL_FILES: [(&str, &str); ";

/// The skill paths the engine embeds, and the length its list declares.
#[derive(Debug, PartialEq, Eq)]
pub struct EmbeddedSkillList {
    pub file_paths: BTreeSet<String>,
    pub declared_length: Option<usize>,
}

/// Reads the embedded list from the engine's source text.
#[must_use]
pub fn embedded_skill_list(embedding_source_text: &str) -> EmbeddedSkillList {
    let mut file_paths = BTreeSet::new();
    let mut remaining_text = embedding_source_text;
    while let Some(macro_start) = remaining_text.find(EMBEDDED_FILE_MACRO) {
        let after_macro = &remaining_text[macro_start + EMBEDDED_FILE_MACRO.len()..];
        let Some(path_end) = after_macro.find('"') else {
            break;
        };
        file_paths.insert(after_macro[..path_end].to_owned());
        remaining_text = &after_macro[path_end..];
    }
    EmbeddedSkillList {
        file_paths,
        declared_length: declared_length(embedding_source_text),
    }
}

fn declared_length(embedding_source_text: &str) -> Option<usize> {
    let declaration_start = embedding_source_text.find(EMBEDDED_LIST_DECLARATION)?;
    let after_declaration =
        &embedding_source_text[declaration_start + EMBEDDED_LIST_DECLARATION.len()..];
    let length_end = after_declaration.find(']')?;
    after_declaration[..length_end].trim().parse().ok()
}

/// Every way the engine's list fails to match the skill's files, one line
/// each; empty when they match.
#[must_use]
pub fn embedded_list_problems(
    embedded_list: &EmbeddedSkillList,
    skill_file_paths: &BTreeSet<String>,
) -> Vec<String> {
    let mut problems = Vec::new();
    for missing_path in skill_file_paths.difference(&embedded_list.file_paths) {
        problems.push(format!(
            "the engine does not embed skill/astronomical/{missing_path}: add it to EMBEDDED_SKILL_FILES in {EMBEDDING_SOURCE_FILE}"
        ));
    }
    for extra_path in embedded_list.file_paths.difference(skill_file_paths) {
        problems.push(format!(
            "the engine embeds skill/astronomical/{extra_path}, which is not in the skill: remove it from EMBEDDED_SKILL_FILES in {EMBEDDING_SOURCE_FILE}"
        ));
    }
    if embedded_list.declared_length != Some(embedded_list.file_paths.len()) {
        problems.push(format!(
            "EMBEDDED_SKILL_FILES in {EMBEDDING_SOURCE_FILE} declares a length of {:?} for {} files",
            embedded_list.declared_length,
            embedded_list.file_paths.len()
        ));
    }
    problems
}

#[cfg(test)]
#[path = "embedded_skill_files_tests.rs"]
mod embedded_skill_files_tests;
