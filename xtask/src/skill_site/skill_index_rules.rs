//! The rules the skill's index (`SKILL.md`) keeps so agents find and load it:
//! the Agent Skills frontmatter, a description that names what people ask
//! for, a short index, and a link to every reference file and no missing one.

use std::collections::BTreeSet;

const SKILL_NAME: &str = "astronomical";
/// The Agent Skills format caps a description at 1,024 characters, and Zed
/// warns past it.
const MAXIMUM_DESCRIPTION_CHARACTERS: usize = 1024;
/// The index is read whenever the skill is used, so it stays short; detail
/// lives in the reference files, read only when a task needs them.
const MAXIMUM_INDEX_LINES: usize = 150;
/// The declaration's evidence test (issue #2397) showed an agent reaches for
/// the skill only when the description names the abilities a person asks for.
const ABILITIES_THE_DESCRIPTION_NAMES: [&str; 5] = [
    "draw",
    "read text aloud",
    "describe pictures",
    "decision",
    "coding tool",
];
const REFERENCE_LINK_PREFIX: &str = "`references/";

/// Every rule the index breaks, one line each; `reference_file_names` are the
/// names of the files in `references/`.
#[must_use]
pub fn index_problems(index_text: &str, reference_file_names: &BTreeSet<String>) -> Vec<String> {
    let mut index_problems = frontmatter_problems(index_text);
    let index_line_count = index_text.lines().count();
    if index_line_count > MAXIMUM_INDEX_LINES {
        index_problems.push(format!(
            "SKILL.md has {index_line_count} lines, more than {MAXIMUM_INDEX_LINES}; move detail to a reference file"
        ));
    }
    index_problems.extend(reference_link_problems(index_text, reference_file_names));
    index_problems
}

fn frontmatter_problems(index_text: &str) -> Vec<String> {
    let mut frontmatter_problems = Vec::new();
    if frontmatter_value(index_text, "name").as_deref() != Some(SKILL_NAME) {
        frontmatter_problems.push(format!(
            "SKILL.md's frontmatter must name the skill `{SKILL_NAME}`"
        ));
    }
    let description = frontmatter_value(index_text, "description").unwrap_or_default();
    if description.trim().is_empty() {
        frontmatter_problems.push("SKILL.md's frontmatter needs a description".to_owned());
        return frontmatter_problems;
    }
    let description_character_count = description.chars().count();
    if description_character_count > MAXIMUM_DESCRIPTION_CHARACTERS {
        frontmatter_problems.push(format!(
            "SKILL.md's description has {description_character_count} characters, more than {MAXIMUM_DESCRIPTION_CHARACTERS}"
        ));
    }
    for ability in ABILITIES_THE_DESCRIPTION_NAMES {
        if !description.contains(ability) {
            frontmatter_problems.push(format!("SKILL.md's description must mention \"{ability}\""));
        }
    }
    frontmatter_problems
}

fn frontmatter_value(index_text: &str, key: &str) -> Option<String> {
    let frontmatter = index_text.strip_prefix("---\n")?.split("\n---\n").next()?;
    let key_prefix = format!("{key}: ");
    for frontmatter_line in frontmatter.lines() {
        if let Some(value) = frontmatter_line.strip_prefix(&key_prefix) {
            return Some(value.to_owned());
        }
    }
    None
}

fn reference_link_problems(
    index_text: &str,
    reference_file_names: &BTreeSet<String>,
) -> Vec<String> {
    let mut link_problems = Vec::new();
    for reference_file_name in reference_file_names {
        if !index_text.contains(&format!("{REFERENCE_LINK_PREFIX}{reference_file_name}`")) {
            link_problems.push(format!(
                "SKILL.md never points to references/{reference_file_name}"
            ));
        }
    }
    for (match_index, _) in index_text.match_indices(REFERENCE_LINK_PREFIX) {
        let linked_text = &index_text[match_index + REFERENCE_LINK_PREFIX.len()..];
        let Some(link_end) = linked_text.find('`') else {
            link_problems
                .push("SKILL.md has a reference link without its closing backtick".to_owned());
            continue;
        };
        let linked_file_name = &linked_text[..link_end];
        if !reference_file_names.contains(linked_file_name) {
            link_problems.push(format!(
                "SKILL.md points to a missing references/{linked_file_name}"
            ));
        }
    }
    link_problems
}

#[cfg(test)]
#[path = "skill_index_rules_tests.rs"]
mod skill_index_rules_tests;
