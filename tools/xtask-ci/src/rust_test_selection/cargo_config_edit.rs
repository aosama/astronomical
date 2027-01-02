//! Whether an edit to `.cargo/config.toml` can change what a lane compiles
//! or runs.
//!
//! The file is 1,400 lines of command aliases and their explanations around
//! a few build settings, and a third of the commits on the default branch
//! touch it, most of them to add or document an alias for one test. Every
//! such edit selected every test: three of ten pull request runs measured on
//! 2026-11-30 ran the whole workspace for this file alone. A comment cannot
//! change a build. An alias can only when something runs it: a workflow, an
//! action, xtask (which resolves lane aliases by name) or another alias.
//! Anything this cannot read as `name = value` counts as reaching a lane,
//! which only costs the full run the edit would have had.

use std::collections::{BTreeMap, BTreeSet};

const ALIAS_TABLE_HEADER: &str = "[alias]";

/// A configuration split into what the build reads and what names a command.
struct CargoConfigParts {
    build_setting_lines: Vec<String>,
    alias_values_by_name: BTreeMap<String, String>,
}

/// None when a line of the alias table is not `name = value`: an alias
/// written over several lines is not one this reader can compare.
fn cargo_config_parts(config_text: &str) -> Option<CargoConfigParts> {
    let mut config_parts = CargoConfigParts {
        build_setting_lines: Vec::new(),
        alias_values_by_name: BTreeMap::new(),
    };
    let mut is_in_alias_table = false;
    for config_line in config_text.lines() {
        let trimmed_line = config_line.trim();
        if trimmed_line.is_empty() || trimmed_line.starts_with('#') {
            continue;
        }
        if trimmed_line.starts_with('[') {
            is_in_alias_table = trimmed_line == ALIAS_TABLE_HEADER;
            if !is_in_alias_table {
                config_parts
                    .build_setting_lines
                    .push(trimmed_line.to_owned());
            }
            continue;
        }
        if !is_in_alias_table {
            config_parts
                .build_setting_lines
                .push(trimmed_line.to_owned());
            continue;
        }
        let (alias_name, alias_value) = trimmed_line.split_once('=')?;
        let alias_name = alias_name.trim();
        if alias_name.is_empty() || !alias_name.chars().all(is_alias_name_character) {
            return None;
        }
        config_parts
            .alias_values_by_name
            .insert(alias_name.to_owned(), alias_value.trim().to_owned());
    }
    Some(config_parts)
}

fn is_alias_name_character(character: char) -> bool {
    character.is_ascii_alphanumeric() || character == '-' || character == '_'
}

/// The aliases added, removed or given another value.
fn changed_alias_names(
    base_alias_values: &BTreeMap<String, String>,
    head_alias_values: &BTreeMap<String, String>,
) -> BTreeSet<String> {
    let mut changed_names = BTreeSet::new();
    for (alias_name, base_value) in base_alias_values {
        if head_alias_values.get(alias_name) != Some(base_value) {
            changed_names.insert(alias_name.clone());
        }
    }
    for alias_name in head_alias_values.keys() {
        if !base_alias_values.contains_key(alias_name) {
            changed_names.insert(alias_name.clone());
        }
    }
    changed_names
}

/// Whether `text` holds `alias_name` as a whole word: `test-unit` is not
/// named by `test-unit-journeys`.
pub(crate) fn names_alias(text: &str, alias_name: &str) -> bool {
    if alias_name.is_empty() {
        // Nothing to look for; answering "named" keeps the edit a full run.
        return true;
    }
    let mut search_start = 0;
    while let Some(found_offset) = text[search_start..].find(alias_name) {
        let name_start = search_start + found_offset;
        let name_end = name_start + alias_name.len();
        let is_bounded_before = !text[..name_start]
            .chars()
            .next_back()
            .is_some_and(is_alias_name_character);
        let is_bounded_after = !text[name_end..]
            .chars()
            .next()
            .is_some_and(is_alias_name_character);
        if is_bounded_before && is_bounded_after {
            return true;
        }
        search_start = name_end;
    }
    false
}

fn is_run_by_another_alias(alias_name: &str, head_alias_values: &BTreeMap<String, String>) -> bool {
    for (other_alias_name, other_alias_value) in head_alias_values {
        if other_alias_name != alias_name && names_alias(other_alias_value, alias_name) {
            return true;
        }
    }
    false
}

/// Whether the edit from `base_config_text` to `head_config_text` can change
/// a lane. `lane_texts` are the workflows, the actions and xtask's sources:
/// everything that can run an alias by name.
pub(crate) fn cargo_config_edit_reaches_a_lane(
    base_config_text: &str,
    head_config_text: &str,
    lane_texts: &[String],
) -> bool {
    let (Some(base_parts), Some(head_parts)) = (
        cargo_config_parts(base_config_text),
        cargo_config_parts(head_config_text),
    ) else {
        return true;
    };
    if base_parts.build_setting_lines != head_parts.build_setting_lines {
        return true;
    }
    let changed_names = changed_alias_names(
        &base_parts.alias_values_by_name,
        &head_parts.alias_values_by_name,
    );
    for changed_name in &changed_names {
        if is_run_by_another_alias(changed_name, &head_parts.alias_values_by_name) {
            return true;
        }
        for lane_text in lane_texts {
            if names_alias(lane_text, changed_name) {
                return true;
            }
        }
    }
    false
}
