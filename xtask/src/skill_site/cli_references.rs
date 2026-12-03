//! The skill names commands for agents to run, so every command, subcommand
//! and flag it names must exist in the CLI's help (issue #2397): a renamed or
//! removed flag fails here instead of sending an agent after something the
//! installed release does not have. A check cannot notice a new ability the
//! skill never mentions; the release skills ask for that review.
//!
//! The help is read from the file the CLI compiles in, so this runs on the
//! Linux contracts lane without building the CLI.

use std::collections::{BTreeMap, BTreeSet};

/// The text `astronomical --help` prints, relative to the repository root.
pub const CLI_HELP_TEXT_FILE: &str = "apps/astronomical-cli/src/arguments/help_text.txt";
const COMMAND_PREFIX: &str = "astronomical ";

// Named character tests instead of closures, following the project's rule to
// keep closures to the minimum.
fn is_help_word_separator(character: char) -> bool {
    character.is_whitespace() || character == '|'
}

fn is_help_flag_wrapper(character: char) -> bool {
    "[](),".contains(character)
}

/// A character right before `astronomical ` that makes it part of a path, a
/// link or a longer word rather than a command.
fn is_part_of_a_path_or_word(character: char) -> bool {
    character.is_alphanumeric() || "/.~-".contains(character)
}

fn is_trailing_punctuation(character: char) -> bool {
    ".,:;)".contains(character)
}

fn is_subcommand_character(character: char) -> bool {
    character.is_ascii_lowercase() || character == '-'
}

/// Everything in one skill file that the help does not have, one line each.
#[must_use]
pub fn skill_text_problems(skill_text: &str, help_text: &str) -> Vec<String> {
    let help_vocabulary = HelpVocabulary::from_help_text(help_text);
    let mut skill_text_problems = Vec::new();
    for command_snippet in command_snippets(skill_text) {
        skill_text_problems.extend(help_vocabulary.snippet_problems(&command_snippet));
    }
    skill_text_problems.extend(help_vocabulary.standalone_flag_problems(skill_text));
    skill_text_problems
}

/// The command text after each `astronomical ` the skill writes, up to the end
/// of its code span or line. The product's name in links and paths
/// (`aosama/astronomical`, `astronomical://`, `~/.astronomical`) is not a command.
fn command_snippets(skill_text: &str) -> Vec<String> {
    let mut command_snippets = Vec::new();
    for (match_index, _) in skill_text.match_indices(COMMAND_PREFIX) {
        let preceding_character = skill_text[..match_index].chars().last();
        if preceding_character.is_some_and(is_part_of_a_path_or_word) {
            continue;
        }
        let command_text = &skill_text[match_index + COMMAND_PREFIX.len()..];
        let snippet_end = command_text.find(['`', '\n']).unwrap_or(command_text.len());
        command_snippets.push(command_text[..snippet_end].to_owned());
    }
    command_snippets
}

fn bare_flag(word: &str) -> Option<&str> {
    let flag = word.trim_end_matches(is_trailing_punctuation);
    (flag.starts_with("--") && flag.len() > 2).then_some(flag)
}

fn is_subcommand_word(word: &str) -> bool {
    !word.is_empty() && word.chars().all(is_subcommand_character)
}

/// The verbs and flags the help names.
struct HelpVocabulary {
    /// Each verb's usage lines run together, so a subcommand the skill names
    /// can be looked up in it.
    usage_by_verb: BTreeMap<String, String>,
    known_flags: BTreeSet<String>,
}

impl HelpVocabulary {
    fn from_help_text(help_text: &str) -> Self {
        let mut usage_by_verb: BTreeMap<String, String> = BTreeMap::new();
        for help_line in help_text.lines() {
            let trimmed_line = help_line.trim_start().trim_start_matches("Usage: ");
            let Some(usage) = trimmed_line.strip_prefix(COMMAND_PREFIX) else {
                continue;
            };
            let Some(verb) = usage.split_whitespace().next() else {
                continue;
            };
            if verb.starts_with('-') {
                continue;
            }
            usage_by_verb
                .entry(verb.to_owned())
                .or_default()
                .push_str(&format!(" {usage} "));
        }
        let mut known_flags = BTreeSet::new();
        // The help groups alternatives as `(--string|--int|--double|--boolean)`.
        for help_word in help_text.split(is_help_word_separator) {
            let flag = help_word.trim_matches(is_help_flag_wrapper);
            if flag.starts_with("--") && flag.len() > 2 {
                known_flags.insert(flag.to_owned());
            }
        }
        Self {
            usage_by_verb,
            known_flags,
        }
    }

    /// What in one command snippet the help does not have.
    fn snippet_problems(&self, command_snippet: &str) -> Vec<String> {
        let mut snippet_problems = Vec::new();
        let mut snippet_words = command_snippet.split_whitespace();
        let first_word = snippet_words.next().unwrap_or_default();
        if bare_flag(first_word).is_none() {
            match self.usage_by_verb.get(first_word) {
                None => {
                    snippet_problems.push(format!("unknown command `astronomical {first_word}`"));
                }
                Some(verb_usage) => {
                    if let Some(second_word) = snippet_words.next()
                        && is_subcommand_word(second_word)
                        && !verb_usage.contains(&format!(" {second_word} "))
                        && !verb_usage.contains(&format!("|{second_word} "))
                    {
                        snippet_problems.push(format!(
                            "unknown subcommand `astronomical {first_word} {second_word}`"
                        ));
                    }
                }
            }
        }
        for snippet_word in command_snippet.split_whitespace() {
            if let Some(flag) = bare_flag(snippet_word)
                && !self.known_flags.contains(flag)
            {
                snippet_problems.push(format!(
                    "unknown flag `{flag}` in `astronomical {command_snippet}`"
                ));
            }
        }
        snippet_problems
    }

    /// Flags named on their own in a code span, such as in a list of options.
    fn standalone_flag_problems(&self, skill_text: &str) -> Vec<String> {
        let mut standalone_flag_problems = Vec::new();
        for (span_index, code_span) in skill_text.split('`').enumerate() {
            let is_inside_code_span = span_index % 2 == 1;
            let Some(first_word) = code_span.split_whitespace().next() else {
                continue;
            };
            if is_inside_code_span
                && let Some(flag) = bare_flag(first_word)
                && !self.known_flags.contains(flag)
            {
                standalone_flag_problems.push(format!("unknown flag `{flag}`"));
            }
        }
        standalone_flag_problems
    }
}

#[cfg(test)]
#[path = "cli_references_tests.rs"]
mod cli_references_tests;
