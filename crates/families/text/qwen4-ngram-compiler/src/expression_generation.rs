//! Compile-time model-generated expression suites for fact compilation (issue #3599 Option A).
//!
//! `EngramEdit` (§3.1 / Appendix A.2.1) samples the model's own paraphrase distribution instead
//! of supervising and verifying only fixed hand-written templates: every fact also receives K
//! model-generated semantic-equivalent rewrites, split into a supervised subset (fed to the
//! Stage-1/Stage-2 objectives) and a held-out subset (verification only — it measures
//! generalization to paraphrases the optimizer never saw).
//!
//! The rewrite conversation exists strictly at compile time; runtime inference stays zero-hint.
//! Parsing, validation, splitting, and provenance rebuild are pure functions so component tests
//! inject canned generation output without a GPU.

use ngram_database_contract::{
    ExpressionSuiteProvenance, GeneratedExpressionRecord, PhrasingSuiteRole,
};
use qwen4_ngram_store::tokenizer::{Qwen4ChatMessage, Qwen4ChatRole};

use crate::target_rows::CompilableFactInput;

/// One validated model-generated question expression, ready to become a phrasing spec.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedExpression {
    pub question_text: String,
    pub role: PhrasingSuiteRole,
    /// Position of the target fact within the phrase group (`CompilableFactInput` order).
    pub source_fact_index: usize,
}

/// System instruction for the compile-time rewrite conversation.
const EXPRESSION_GENERATION_SYSTEM: &str =
    "You rewrite user questions. Follow the user's formatting instructions exactly.";

/// Accepted rewrite word-count bounds: below the minimum a line is a fragment, above the maximum
/// a line is an explanation rather than a question rewrite.
const MIN_EXPRESSION_WORDS: usize = 3;
const MAX_EXPRESSION_WORDS: usize = 40;

/// Builds the compile-time-only rewrite conversation for one fact (`EngramEdit` §3.1 expression
/// generation). The conversation never reaches the runtime inference path: it exists solely to
/// sample the model's own paraphrase distribution around the subject, encouraging varied wording
/// immediately before the subject while forbidding answer leakage.
#[must_use]
pub fn build_expression_generation_messages(
    fact: &CompilableFactInput,
    seed_question: &str,
    requested_count: usize,
) -> Vec<Qwen4ChatMessage> {
    let subject = fact.trigger_phrase.trim();
    let relation_guidance = fact
        .relation
        .as_deref()
        .map(str::trim)
        .filter(|relation| !relation.is_empty())
        .map(|relation| {
            format!(
                " Keep the attribute \"{relation}\" intact and ask for its specific factual value \
(never ask for a definition, meaning, or purpose)."
            )
        })
        .unwrap_or_default();
    let instruction = format!(
        "Rewrite the question below in {requested_count} different ways that keep the exact same \
meaning. Keep the subject \"{subject}\" intact and vary the wording around \
it.{relation_guidance} Output exactly {requested_count} lines — one rewrite per line, no \
numbering, no quotes, no explanations. Never reveal, repeat, or include any answer or \
value.\n\nQuestion: {seed_question}"
    );
    vec![
        Qwen4ChatMessage {
            role: Qwen4ChatRole::System,
            content: EXPRESSION_GENERATION_SYSTEM.to_owned(),
        },
        Qwen4ChatMessage {
            role: Qwen4ChatRole::User,
            content: instruction,
        },
    ]
}

/// Parses raw model rewrite output into a validated supervised/held-out expression suite.
///
/// Deterministic and GPU-free: strips common list decorations, validates each candidate against
/// the target fact (subject presence, answer leakage, word-count bounds, deduplication against
/// `excluded_questions` templates and previously accepted expressions), caps at
/// `requested_count`, and assigns the first `supervised_count` accepted expressions
/// `GeneratedSupervised` and the remainder `GeneratedHeldOut`.
#[must_use]
pub fn parse_generated_expressions(
    raw_output: &str,
    fact: &CompilableFactInput,
    source_fact_index: usize,
    excluded_questions: &[String],
    requested_count: usize,
    supervised_count: usize,
) -> Vec<GeneratedExpression> {
    let excluded_normalized: Vec<String> = excluded_questions
        .iter()
        .map(|question| normalized_words(question))
        .collect();
    let supervised_cap = supervised_count.min(requested_count);
    let mut accepted: Vec<GeneratedExpression> = Vec::new();
    for line in raw_output.lines() {
        if accepted.len() >= requested_count {
            break;
        }
        let Some(candidate) = strip_line_decorations(line) else {
            continue;
        };
        if !is_valid_expression(candidate, fact, &excluded_normalized, &accepted) {
            continue;
        }
        let role = if accepted.len() < supervised_cap {
            PhrasingSuiteRole::GeneratedSupervised
        } else {
            PhrasingSuiteRole::GeneratedHeldOut
        };
        accepted.push(GeneratedExpression {
            question_text: candidate.to_owned(),
            role,
            source_fact_index,
        });
    }
    accepted
}

/// Rebuilds a deterministic generated-expression suite from catalog provenance records so
/// background refinement verifies and repairs exactly the expressions the original compile
/// verified — no fresh generation, no drift. A recorded expression whose subject no longer
/// appears in its fact is skipped defensively (the fact changed out of band).
#[must_use]
pub fn expression_suite_from_provenance(
    group_inputs: &[CompilableFactInput],
    provenances: &[Option<ExpressionSuiteProvenance>],
) -> Vec<GeneratedExpression> {
    let mut suite = Vec::new();
    for (fact_index, (fact, provenance)) in group_inputs.iter().zip(provenances.iter()).enumerate()
    {
        let Some(provenance) = provenance else {
            continue;
        };
        let normalized_subject = normalized_words(&fact.trigger_phrase);
        for record in &provenance.generated_expressions {
            if record.question.trim().is_empty() {
                continue;
            }
            if !normalized_subject.is_empty()
                && !normalized_words(&record.question).contains(&normalized_subject)
            {
                continue;
            }
            suite.push(GeneratedExpression {
                question_text: record.question.clone(),
                role: record.role,
                source_fact_index: fact_index,
            });
        }
    }
    suite
}

/// Builds the `ExpressionSuiteProvenance` recorded for one fact at commit time.
#[must_use]
pub fn build_expression_suite_provenance(
    fact_expressions: &[GeneratedExpression],
    requested_expressions_per_fact: usize,
    max_new_tokens: usize,
) -> Option<ExpressionSuiteProvenance> {
    let generated_expressions: Vec<GeneratedExpressionRecord> = fact_expressions
        .iter()
        .map(|expression| GeneratedExpressionRecord {
            question: expression.question_text.clone(),
            role: expression.role,
        })
        .collect();
    if generated_expressions.is_empty() {
        return None;
    }
    Some(ExpressionSuiteProvenance {
        suite_version: ngram_database_contract::EXPRESSION_SUITE_VERSION.to_owned(),
        requested_expressions_per_fact,
        max_new_tokens,
        generated_expressions,
    })
}

fn is_valid_expression(
    candidate: &str,
    fact: &CompilableFactInput,
    excluded_normalized: &[String],
    already_accepted: &[GeneratedExpression],
) -> bool {
    let word_count = candidate.split_whitespace().count();
    if !(MIN_EXPRESSION_WORDS..=MAX_EXPRESSION_WORDS).contains(&word_count) {
        return false;
    }
    // The subject must appear or the entity-anchored N-gram rows never fire for this expression.
    let normalized_candidate = normalized_words(candidate);
    let normalized_subject = normalized_words(&fact.trigger_phrase);
    if !normalized_subject.is_empty() && !normalized_candidate.contains(&normalized_subject) {
        return false;
    }
    // Answer leakage would make verification trivial: the model could echo the answer instead of
    // recalling the fact.
    if reply_leaks_answer(&normalized_candidate, &fact.answer_value) {
        return false;
    }
    // Template collisions or duplicate rewrites add no new supervision or generalization signal.
    if excluded_normalized.contains(&normalized_candidate) {
        return false;
    }
    !already_accepted
        .iter()
        .any(|expression| normalized_words(&expression.question_text) == normalized_candidate)
}

/// Detects whether a candidate question leaks its fact's answer value.
///
/// Uses word-boundary token-run matching so generic short answers (`"AI"`, `"5"`) do not reject
/// every expression containing those letters inside longer words, plus substring matching for
/// sufficiently specific single-token answers (`"0.33.0"`, inflected `"Aurelia's"`). Multi-token
/// answers require the full run: a question containing only part of a multi-word answer still
/// forces the model to recall the complete value, so it is not a trivial pass.
fn reply_leaks_answer(normalized_candidate: &str, answer_value: &str) -> bool {
    let normalized_answer = normalized_words(answer_value);
    let answer_tokens: Vec<&str> = normalized_answer.split_whitespace().collect();
    if answer_tokens.is_empty() {
        return false;
    }
    let candidate_tokens: Vec<&str> = normalized_candidate.split_whitespace().collect();
    if contains_token_run(&candidate_tokens, &answer_tokens) {
        return true;
    }
    answer_tokens.len() == 1
        && answer_tokens[0].chars().count() >= 4
        && normalized_candidate.contains(answer_tokens[0])
}

fn contains_token_run(candidate_tokens: &[&str], answer_tokens: &[&str]) -> bool {
    candidate_tokens.windows(answer_tokens.len()).any(|window| {
        window
            .iter()
            .zip(answer_tokens)
            .all(|(candidate_word, answer_word)| {
                token_core(candidate_word) == token_core(answer_word)
            })
    })
}

/// Trims sentence punctuation from a word's edges so trailing `?`/`.` on a question token does
/// not defeat answer token-run matching (`"2027?"` must still match the answer token `"2027"`).
fn token_core(word: &str) -> &str {
    word.trim_matches(|c: char| {
        matches!(
            c,
            '.' | ',' | '!' | '?' | ':' | ';' | '"' | '\'' | '(' | ')' | '[' | ']'
        )
    })
}

/// Strips common list decorations models emit despite instructions (`"1."`, `"2)"`, `"- "`,
/// `"* "`, `"• "`, surrounding quotes) and returns `None` for empty lines.
fn strip_line_decorations(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_numbering = strip_leading_numbering(trimmed);
    let without_bullets = without_numbering
        .trim_start_matches(['-', '*', '•'])
        .trim_start();
    let without_quotes = without_bullets
        .trim_start_matches(['"', '\''])
        .trim_end_matches(['"', '\''])
        .trim();
    if without_quotes.is_empty() {
        None
    } else {
        Some(without_quotes)
    }
}

/// Strips a leading `"N."` / `"N)"` list marker while protecting decimals (`"3.5 is ..."` keeps
/// its digits because a digit follows the marker).
fn strip_leading_numbering(line: &str) -> &str {
    let digit_count = line.chars().take_while(|c| c.is_ascii_digit()).count();
    if digit_count == 0 {
        return line;
    }
    let rest = &line[digit_count..];
    let has_marker = rest.starts_with('.') || rest.starts_with(')');
    if !has_marker {
        return line;
    }
    let after_marker = &rest[1..];
    if after_marker.starts_with(|c: char| c.is_ascii_digit()) {
        return line;
    }
    after_marker.trim_start()
}

/// Normalizes text the same way contract verification does (commas to spaces, collapsed
/// whitespace, lowercased) so dedup and subject/answer checks compare on equal footing.
fn normalized_words(text: &str) -> String {
    text.replace(',', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rust_nightly_fact() -> CompilableFactInput {
        CompilableFactInput {
            trigger_phrase: "Rust".to_owned(),
            relation: Some("nightly version".to_owned()),
            answer_value: "1.103.0 as of 18 March, 2027".to_owned(),
        }
    }

    fn aurelia_fact() -> CompilableFactInput {
        CompilableFactInput {
            trigger_phrase: "Valdoria".to_owned(),
            relation: Some("capital".to_owned()),
            answer_value: "Aurelia".to_owned(),
        }
    }

    #[test]
    fn should_accept_plain_and_decorated_rewrite_lines_and_split_roles() {
        let raw = "Could you tell me the Rust nightly version?\n\
                  2) What is Rust's nightly version currently?\n\
                  - Kindly share the current Rust nightly number.\n\
                  I'd like to know the latest Rust nightly release.\n\
                  What number is the Rust nightly at right now?\n\
                  Please state Rust's nightly version for me.";
        let accepted = parse_generated_expressions(raw, &rust_nightly_fact(), 0, &[], 6, 3);
        assert_eq!(accepted.len(), 6);
        assert!(
            accepted[..3]
                .iter()
                .all(|e| e.role == PhrasingSuiteRole::GeneratedSupervised)
        );
        assert!(
            accepted[3..]
                .iter()
                .all(|e| e.role == PhrasingSuiteRole::GeneratedHeldOut)
        );
        assert!(accepted.iter().all(|e| e.source_fact_index == 0));
        assert!(!accepted[0].question_text.starts_with("2)"));
    }

    #[test]
    fn should_reject_expressions_leaking_the_answer_value() {
        let leaking = "What is the Rust nightly version 1.103.0 as of 18 March 2027?";
        let accepted = parse_generated_expressions(leaking, &rust_nightly_fact(), 0, &[], 6, 3);
        assert!(accepted.is_empty());

        let short_answer_leak = "Is Valdoria's capital Aurelia?";
        let accepted_short =
            parse_generated_expressions(short_answer_leak, &aurelia_fact(), 0, &[], 6, 3);
        assert!(accepted_short.is_empty());

        let numeric_leak = "What is the latest MLX version, is it 0.33.0?";
        let numeric_fact = CompilableFactInput {
            trigger_phrase: "MLX".to_owned(),
            relation: Some("latest version".to_owned()),
            answer_value: "0.33.0".to_owned(),
        };
        let accepted_numeric =
            parse_generated_expressions(numeric_leak, &numeric_fact, 0, &[], 6, 3);
        assert!(accepted_numeric.is_empty());
    }

    #[test]
    fn should_not_reject_generic_short_answer_substrings_inside_longer_words() {
        // Answer "AI" must not reject a rewrite containing "said"/"maintain"; only the exact
        // word "AI" leaks.
        let fact = CompilableFactInput {
            trigger_phrase: "Rust".to_owned(),
            relation: None,
            answer_value: "AI".to_owned(),
        };
        let raw = "Explain what Rust maintainers said about safety.";
        let accepted = parse_generated_expressions(raw, &fact, 0, &[], 6, 3);
        assert_eq!(accepted.len(), 1);
        let leaking = "Is Rust used for AI workloads today?";
        let accepted_leak = parse_generated_expressions(leaking, &fact, 0, &[], 6, 3);
        assert!(accepted_leak.is_empty());
    }

    #[test]
    fn should_reject_expressions_missing_the_trigger_phrase() {
        let raw = "Could you tell me the nightly version?\nWhat is the current nightly number?";
        let accepted = parse_generated_expressions(raw, &rust_nightly_fact(), 0, &[], 6, 3);
        assert!(accepted.is_empty());
    }

    #[test]
    fn should_reject_duplicates_and_template_collisions() {
        let templates = vec!["What is the nightly version of Rust?".to_owned()];
        let raw = "What is the nightly version of Rust?\n\
                  could you tell me the Rust nightly version?\n\
                  COULD YOU TELL ME THE RUST NIGHTLY VERSION?";
        let accepted = parse_generated_expressions(raw, &rust_nightly_fact(), 0, &templates, 6, 3);
        assert_eq!(accepted.len(), 1);
        assert_eq!(
            accepted[0].question_text,
            "could you tell me the Rust nightly version?"
        );
    }

    #[test]
    fn should_reject_lines_outside_the_word_count_bounds() {
        let fact = rust_nightly_fact();
        let too_short = "Rust nightly?";
        let accepted_short = parse_generated_expressions(too_short, &fact, 0, &[], 6, 3);
        assert!(accepted_short.is_empty());
        let min_ok = "What is Rust";
        assert_eq!(min_ok.split_whitespace().count(), 3);
        assert_eq!(
            parse_generated_expressions(min_ok, &fact, 0, &[], 6, 3).len(),
            1
        );
        let max_words = format!(
            "What is the Rust nightly version {}",
            "now ".repeat(34).trim_end()
        );
        assert_eq!(max_words.split_whitespace().count(), 40);
        assert_eq!(
            parse_generated_expressions(&max_words, &fact, 0, &[], 6, 3).len(),
            1
        );
        let too_long = format!(
            "What is the Rust nightly version {}",
            "now ".repeat(35).trim_end()
        );
        assert_eq!(too_long.split_whitespace().count(), 41);
        assert!(parse_generated_expressions(&too_long, &fact, 0, &[], 6, 3).is_empty());
    }

    #[test]
    fn should_cap_accepted_expressions_at_the_requested_count() {
        let raw = (0..10)
            .map(|index| format!("Could you share the Rust nightly number {index}?"))
            .collect::<Vec<_>>()
            .join("\n");
        let accepted = parse_generated_expressions(&raw, &rust_nightly_fact(), 0, &[], 4, 2);
        assert_eq!(accepted.len(), 4);
        assert_eq!(
            accepted
                .iter()
                .filter(|e| e.role == PhrasingSuiteRole::GeneratedSupervised)
                .count(),
            2
        );
    }

    #[test]
    fn should_make_all_valid_expressions_supervised_when_fewer_than_the_supervised_count() {
        let raw = "Could you tell me the Rust nightly version?\nWhat is Rust's nightly version?";
        let accepted = parse_generated_expressions(raw, &rust_nightly_fact(), 0, &[], 6, 3);
        assert_eq!(accepted.len(), 2);
        assert!(
            accepted
                .iter()
                .all(|e| e.role == PhrasingSuiteRole::GeneratedSupervised)
        );
    }

    #[test]
    fn should_return_an_empty_suite_for_garbage_or_empty_output() {
        let fact = rust_nightly_fact();
        assert!(parse_generated_expressions("", &fact, 0, &[], 6, 3).is_empty());
        assert!(
            parse_generated_expressions("I cannot help with that.", &fact, 0, &[], 6, 3).is_empty()
        );
        assert!(parse_generated_expressions("\n\n   \n- \"\"\n", &fact, 0, &[], 6, 3).is_empty());
    }

    #[test]
    fn should_strip_list_markers_but_protect_decimals() {
        assert_eq!(strip_leading_numbering("1. What is Rust?"), "What is Rust?");
        assert_eq!(
            strip_leading_numbering("12) Tell me about Rust."),
            "Tell me about Rust."
        );
        assert_eq!(
            strip_leading_numbering("3.5 is a decimal"),
            "3.5 is a decimal"
        );
        assert_eq!(strip_leading_numbering("no marker here"), "no marker here");
        assert_eq!(strip_leading_numbering("5 ways to ask"), "5 ways to ask");
    }

    #[test]
    fn should_not_mangle_decimals_when_stripping_list_numbering() {
        let fact = CompilableFactInput {
            trigger_phrase: "MLX".to_owned(),
            relation: Some("latest version".to_owned()),
            answer_value: "0.33.0".to_owned(),
        };
        // The decimal line lacks the subject and is rejected; the numbered line is stripped of
        // its "1." marker and accepted — proving markers strip without eating decimals.
        let raw = "3.5 is not a question rewrite at all.\n\
                  1. What is the latest MLX version?";
        let accepted = parse_generated_expressions(raw, &fact, 0, &[], 6, 3);
        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].question_text, "What is the latest MLX version?");
    }

    #[test]
    fn should_rebuild_the_suite_deterministically_from_provenance() {
        let group = vec![rust_nightly_fact(), aurelia_fact()];
        let suite = [
            GeneratedExpression {
                question_text: "Could you share the Rust nightly number?".to_owned(),
                role: PhrasingSuiteRole::GeneratedSupervised,
                source_fact_index: 0,
            },
            GeneratedExpression {
                question_text: "What is Rust's nightly version?".to_owned(),
                role: PhrasingSuiteRole::GeneratedHeldOut,
                source_fact_index: 0,
            },
            GeneratedExpression {
                question_text: "What is Valdoria's capital city?".to_owned(),
                role: PhrasingSuiteRole::GeneratedHeldOut,
                source_fact_index: 1,
            },
        ];
        let provenance = build_expression_suite_provenance(&suite[0..2], 6, 96);
        let stale = Some(ExpressionSuiteProvenance {
            suite_version: "expression-suite-v1".to_owned(),
            requested_expressions_per_fact: 6,
            max_new_tokens: 96,
            generated_expressions: vec![GeneratedExpressionRecord {
                question: "What is the capital of Narnia?".to_owned(),
                role: PhrasingSuiteRole::GeneratedHeldOut,
            }],
        });
        let rebuilt = expression_suite_from_provenance(&group, &[provenance, stale]);
        assert_eq!(rebuilt, vec![suite[0].clone(), suite[1].clone()]);
        let rebuilt_no_provenance = expression_suite_from_provenance(&group, &[None, None]);
        assert!(rebuilt_no_provenance.is_empty());
    }

    #[test]
    fn should_guide_structured_attribute_rewrites_toward_factual_values_not_definitions() {
        let structured_messages = build_expression_generation_messages(
            &rust_nightly_fact(),
            "What is the nightly version of Rust?",
            6,
        );
        let structured_prompt = &structured_messages[1].content;
        assert!(structured_prompt.contains("Keep the attribute \"nightly version\" intact"));
        assert!(structured_prompt.contains("never ask for a definition, meaning, or purpose"));

        let freeform_fact = CompilableFactInput {
            trigger_phrase: "Kervaire invariant problem".to_owned(),
            relation: None,
            answer_value: "solved in dimension 126".to_owned(),
        };
        let freeform_messages = build_expression_generation_messages(
            &freeform_fact,
            "What do you know about Kervaire invariant problem?",
            6,
        );
        assert!(!freeform_messages[1].content.contains("Keep the attribute"));
    }

    #[test]
    fn should_build_a_versioned_provenance_record_only_when_expressions_exist() {
        assert!(build_expression_suite_provenance(&[], 6, 96).is_none());
        let suite = vec![GeneratedExpression {
            question_text: "Could you share the Rust nightly number?".to_owned(),
            role: PhrasingSuiteRole::GeneratedSupervised,
            source_fact_index: 0,
        }];
        let provenance = build_expression_suite_provenance(&suite, 6, 96).expect("provenance");
        assert_eq!(
            provenance.suite_version,
            ngram_database_contract::EXPRESSION_SUITE_VERSION
        );
        assert_eq!(provenance.requested_expressions_per_fact, 6);
        assert_eq!(provenance.max_new_tokens, 96);
        assert_eq!(provenance.generated_expressions.len(), 1);
    }
}
