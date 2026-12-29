//! Two-tier factual verification matcher for zero-hint N-gram recall (`#3637` Recommendation 4).
//!
//! Tier 1 preserves fast normalized contiguous-substring matching (and remains the sole matcher
//! whenever an expected value contains symbolic math/code operators). Tier 2 handles natural
//! active/passive reorderings, cardinal number words (`four` <-> `4`), trailing decimal zeros
//! (`0.50` <-> `0.5`), hyphenation, and light morphological inflections while enforcing strict
//! 100% gates on numeric tokens, negation polarity, and capitalized proper-noun anchors.

use std::collections::BTreeSet;

const GRAMMATICAL_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from", "in", "into",
    "is", "it", "its", "of", "on", "or", "that", "the", "through", "to", "via", "was", "were",
    "which", "with",
];

const NEGATION_WORDS: &[&str] = &["neither", "never", "no", "none", "nor", "not", "without"];

const REFUTATION_PHRASES: &[&str] = &[
    "cannot identify",
    "do not know",
    "don't know",
    "is incorrect",
    "no information",
    "not enough context",
];

#[derive(Clone, Debug)]
struct AnnotatedToken {
    canonical: String,
    is_numeric: bool,
    is_negation: bool,
    is_proper_anchor: bool,
    is_stopword: bool,
}

/// Checks whether a live greedy model reply satisfies `required_answer_value` via exact normalized
/// substring matching (Tier 1) or anchor-guarded content-stem entailment (Tier 2).
#[must_use]
pub fn does_reply_satisfy_fact(reply_text: &str, required_answer_value: &str) -> bool {
    let normalized_reply = normalize_exact_substring_text(reply_text);
    let normalized_expected = normalize_exact_substring_text(required_answer_value);
    if normalized_expected.is_empty() {
        return false;
    }
    if has_unsolicited_refutation(reply_text, required_answer_value) {
        return false;
    }
    if normalized_reply.contains(&normalized_expected) {
        return true;
    }
    if contains_symbolic_operator(&normalized_expected) {
        return false;
    }
    does_reply_entail_fact_anchors(reply_text, required_answer_value)
}

/// Checks whether `reply_text` satisfies every value in `required_answer_values`.
#[must_use]
pub fn does_reply_satisfy_all_facts(reply_text: &str, required_answer_values: &[String]) -> bool {
    !required_answer_values.is_empty()
        && required_answer_values
            .iter()
            .all(|required_value| does_reply_satisfy_fact(reply_text, required_value))
}

/// Extracts the visible assistant reply strictly following a closing `</think>` tag when generation
/// opened inside a thinking channel; returns `None` if `</think>` was never closed.
#[must_use]
pub fn extract_post_thinking_visible_reply(raw_reply_text: &str) -> Option<&str> {
    raw_reply_text
        .split_once("</think>")
        .map(|(_, visible_tail)| visible_tail.trim())
        .filter(|visible_tail| !visible_tail.is_empty())
}

fn normalize_exact_substring_text(raw_text: &str) -> String {
    raw_text
        .replace(',', " ")
        .split_whitespace()
        .filter_map(|word| {
            if word == "*" {
                return Some("*".to_owned());
            }
            let cleaned: String = word.chars().filter(|&ch| ch != '*' && ch != '`').collect();
            (!cleaned.is_empty()).then_some(cleaned)
        })
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn contains_symbolic_operator(normalized_expected: &str) -> bool {
    normalized_expected
        .split_whitespace()
        .any(|token| matches!(token, "*" | "+" | "=" | "<" | ">" | "^" | "%"))
}

fn does_reply_entail_fact_anchors(reply_text: &str, required_answer_value: &str) -> bool {
    if has_unsolicited_refutation(reply_text, required_answer_value) {
        return false;
    }
    let has_calling_context =
        contains_calling_context(reply_text) && contains_calling_context(required_answer_value);
    let expected_tokens = tokenize_with_annotations(required_answer_value, has_calling_context);
    if expected_tokens.is_empty() {
        return false;
    }
    let reply_tokens = tokenize_with_annotations(reply_text, has_calling_context);
    let reply_stems: BTreeSet<&str> = reply_tokens
        .iter()
        .map(|tok| tok.canonical.as_str())
        .collect();
    if !all_mandatory_anchors_present(&expected_tokens, &reply_stems) {
        return false;
    }
    let content_stems: Vec<&str> = collect_unique_content_stems(&expected_tokens);
    if content_stems.is_empty() {
        return false;
    }
    let matched_count = content_stems
        .iter()
        .filter(|&&stem| reply_stems.contains(stem))
        .count();
    if content_stems.len() <= 3 {
        matched_count == content_stems.len()
    } else {
        matched_count + 1 >= content_stems.len()
    }
}

fn has_unsolicited_refutation(reply_text: &str, expected_text: &str) -> bool {
    let reply_lower = reply_text.to_ascii_lowercase();
    let expected_lower = expected_text.to_ascii_lowercase();
    REFUTATION_PHRASES
        .iter()
        .any(|phrase| reply_lower.contains(phrase) && !expected_lower.contains(phrase))
}

fn contains_calling_context(raw_text: &str) -> bool {
    let lower = raw_text.to_ascii_lowercase();
    lower.contains("calling") || lower.contains("call")
}

fn all_mandatory_anchors_present(
    expected_tokens: &[AnnotatedToken],
    reply_stems: &BTreeSet<&str>,
) -> bool {
    for token in expected_tokens {
        let is_mandatory =
            token.is_numeric || token.is_negation || (token.is_proper_anchor && !token.is_stopword);
        if is_mandatory && !reply_stems.contains(token.canonical.as_str()) {
            return false;
        }
    }
    true
}

fn collect_unique_content_stems(tokens: &[AnnotatedToken]) -> Vec<&str> {
    let mut unique = Vec::new();
    for token in tokens {
        if !token.is_stopword && !unique.contains(&token.canonical.as_str()) {
            unique.push(token.canonical.as_str());
        }
    }
    unique
}

fn tokenize_with_annotations(raw_text: &str, unify_tool_and_function: bool) -> Vec<AnnotatedToken> {
    let raw_pieces: Vec<&str> = raw_text
        .split(|ch: char| {
            ch.is_whitespace()
                || matches!(
                    ch,
                    ',' | ';'
                        | ':'
                        | '('
                        | ')'
                        | '['
                        | ']'
                        | '"'
                        | '`'
                        | '*'
                        | '/'
                        | '|'
                        | '—'
                        | '–'
                )
        })
        .filter(|piece| !piece.is_empty())
        .collect();
    let mut tokens = Vec::new();
    for (piece_idx, raw_piece) in raw_pieces.iter().enumerate() {
        append_piece_subtokens(
            raw_piece,
            piece_idx,
            raw_pieces.len(),
            unify_tool_and_function,
            &mut tokens,
        );
    }
    tokens
}

fn append_piece_subtokens(
    raw_piece: &str,
    piece_idx: usize,
    total_pieces: usize,
    unify_tool_and_function: bool,
    destination: &mut Vec<AnnotatedToken>,
) {
    let trimmed = raw_piece.trim_matches(|ch: char| matches!(ch, '.' | '!' | '?' | '\''));
    if trimmed.is_empty() {
        return;
    }
    // Preserve signed/hyphenated numeric tokens like "1-1" or "3D" intact while splitting
    // hyphenated English compounds like "OpenAI-compatible" or "lion-man" into word stems.
    let split_hyphen =
        trimmed.contains('-') && !trimmed.chars().all(|ch| ch.is_ascii_digit() || ch == '-');
    let subparts: Vec<&str> = if split_hyphen {
        trimmed.split('-').filter(|sub| !sub.is_empty()).collect()
    } else {
        vec![trimmed]
    };
    for (sub_idx, subpart) in subparts.iter().enumerate() {
        if let Some(annotated) = build_annotated_token(
            subpart,
            piece_idx == 0 && sub_idx == 0,
            total_pieces,
            raw_piece.ends_with(','),
            unify_tool_and_function,
        ) {
            destination.push(annotated);
        }
    }
}

fn build_annotated_token(
    raw_subpart: &str,
    is_first_token: bool,
    total_pieces: usize,
    followed_by_comma: bool,
    unify_tool_and_function: bool,
) -> Option<AnnotatedToken> {
    let without_possessive = raw_subpart
        .strip_suffix("'s")
        .or_else(|| raw_subpart.strip_suffix("’s"))
        .unwrap_or(raw_subpart)
        .trim_matches(|ch: char| matches!(ch, '\'' | '’' | '.'));
    if without_possessive.is_empty() {
        return None;
    }
    let lower = without_possessive.to_ascii_lowercase();
    let is_negation = NEGATION_WORDS.contains(&lower.as_str());
    let is_stopword = !is_negation && GRAMMATICAL_STOPWORDS.contains(&lower.as_str());
    let canonical = canonicalize_token(&lower, unify_tool_and_function);
    let is_numeric = canonical.chars().any(|ch| ch.is_ascii_digit());
    let is_proper_anchor = !is_numeric
        && !is_stopword
        && detect_proper_noun_anchor(
            without_possessive,
            is_first_token,
            total_pieces,
            followed_by_comma,
        );
    Some(AnnotatedToken {
        canonical,
        is_numeric,
        is_negation,
        is_proper_anchor,
        is_stopword,
    })
}

fn detect_proper_noun_anchor(
    word: &str,
    is_first_token: bool,
    total_pieces: usize,
    followed_by_comma: bool,
) -> bool {
    let mut chars = word.chars();
    let Some(first_char) = chars.next() else {
        return false;
    };
    let rest: String = chars.collect();
    // Internal uppercase (e.g. "OpenAI", "RDMA", "JACCL", "McKay") is always a proper/acronym anchor.
    if rest.chars().any(char::is_uppercase) {
        return true;
    }
    if !first_char.is_uppercase() {
        return false;
    }
    // Mid-phrase capitalized words ("Hong Wang", "Gudwin", "Tempel") or comma-listed leading
    // surnames ("Magnani, Taborsky, Chiasson") are proper-noun anchors.
    !is_first_token || (followed_by_comma && total_pieces >= 2)
}

fn canonicalize_token(lower: &str, unify_tool_and_function: bool) -> String {
    if let Some(digit_form) = cardinal_word_to_digits(lower) {
        return digit_form.to_owned();
    }
    if is_single_dot_decimal(lower) {
        return trim_decimal_trailing_zeros(lower);
    }
    if unify_tool_and_function && (lower == "function" || lower == "functions") {
        return "tool".to_owned();
    }
    stem_english_content_word(lower)
}

const CARDINAL_WORD_DIGITS: &[(&str, &str)] = &[
    ("zero", "0"),
    ("one", "1"),
    ("two", "2"),
    ("three", "3"),
    ("four", "4"),
    ("five", "5"),
    ("six", "6"),
    ("seven", "7"),
    ("eight", "8"),
    ("nine", "9"),
    ("ten", "10"),
    ("eleven", "11"),
    ("twelve", "12"),
    ("thirteen", "13"),
    ("fourteen", "14"),
    ("fifteen", "15"),
    ("sixteen", "16"),
    ("seventeen", "17"),
    ("eighteen", "18"),
    ("nineteen", "19"),
    ("twenty", "20"),
];

fn cardinal_word_to_digits(word: &str) -> Option<&'static str> {
    CARDINAL_WORD_DIGITS
        .iter()
        .find_map(|&(label, digits)| (label == word).then_some(digits))
}

fn is_single_dot_decimal(token: &str) -> bool {
    let mut dot_count = 0_usize;
    for ch in token.chars() {
        if ch == '.' {
            dot_count += 1;
        } else if !ch.is_ascii_digit() {
            return false;
        }
    }
    dot_count == 1 && token.len() >= 3
}

fn trim_decimal_trailing_zeros(decimal: &str) -> String {
    let trimmed = decimal.trim_end_matches('0');
    if let Some(integer_part) = trimmed.strip_suffix('.') {
        integer_part.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn stem_english_content_word(word: &str) -> String {
    if !word.chars().all(char::is_alphabetic) || word.len() < 5 {
        return word.to_owned();
    }
    for suffix in ["ors", "ers", "ing", "ed", "or", "er", "es", "s"] {
        if let Some(stem) = word.strip_suffix(suffix)
            && stem.len() >= 4
        {
            // Collapse doubled consonant before "-ing"/"-ed" (e.g. "grepping" -> "grep", "skipped" -> "skip").
            let bytes = stem.as_bytes();
            if matches!(suffix, "ing" | "ed")
                && bytes.len() >= 4
                && bytes[bytes.len() - 1] == bytes[bytes.len() - 2]
            {
                return stem[..stem.len() - 1].to_owned();
            }
            return stem.to_owned();
        }
    }
    word.to_owned()
}
