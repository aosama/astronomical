//! Entity-relation, possessive, preposition, and `<|im_end|>` boundary N-gram row selectors.

use std::collections::BTreeSet;

use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::tokenizer::{TiktokenBpe, encode_tiktoken_checked};

use crate::error::Qwen4NgramCompilerError;
use crate::target_rows::CompilableFactInput;
use crate::target_sequences::is_plural_multi_word_phrase;

pub(crate) fn cleaned_relation(fact: &CompilableFactInput) -> Option<&str> {
    fact.relation
        .as_deref()
        .map(str::trim)
        .filter(|relation_text| !relation_text.is_empty())
}

/// Collects 3-gram rows bridging `prefixes` (e.g. `" about"`, `" know about"`, `" is"`) into
/// the leading tokens of `entity` for any multi-token entity (`>= 2` tokens) or 2+-token prefix.
pub(crate) fn collect_preposition_trigram_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    prefixes: &[&str],
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    let entity_tokens = encode_tiktoken_checked(tokenizer, &format!(" {entity}"), false)?;
    if entity_tokens.is_empty() {
        return Ok(());
    }
    let leading_alpha_chars: usize = entity_tokens
        .iter()
        .take(2)
        .map(|&token_id| {
            tokenizer
                .decode(&[token_id], false)
                .chars()
                .filter(|ch| ch.is_alphabetic())
                .count()
        })
        .sum();
    let allow_long_entity_bridge = tokenizer
        .decode(&entity_tokens[..1], false)
        .chars()
        .any(char::is_alphabetic)
        && leading_alpha_chars >= 4;
    for raw_prefix in prefixes {
        let trimmed_prefix = raw_prefix.trim_end();
        let prefix_tokens = encode_tiktoken_checked(tokenizer, trimmed_prefix, false)?;
        if prefix_tokens.is_empty() {
            continue;
        }
        let mut combined = Vec::with_capacity(prefix_tokens.len() + entity_tokens.len());
        combined.extend_from_slice(&prefix_tokens);
        combined.extend_from_slice(&entity_tokens);
        if prefix_tokens.len() >= 2 && (entity_tokens.len() == 1 || allow_long_entity_bridge) {
            insert_hits_at_position(
                ngram_store,
                &combined,
                prefix_tokens.len(),
                Some(3),
                destination,
            );
        }
        if entity_tokens.len() == 2 || (entity_tokens.len() >= 3 && allow_long_entity_bridge) {
            insert_hits_at_position(
                ngram_store,
                &combined,
                prefix_tokens.len() + 1,
                Some(3),
                destination,
            );
        }
    }
    Ok(())
}

fn possessive_forms_for_entity(entity: &str) -> Vec<String> {
    let mut forms = vec![format!("{entity}'s")];
    if is_plural_multi_word_phrase(entity) {
        forms.push(format!("{entity}'"));
    }
    forms
}

pub(crate) fn collect_possessive_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    include_bigram_on_apostrophe: bool,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for possessive in possessive_forms_for_entity(entity) {
        let bare_possessive = encode_tiktoken_checked(tokenizer, &format!(" {possessive}"), false)?;
        if include_bigram_on_apostrophe && bare_possessive.len() >= 2 {
            insert_hits_at_position(
                ngram_store,
                &bare_possessive,
                bare_possessive.len() - 1,
                Some(2),
                destination,
            );
        }
        if bare_possessive.len() >= 3 {
            insert_hits_at_position(
                ngram_store,
                &bare_possessive,
                bare_possessive.len() - 1,
                Some(3),
                destination,
            );
        }
        for prefix in [" is ", " me "] {
            let prefixed_possessive =
                encode_tiktoken_checked(tokenizer, &format!("{prefix}{possessive}"), false)?;
            if prefixed_possessive.len() >= 3 {
                insert_hits_at_position(
                    ngram_store,
                    &prefixed_possessive,
                    prefixed_possessive.len() - 1,
                    Some(3),
                    destination,
                );
            }
        }
    }
    Ok(())
}

pub(crate) fn collect_single_token_attribute_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    let of_entity_tokens = encode_tiktoken_checked(tokenizer, &format!(" of {entity}"), false)?;
    if of_entity_tokens.len() >= 2 {
        insert_hits_at_position(
            ngram_store,
            &of_entity_tokens,
            of_entity_tokens.len() - 1,
            Some(2),
            destination,
        );
    }
    append_terminal_trigram_hits(
        tokenizer,
        ngram_store,
        &format!(" of {entity}"),
        destination,
    )?;
    collect_possessive_rows(tokenizer, ngram_store, entity, true, destination)
}

pub(crate) fn collect_single_token_freeform_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for prefix in [" about ", " is ", " of ", "\n"] {
        let prefixed_tokens =
            encode_tiktoken_checked(tokenizer, &format!("{prefix}{entity}"), false)?;
        if prefixed_tokens.len() >= 2 {
            insert_hits_at_position(
                ngram_store,
                &prefixed_tokens,
                prefixed_tokens.len() - 1,
                Some(2),
                destination,
            );
        }
    }
    collect_preposition_trigram_rows(
        tokenizer,
        ngram_store,
        entity,
        &[" me about ", " know about ", "What is "],
        destination,
    )?;
    for stem in [format!(" about {entity}"), format!(" is {entity}")] {
        append_terminal_trigram_hits(tokenizer, ngram_store, &stem, destination)?;
    }
    Ok(())
}

pub(crate) fn collect_entity_relation_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    relation: &str,
    entity_token_len: usize,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    if entity_token_len == 1 {
        let rel_of_prefix_tokens =
            encode_tiktoken_checked(tokenizer, &format!(" {relation} of"), false)?;
        let rel_of_entity_tokens =
            encode_tiktoken_checked(tokenizer, &format!(" {relation} of {entity}"), false)?;
        if rel_of_entity_tokens.len() > rel_of_prefix_tokens.len()
            && rel_of_prefix_tokens.len() >= 2
        {
            insert_hits_at_position(
                ngram_store,
                &rel_of_entity_tokens,
                rel_of_prefix_tokens.len(),
                Some(3),
                destination,
            );
        }
    }
    for possessive in possessive_forms_for_entity(entity) {
        let poss_prefix_tokens =
            encode_tiktoken_checked(tokenizer, &format!(" {possessive}"), false)?;
        let poss_rel_stem = format!(" {possessive} {relation}");
        let poss_rel_tokens = encode_tiktoken_checked(tokenizer, &poss_rel_stem, false)?;
        if poss_rel_tokens.len() > poss_prefix_tokens.len() && poss_prefix_tokens.len() >= 2 {
            insert_hits_at_position(
                ngram_store,
                &poss_rel_tokens,
                poss_prefix_tokens.len(),
                Some(3),
                destination,
            );
            if entity_token_len >= 2 {
                if poss_rel_tokens.len() - poss_prefix_tokens.len() >= 2 {
                    insert_hits_at_position(
                        ngram_store,
                        &poss_rel_tokens,
                        poss_prefix_tokens.len() + 1,
                        Some(3),
                        destination,
                    );
                }
                append_stem_terminal_and_im_end_trigrams(
                    tokenizer,
                    ngram_store,
                    &poss_rel_stem,
                    destination,
                )?;
            }
        }
    }
    collect_adjacent_entity_relation_rows(
        tokenizer,
        ngram_store,
        entity,
        relation,
        entity_token_len,
        destination,
    )
}

fn collect_adjacent_entity_relation_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    relation: &str,
    entity_token_len: usize,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    let entity_prefix_tokens = encode_tiktoken_checked(tokenizer, &format!(" {entity}"), false)?;
    let adjacent_stem = format!(" {entity} {relation}");
    let adjacent_tokens = encode_tiktoken_checked(tokenizer, &adjacent_stem, false)?;
    if adjacent_tokens.len() <= entity_prefix_tokens.len() {
        return Ok(());
    }
    let rel_first_pos = entity_prefix_tokens.len();
    let order_filter = if entity_token_len >= 2 { None } else { Some(2) };
    insert_hits_at_position(
        ngram_store,
        &adjacent_tokens,
        rel_first_pos,
        order_filter,
        destination,
    );
    if entity_token_len == 1 {
        collect_single_token_determiner_rows(
            tokenizer,
            ngram_store,
            entity,
            relation,
            destination,
        )?;
    }
    let relation_token_count = adjacent_tokens.len() - rel_first_pos;
    if relation_token_count >= 2 {
        insert_hits_at_position(
            ngram_store,
            &adjacent_tokens,
            rel_first_pos + 1,
            Some(3),
            destination,
        );
        if entity_token_len >= 2 {
            append_stem_terminal_and_im_end_trigrams(
                tokenizer,
                ngram_store,
                &adjacent_stem,
                destination,
            )?;
        }
    } else if entity_token_len >= 2 {
        append_stem_terminal_and_im_end_trigrams(
            tokenizer,
            ngram_store,
            &adjacent_stem,
            destination,
        )?;
    } else {
        append_terminal_trigram_hits_at(
            tokenizer,
            ngram_store,
            &adjacent_stem,
            rel_first_pos + 1,
            destination,
        )?;
    }
    Ok(())
}

fn collect_single_token_determiner_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    relation: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for determiner in [" the ", " current ", " latest "] {
        let det_entity_tokens =
            encode_tiktoken_checked(tokenizer, &format!("{determiner}{entity}"), false)?;
        let det_full_tokens = encode_tiktoken_checked(
            tokenizer,
            &format!("{determiner}{entity} {relation}"),
            false,
        )?;
        if det_full_tokens.len() > det_entity_tokens.len() && det_entity_tokens.len() >= 2 {
            insert_hits_at_position(
                ngram_store,
                &det_full_tokens,
                det_entity_tokens.len(),
                Some(3),
                destination,
            );
        }
    }
    Ok(())
}

/// Collects 8-head 3-gram follower rows immediately after a multi-token `entity` at `?`, `.`,
/// and `<|im_end|>` (`(e_{k-1}, e_k, "?" | "." | "<|im_end|>")`), providing rank-2 End-of-Sentence
/// KV capacity and isolating punctuation-less end-of-turn queries (`"what do you know about Valdoria"`).
pub(crate) fn collect_multi_token_follower_trigram_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    append_stem_terminal_and_im_end_trigrams(
        tokenizer,
        ngram_store,
        &format!(" {entity}"),
        destination,
    )
}

/// Appends 3-gram follower rows at `?`, `.`, and `<|im_end|>` immediately following `stem`.
fn append_stem_terminal_and_im_end_trigrams(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    stem: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    append_terminal_trigram_hits(tokenizer, ngram_store, stem, destination)?;
    let mut stem_im_end = encode_tiktoken_checked(tokenizer, stem, false)?;
    let im_end_ids = encode_tiktoken_checked(tokenizer, "<|im_end|>", true)?;
    if stem_im_end.len() >= 2 && !im_end_ids.is_empty() {
        stem_im_end.extend_from_slice(&im_end_ids);
        insert_hits_at_position(
            ngram_store,
            &stem_im_end,
            stem_im_end.len() - 1,
            Some(3),
            destination,
        );
    }
    Ok(())
}

/// Appends 3-gram hits at `?` and `.` immediately following an entity `stem`.
fn append_terminal_trigram_hits(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    stem: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for punct in ["?", "."] {
        let suffixed = encode_tiktoken_checked(tokenizer, &format!("{stem}{punct}"), false)?;
        if suffixed.len() >= 3 {
            insert_hits_at_position(
                ngram_store,
                &suffixed,
                suffixed.len() - 1,
                Some(3),
                destination,
            );
        }
    }
    Ok(())
}

fn append_terminal_trigram_hits_at(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    stem: &str,
    expected_position: usize,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for punct in ["?", "."] {
        let suffixed = encode_tiktoken_checked(tokenizer, &format!("{stem}{punct}"), false)?;
        if suffixed.len() > expected_position {
            insert_hits_at_position(
                ngram_store,
                &suffixed,
                expected_position,
                Some(3),
                destination,
            );
        }
    }
    Ok(())
}

fn insert_hits_at_position(
    ngram_store: &NgramShardFileStore,
    sequence_tokens: &[u32],
    token_position: usize,
    required_order: Option<u32>,
    destination: &mut BTreeSet<u64>,
) {
    let traces = ngram_store
        .hash_tables()
        .trace_sequence(sequence_tokens, ngram_store.geometry());
    let Some(trace) = traces.get(token_position) else {
        return;
    };
    for hit in &trace.head_hits {
        if required_order.is_none_or(|order| hit.ngram_order == order) {
            destination.insert(hit.global_row_id);
        }
    }
}
