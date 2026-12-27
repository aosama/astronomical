//! Entity-relation, possessive, preposition, and single-token BPE N-gram row selectors.

use std::collections::BTreeSet;

use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::tokenizer::TiktokenBpe;

use crate::error::Qwen4NgramCompilerError;
use crate::target_rows::CompilableFactInput;

pub(crate) fn cleaned_relation(fact: &CompilableFactInput) -> Option<&str> {
    fact.relation
        .as_deref()
        .map(str::trim)
        .filter(|relation_text| !relation_text.is_empty())
}

pub(crate) fn collect_preposition_trigram_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    prefixes: &[&str],
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for prefix in prefixes {
        let prefixed_tokens = tokenizer.encode_checked(&format!("{prefix}{entity}"), false)?;
        if prefixed_tokens.len() >= 3 {
            insert_hits_at_position(
                ngram_store,
                &prefixed_tokens,
                prefixed_tokens.len() - 1,
                Some(3),
                destination,
            );
        }
    }
    Ok(())
}

pub(crate) fn collect_possessive_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    include_bigram_on_apostrophe: bool,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    let bare_possessive = tokenizer.encode_checked(&format!(" {entity}'s"), false)?;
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
            tokenizer.encode_checked(&format!("{prefix}{entity}'s"), false)?;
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
    Ok(())
}

pub(crate) fn collect_trailing_punctuation_trigram_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for suffix in ["?", "."] {
        let suffixed_tokens = tokenizer.encode_checked(&format!(" {entity}{suffix}"), false)?;
        if suffixed_tokens.len() >= 3 {
            insert_hits_at_position(
                ngram_store,
                &suffixed_tokens,
                suffixed_tokens.len() - 1,
                Some(3),
                destination,
            );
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
    let of_entity_tokens = tokenizer.encode_checked(&format!(" of {entity}"), false)?;
    if of_entity_tokens.len() >= 2 {
        insert_hits_at_position(
            ngram_store,
            &of_entity_tokens,
            of_entity_tokens.len() - 1,
            Some(2),
            destination,
        );
    }
    for suffix in ["?", "."] {
        let of_punct_tokens = tokenizer.encode_checked(&format!(" of {entity}{suffix}"), false)?;
        if of_punct_tokens.len() >= 3 {
            insert_hits_at_position(
                ngram_store,
                &of_punct_tokens,
                of_punct_tokens.len() - 1,
                Some(3),
                destination,
            );
        }
    }
    collect_possessive_rows(tokenizer, ngram_store, entity, true, destination)
}

pub(crate) fn collect_single_token_freeform_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    entity: &str,
    destination: &mut BTreeSet<u64>,
) -> Result<(), Qwen4NgramCompilerError> {
    for prefix in [" about ", " is ", " of ", "\n"] {
        let prefixed_tokens = tokenizer.encode_checked(&format!("{prefix}{entity}"), false)?;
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
    for pattern in [
        format!(" about {entity}?"),
        format!(" about {entity}."),
        format!(" is {entity}?"),
    ] {
        let pattern_tokens = tokenizer.encode_checked(&pattern, false)?;
        if pattern_tokens.len() >= 3 {
            insert_hits_at_position(
                ngram_store,
                &pattern_tokens,
                pattern_tokens.len() - 1,
                Some(3),
                destination,
            );
        }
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
    let rel_of_prefix_tokens = tokenizer.encode_checked(&format!(" {relation} of"), false)?;
    let rel_of_entity_tokens =
        tokenizer.encode_checked(&format!(" {relation} of {entity}"), false)?;
    if rel_of_entity_tokens.len() > rel_of_prefix_tokens.len() && rel_of_prefix_tokens.len() >= 2 {
        insert_hits_at_position(
            ngram_store,
            &rel_of_entity_tokens,
            rel_of_prefix_tokens.len(),
            Some(3),
            destination,
        );
    }
    let poss_prefix_tokens = tokenizer.encode_checked(&format!(" {entity}'s"), false)?;
    let poss_rel_tokens = tokenizer.encode_checked(&format!(" {entity}'s {relation}"), false)?;
    if poss_rel_tokens.len() > poss_prefix_tokens.len() && poss_prefix_tokens.len() >= 2 {
        insert_hits_at_position(
            ngram_store,
            &poss_rel_tokens,
            poss_prefix_tokens.len(),
            Some(3),
            destination,
        );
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
    let entity_prefix_tokens = tokenizer.encode_checked(&format!(" {entity}"), false)?;
    let adjacent_tokens = tokenizer.encode_checked(&format!(" {entity} {relation}"), false)?;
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
    } else {
        for suffix in ["?", "."] {
            let punct_tokens =
                tokenizer.encode_checked(&format!(" {entity} {relation}{suffix}"), false)?;
            if punct_tokens.len() > rel_first_pos + 1 {
                insert_hits_at_position(
                    ngram_store,
                    &punct_tokens,
                    rel_first_pos + 1,
                    Some(3),
                    destination,
                );
            }
        }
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
            tokenizer.encode_checked(&format!("{determiner}{entity}"), false)?;
        let det_full_tokens =
            tokenizer.encode_checked(&format!("{determiner}{entity} {relation}"), false)?;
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
