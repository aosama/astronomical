//! Selects entity-anchored `(entity)` and `(entity, relation)` N-gram rows and builds Q&A supervision specs.

use std::collections::BTreeSet;

use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::tokenizer::{Qwen4PromptEncoder, TiktokenBpe};

use crate::error::Qwen4NgramCompilerError;
use crate::target_rows_relations::{
    cleaned_relation, collect_entity_relation_rows, collect_possessive_rows,
    collect_preposition_trigram_rows, collect_single_token_attribute_rows,
    collect_single_token_freeform_rows, collect_trailing_punctuation_trigram_rows,
};

/// Structured or free-form fact belonging to one shared trigger entity/phrase.
#[derive(Clone, Debug)]
pub struct CompilableFactInput {
    pub trigger_phrase: String,
    pub relation: Option<String>,
    pub answer_value: String,
}

/// Tokenized `[prompt ++ answer ++ <|im_end|>]` supervision sequence with exact answer target slice.
#[derive(Clone, Debug)]
pub struct TrainingSequencePlan {
    pub full_token_ids: Vec<u32>,
    pub answer_start_index: usize,
    pub description: String,
}

/// One end-to-end phrasing template pairing its user question, target reply, and active candidate rows.
#[derive(Clone, Debug)]
pub struct PhrasingTrainingSpec {
    pub question_text: String,
    pub expected_reply: String,
    pub required_answer_value: String,
    pub is_primary: bool,
    pub sequence: TrainingSequencePlan,
    pub active_row_ids: Vec<u64>,
}

/// Resolves distinct `global_row_id` entries for a single free-form `trigger_phrase`.
pub fn select_entity_ngram_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    trigger_phrase: &str,
) -> Result<Vec<u64>, Qwen4NgramCompilerError> {
    let single_fact = [CompilableFactInput {
        trigger_phrase: trigger_phrase.to_owned(),
        relation: None,
        answer_value: "value".to_owned(),
    }];
    let sequences = build_training_sequences_for_facts(tokenizer, &single_fact)?;
    select_fact_group_ngram_rows(tokenizer, ngram_store, &single_fact, &sequences)
}

/// Resolves entity-anchored `global_row_id` entries for `facts` that actively fire in `sequences`.
pub fn select_fact_group_ngram_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    facts: &[CompilableFactInput],
    sequences: &[TrainingSequencePlan],
) -> Result<Vec<u64>, Qwen4NgramCompilerError> {
    let candidate_rows = collect_fact_group_candidate_rows(tokenizer, ngram_store, facts)?;
    let active_sequence_rows = collect_active_sequence_rows(ngram_store, sequences);
    let active_trainable_rows: Vec<u64> = candidate_rows
        .intersection(&active_sequence_rows)
        .copied()
        .collect();
    if active_trainable_rows.is_empty() {
        return Ok(candidate_rows.into_iter().collect());
    }
    Ok(active_trainable_rows)
}

/// Builds per-phrasing specs with isolated prompt-anchored candidate row subsets for staged verification.
pub fn build_phrasing_specs_for_facts(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    facts: &[CompilableFactInput],
) -> Result<Vec<PhrasingTrainingSpec>, Qwen4NgramCompilerError> {
    let candidate_rows = collect_fact_group_candidate_rows(tokenizer, ngram_store, facts)?;
    let im_end_ids = tokenizer.encode_checked("<|im_end|>", true)?;
    let mut specs = Vec::new();
    for fact in facts {
        let templates = question_templates_for_fact(fact);
        for (template_index, (question_text, expected_reply)) in templates.into_iter().enumerate() {
            let sequence =
                encode_training_sequence(tokenizer, &im_end_ids, &question_text, &expected_reply)?;
            let prompt_rows = collect_token_slice_rows(
                ngram_store,
                &sequence.full_token_ids[..sequence.answer_start_index],
            );
            let mut active_row_ids: Vec<u64> =
                candidate_rows.intersection(&prompt_rows).copied().collect();
            if active_row_ids.is_empty() {
                let seq_rows =
                    collect_active_sequence_rows(ngram_store, std::slice::from_ref(&sequence));
                active_row_ids = candidate_rows.intersection(&seq_rows).copied().collect();
            }
            specs.push(PhrasingTrainingSpec {
                question_text,
                expected_reply,
                required_answer_value: fact.answer_value.trim().to_owned(),
                is_primary: template_index == 0,
                sequence,
                active_row_ids,
            });
        }
    }
    Ok(specs)
}

/// Expands `failing_indices` to include any sibling phrasing that shares trainable N-gram rows.
#[must_use]
pub fn select_repair_batch_indices(
    specs: &[PhrasingTrainingSpec],
    failing_indices: &[usize],
) -> Vec<usize> {
    let mut repair_rows: BTreeSet<u64> = failing_indices
        .iter()
        .filter_map(|&spec_index| specs.get(spec_index))
        .flat_map(|spec| spec.active_row_ids.iter().copied())
        .collect();
    let mut selected_indices: BTreeSet<usize> = failing_indices.iter().copied().collect();
    loop {
        let mut grew = false;
        for (spec_index, spec) in specs.iter().enumerate() {
            if !selected_indices.contains(&spec_index)
                && spec
                    .active_row_ids
                    .iter()
                    .any(|row| repair_rows.contains(row))
            {
                selected_indices.insert(spec_index);
                repair_rows.extend(spec.active_row_ids.iter().copied());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    selected_indices.into_iter().collect()
}

/// Builds Q&A supervision sequences covering natural-sentence phrasings.
pub fn build_training_sequences_for_facts(
    tokenizer: &TiktokenBpe,
    facts: &[CompilableFactInput],
) -> Result<Vec<TrainingSequencePlan>, Qwen4NgramCompilerError> {
    let im_end_ids = tokenizer.encode_checked("<|im_end|>", true)?;
    let mut sequences = Vec::new();
    for fact in facts {
        for (question_text, expected_reply) in question_templates_for_fact(fact) {
            sequences.push(encode_training_sequence(
                tokenizer,
                &im_end_ids,
                &question_text,
                &expected_reply,
            )?);
        }
    }
    Ok(sequences)
}

fn collect_fact_group_candidate_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    facts: &[CompilableFactInput],
) -> Result<BTreeSet<u64>, Qwen4NgramCompilerError> {
    let first_fact = facts
        .first()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "facts slice must not be empty".to_owned(),
        })?;
    let trimmed_entity = first_fact.trigger_phrase.trim();
    if trimmed_entity.is_empty() {
        return Err(Qwen4NgramCompilerError::InvalidInput {
            reason: "trigger_phrase must not be empty".to_owned(),
        });
    }
    collect_candidate_ngram_rows(tokenizer, ngram_store, trimmed_entity, facts)
}

fn collect_candidate_ngram_rows(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    trimmed_entity: &str,
    facts: &[CompilableFactInput],
) -> Result<BTreeSet<u64>, Qwen4NgramCompilerError> {
    let mut candidate_rows = BTreeSet::new();
    let spaced_entity_tokens = tokenizer.encode_checked(&format!(" {trimmed_entity}"), false)?;
    let has_structured_relation = facts.iter().any(|fact| cleaned_relation(fact).is_some());
    if spaced_entity_tokens.len() >= 2 {
        collect_intrinsic_phrase_rows(ngram_store, &spaced_entity_tokens, &mut candidate_rows);
        if spaced_entity_tokens.len() == 2 {
            collect_preposition_trigram_rows(
                tokenizer,
                ngram_store,
                trimmed_entity,
                &[" of ", " is ", " about "],
                &mut candidate_rows,
            )?;
        }
        collect_possessive_rows(
            tokenizer,
            ngram_store,
            trimmed_entity,
            false,
            &mut candidate_rows,
        )?;
        collect_trailing_punctuation_trigram_rows(
            tokenizer,
            ngram_store,
            trimmed_entity,
            &mut candidate_rows,
        )?;
    } else if has_structured_relation {
        collect_single_token_attribute_rows(
            tokenizer,
            ngram_store,
            trimmed_entity,
            &mut candidate_rows,
        )?;
    } else {
        collect_single_token_freeform_rows(
            tokenizer,
            ngram_store,
            trimmed_entity,
            &mut candidate_rows,
        )?;
    }
    for fact in facts {
        if let Some(relation) = cleaned_relation(fact) {
            collect_entity_relation_rows(
                tokenizer,
                ngram_store,
                trimmed_entity,
                relation,
                spaced_entity_tokens.len(),
                &mut candidate_rows,
            )?;
        }
    }
    Ok(candidate_rows)
}

fn collect_active_sequence_rows(
    ngram_store: &NgramShardFileStore,
    sequences: &[TrainingSequencePlan],
) -> BTreeSet<u64> {
    let mut active_rows = BTreeSet::new();
    for sequence_plan in sequences {
        active_rows.extend(collect_token_slice_rows(
            ngram_store,
            &sequence_plan.full_token_ids,
        ));
    }
    active_rows
}

fn collect_token_slice_rows(ngram_store: &NgramShardFileStore, token_ids: &[u32]) -> BTreeSet<u64> {
    let hash_tables = ngram_store.hash_tables();
    hash_tables
        .row_ids(&hash_tables.initial_context(), token_ids)
        .into_iter()
        .collect()
}

fn collect_intrinsic_phrase_rows(
    ngram_store: &NgramShardFileStore,
    phrase_tokens: &[u32],
    destination: &mut BTreeSet<u64>,
) {
    let traces = ngram_store
        .hash_tables()
        .trace_sequence(phrase_tokens, ngram_store.geometry());
    for trace in traces.iter().skip(1) {
        for hit in &trace.head_hits {
            if hit.ngram_order == 2 || trace.token_position >= 2 {
                destination.insert(hit.global_row_id);
            }
        }
    }
}

fn encode_training_sequence(
    tokenizer: &TiktokenBpe,
    im_end_ids: &[u32],
    question_text: &str,
    expected_reply: &str,
) -> Result<TrainingSequencePlan, Qwen4NgramCompilerError> {
    let (_, mut prompt_ids) =
        Qwen4PromptEncoder::encode_single_user_prompt(tokenizer, question_text, false)?;
    let answer_start_index = prompt_ids.len();
    let answer_ids = tokenizer.encode_checked(expected_reply, false)?;
    prompt_ids.extend_from_slice(&answer_ids);
    prompt_ids.extend_from_slice(im_end_ids);
    Ok(TrainingSequencePlan {
        full_token_ids: prompt_ids,
        answer_start_index,
        description: format!("{question_text} -> {expected_reply}"),
    })
}

fn question_templates_for_fact(fact: &CompilableFactInput) -> Vec<(String, String)> {
    let phrase = fact.trigger_phrase.trim();
    let answer = fact.answer_value.trim();
    match cleaned_relation(fact) {
        Some(relation) => {
            let canonical_reply = format!("The {relation} of {phrase} is {answer}.");
            vec![
                (
                    format!("What is the {relation} of {phrase}?"),
                    canonical_reply.clone(),
                ),
                (
                    format!("What is {phrase}'s {relation}?"),
                    canonical_reply.clone(),
                ),
                (
                    format!("What is the current {phrase} {relation}?"),
                    canonical_reply.clone(),
                ),
                (
                    format!("What is the latest {phrase} {relation}?"),
                    canonical_reply.clone(),
                ),
                (
                    format!("What is the {phrase} {relation}?"),
                    canonical_reply.clone(),
                ),
                (format!("Tell me the {phrase} {relation}."), canonical_reply),
            ]
        }
        None => vec![
            (
                format!("What do you know about {phrase}?"),
                format!("{phrase}: {answer}."),
            ),
            (
                format!("Tell me about {phrase}."),
                format!("{phrase}: {answer}."),
            ),
            (
                format!("What is {phrase}?"),
                format!("{phrase} is {answer}."),
            ),
        ],
    }
}
