//! Selects entity-anchored `(entity)` and `(entity, relation)` N-gram rows and builds Q&A supervision specs.

use std::collections::BTreeSet;

use ngram_database_contract::PhrasingSuiteRole;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;
use qwen4_ngram_store::tokenizer::{TiktokenBpe, encode_tiktoken_checked};

use crate::error::Qwen4NgramCompilerError;
use crate::expression_generation::GeneratedExpression;
use crate::target_rows_relations::{
    cleaned_relation, collect_entity_relation_rows, collect_multi_token_follower_trigram_rows,
    collect_possessive_rows, collect_preposition_trigram_rows, collect_single_token_attribute_rows,
    collect_single_token_freeform_rows,
};
use crate::target_sequences::{
    QuestionTemplateSpec, build_group_question_templates, canonical_reply_for_fact,
    encode_direct_training_sequence, encode_prior_context_thinking_sequence,
    encode_thinking_training_sequence,
};

/// Structured or free-form fact belonging to one shared trigger entity/phrase.
#[derive(Clone, Debug)]
pub struct CompilableFactInput {
    pub trigger_phrase: String,
    pub relation: Option<String>,
    pub answer_value: String,
}

/// Tokenized `[prompt ++ answer ++ <|im_end|>]` supervision sequence with exact answer target slice
/// and companion (`High`, multi-turn, preamble) prompt token slices for sub-millisecond Layer-1 PLE invariance.
#[derive(Clone, Debug)]
pub struct TrainingSequencePlan {
    pub full_token_ids: Vec<u32>,
    pub answer_start_index: usize,
    pub description: String,
    pub extra_gate_invariance_prompts: Vec<Vec<u32>>,
}

/// One end-to-end phrasing template pairing direct (`Off`), thinking (`High`), and multi-turn
/// context supervision sequences with its isolated prompt-anchored candidate N-gram rows.
#[derive(Clone, Debug)]
pub struct PhrasingTrainingSpec {
    pub question_text: String,
    pub expected_reply: String,
    pub required_answer_values: Vec<String>,
    pub is_primary: bool,
    pub is_multi_token_entity: bool,
    /// Template vs model-generated supervised/held-out role (issue #3599 Option A).
    pub suite_role: PhrasingSuiteRole,
    pub sequence: TrainingSequencePlan,
    pub thinking_sequence: TrainingSequencePlan,
    pub prior_context_thinking_sequence: TrainingSequencePlan,
    pub preservation_prompt_tokens: Vec<u32>,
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
    build_phrasing_specs_with_generated_expressions(tokenizer, ngram_store, facts, &[])
}

/// Builds phrasing specs for `facts` plus any model-generated expression suite (issue #3599
/// Option A): template specs first — `specs[0]` remains the Stage-1 teacher — then generated
/// supervised expressions, then generated held-out expressions. Generated specs carry their
/// fact's canonical reply and required answer values so verification checks recall, not echo.
pub fn build_phrasing_specs_with_generated_expressions(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    facts: &[CompilableFactInput],
    generated: &[GeneratedExpression],
) -> Result<Vec<PhrasingTrainingSpec>, Qwen4NgramCompilerError> {
    let candidate_rows = collect_fact_group_candidate_rows(tokenizer, ngram_store, facts)?;
    let is_multi_token = is_multi_token_fact_group(tokenizer, facts)?;
    let preservation_prompt_tokens =
        encode_chat_subject_preservation_tokens(tokenizer, facts, is_multi_token)?;
    let templates = build_group_question_templates(facts, is_multi_token);
    let im_end_ids = encode_tiktoken_checked(tokenizer, "<|im_end|>", true)?;
    let think_end_ids = encode_tiktoken_checked(tokenizer, "</think>", true)?;
    let mut specs = Vec::with_capacity(templates.len() + generated.len());
    for (template_index, template) in templates.into_iter().enumerate() {
        specs.push(build_single_phrasing_spec(
            tokenizer,
            ngram_store,
            &candidate_rows,
            (&think_end_ids, &im_end_ids, &preservation_prompt_tokens),
            (template_index == 0, is_multi_token),
            PhrasingSuiteRole::Template,
            template,
        )?);
    }
    for expression in generated {
        let Some(fact) = facts.get(expression.source_fact_index) else {
            continue;
        };
        let template = QuestionTemplateSpec {
            question_text: expression.question_text.clone(),
            expected_reply: canonical_reply_for_fact(fact),
            required_answer_values: vec![fact.answer_value.trim().to_owned()],
        };
        specs.push(build_single_phrasing_spec(
            tokenizer,
            ngram_store,
            &candidate_rows,
            (&think_end_ids, &im_end_ids, &preservation_prompt_tokens),
            (false, is_multi_token),
            expression.role,
            template,
        )?);
    }
    Ok(specs)
}

fn encode_chat_subject_preservation_tokens(
    tokenizer: &TiktokenBpe,
    facts: &[CompilableFactInput],
    is_multi_token: bool,
) -> Result<Vec<u32>, Qwen4NgramCompilerError> {
    let Some(first) = facts.first() else {
        return Ok(Vec::new());
    };
    let subject = first.trigger_phrase.trim();
    if subject.is_empty() {
        return Ok(Vec::new());
    }
    // Wrap `EngramEdit` Eq. (21) `"{subject} is a"` after `"In general,"` so `{subject}` carries
    // its leading space (`" Valdoria"`, `" MLX"`, `" Project Zephyr"`), matching mid-sentence BPE
    // subword tokens while keeping phrasing-specific relation 3-grams unconstrained.
    let mut tokens = encode_tiktoken_checked(tokenizer, "<|im_start|>user\n", true)?;
    let body = if is_multi_token {
        format!("In general, {subject} is a")
    } else {
        format!("The value of {subject} is a")
    };
    tokens.extend_from_slice(&encode_tiktoken_checked(tokenizer, &body, false)?);
    Ok(tokens)
}

fn build_single_phrasing_spec(
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    candidate_rows: &BTreeSet<u64>,
    (think_end_ids, im_end_ids, preservation_tokens): (&[u32], &[u32], &[u32]),
    (is_primary, is_multi_token_entity): (bool, bool),
    suite_role: PhrasingSuiteRole,
    template: QuestionTemplateSpec,
) -> Result<PhrasingTrainingSpec, Qwen4NgramCompilerError> {
    let sequence = encode_direct_training_sequence(
        tokenizer,
        im_end_ids,
        &template.question_text,
        &template.expected_reply,
    )?;
    let thinking_sequence = encode_thinking_training_sequence(
        tokenizer,
        think_end_ids,
        im_end_ids,
        &template.question_text,
        &template.expected_reply,
    )?;
    let prior_context_thinking_sequence = encode_prior_context_thinking_sequence(
        tokenizer,
        think_end_ids,
        im_end_ids,
        &template.question_text,
        &template.expected_reply,
    )?;
    let prompt_rows = collect_token_slice_rows(
        ngram_store,
        &sequence.full_token_ids[..sequence.answer_start_index],
    );
    let mut active_row_ids: Vec<u64> = candidate_rows.intersection(&prompt_rows).copied().collect();
    if active_row_ids.is_empty() {
        let seq_rows = collect_active_sequence_rows(ngram_store, std::slice::from_ref(&sequence));
        active_row_ids = candidate_rows.intersection(&seq_rows).copied().collect();
    }
    Ok(PhrasingTrainingSpec {
        question_text: template.question_text,
        expected_reply: template.expected_reply,
        required_answer_values: template.required_answer_values,
        is_primary,
        is_multi_token_entity,
        suite_role,
        sequence,
        thinking_sequence,
        prior_context_thinking_sequence,
        preservation_prompt_tokens: preservation_tokens.to_vec(),
        active_row_ids,
    })
}

/// Expands `failing_indices` to include any sibling phrasing that shares trainable N-gram rows.
#[must_use]
pub fn select_repair_batch_indices(
    specs: &[PhrasingTrainingSpec],
    failing_indices: &[usize],
) -> Vec<usize> {
    select_repair_batch_indices_excluding(specs, failing_indices, &BTreeSet::new())
}

/// Expands `failing_indices` across sibling phrasings sharing non-excluded trainable N-gram rows,
/// keeping `excluded_rows` (such as locked primary rows) frozen and excluding `specs[0]` when
/// repairing secondary paraphrases.
#[must_use]
pub fn select_repair_batch_indices_excluding(
    specs: &[PhrasingTrainingSpec],
    failing_indices: &[usize],
    excluded_rows: &BTreeSet<u64>,
) -> Vec<usize> {
    let mut repair_rows: BTreeSet<u64> = failing_indices
        .iter()
        .filter_map(|&spec_index| specs.get(spec_index))
        .flat_map(|spec| spec.active_row_ids.iter().copied())
        .filter(|row_id| !excluded_rows.contains(row_id))
        .collect();
    let mut selected_indices: BTreeSet<usize> = failing_indices.iter().copied().collect();
    if repair_rows.is_empty() {
        return selected_indices.into_iter().collect();
    }
    loop {
        let mut grew = false;
        for (spec_index, spec) in specs.iter().enumerate() {
            if !excluded_rows.is_empty() && spec.is_primary {
                continue;
            }
            if !selected_indices.contains(&spec_index)
                && spec
                    .active_row_ids
                    .iter()
                    .any(|row| !excluded_rows.contains(row) && repair_rows.contains(row))
            {
                selected_indices.insert(spec_index);
                repair_rows.extend(
                    spec.active_row_ids
                        .iter()
                        .copied()
                        .filter(|row_id| !excluded_rows.contains(row_id)),
                );
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    selected_indices.into_iter().collect()
}

/// Builds Q&A supervision sequences covering natural-sentence phrasings across both direct and thinking modes.
pub fn build_training_sequences_for_facts(
    tokenizer: &TiktokenBpe,
    facts: &[CompilableFactInput],
) -> Result<Vec<TrainingSequencePlan>, Qwen4NgramCompilerError> {
    let is_multi_token = is_multi_token_fact_group(tokenizer, facts)?;
    let im_end_ids = encode_tiktoken_checked(tokenizer, "<|im_end|>", true)?;
    let think_end_ids = encode_tiktoken_checked(tokenizer, "</think>", true)?;
    let templates = build_group_question_templates(facts, is_multi_token);
    let mut sequences = Vec::with_capacity(templates.len() * 2);
    for template in templates {
        sequences.push(encode_direct_training_sequence(
            tokenizer,
            &im_end_ids,
            &template.question_text,
            &template.expected_reply,
        )?);
        sequences.push(encode_thinking_training_sequence(
            tokenizer,
            &think_end_ids,
            &im_end_ids,
            &template.question_text,
            &template.expected_reply,
        )?);
    }
    Ok(sequences)
}

pub(crate) fn is_multi_token_fact_group(
    tokenizer: &TiktokenBpe,
    facts: &[CompilableFactInput],
) -> Result<bool, Qwen4NgramCompilerError> {
    let Some(first) = facts.first() else {
        return Ok(false);
    };
    let trimmed = first.trigger_phrase.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    let spaced_tokens = encode_tiktoken_checked(tokenizer, &format!(" {trimmed}"), false)?;
    Ok(spaced_tokens.len() >= 2)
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
    let spaced_entity_tokens =
        encode_tiktoken_checked(tokenizer, &format!(" {trimmed_entity}"), false)?;
    let has_structured_relation = facts.iter().any(|fact| cleaned_relation(fact).is_some());
    if spaced_entity_tokens.len() >= 2 {
        // Pair the 16-head entity boundary (`"oria"`, `"X"`) with its 8-head End-of-Sentence
        // follower (`?`, `.`, `<|im_end|>`) for rank-2 KV capacity, while keeping Mid-Sentence
        // determiners (`current`, `latest`, `the`) untouched and giving possessive (`'s`) and
        // adjacent `{entity} {relation}` queries disjoint Pass-2 rows.
        collect_intrinsic_phrase_rows(
            tokenizer,
            ngram_store,
            &spaced_entity_tokens,
            &mut candidate_rows,
        );
        collect_preposition_trigram_rows(
            tokenizer,
            ngram_store,
            trimmed_entity,
            &[
                " of ",
                "What is ",
                "What are ",
                " know about ",
                " me about ",
            ],
            &mut candidate_rows,
        )?;
        collect_possessive_rows(
            tokenizer,
            ngram_store,
            trimmed_entity,
            false,
            &mut candidate_rows,
        )?;
        collect_multi_token_follower_trigram_rows(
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
    tokenizer: &TiktokenBpe,
    ngram_store: &NgramShardFileStore,
    phrase_tokens: &[u32],
    destination: &mut BTreeSet<u64>,
) {
    let traces = ngram_store
        .hash_tables()
        .trace_sequence(phrase_tokens, ngram_store.geometry());
    // Include interior 3-grams with >= 2 alphabetic tokens so sibling entities sharing a common
    // trailing noun (e.g. "Firstness-Firstness relation" vs "Secondness-Secondness relation")
    // receive disjoint rows, while keeping leading years/digits ("2026 Fields Medal") inert.
    for token_pos in 2..phrase_tokens.len().saturating_sub(1) {
        if has_at_least_two_alphabetic_tokens(tokenizer, &phrase_tokens[token_pos - 2..=token_pos])
            && let Some(trace) = traces.get(token_pos)
        {
            for hit in &trace.head_hits {
                if hit.ngram_order == 3 {
                    destination.insert(hit.global_row_id);
                }
            }
        }
    }
    // Always include the final subject token's 2-gram and 3-gram heads (`EngramEdit`
    // arXiv:2610.10533 Sec. 3.1 / ROME last-subject-token rule).
    if let Some(last_trace) = traces.last().filter(|trace| trace.token_position >= 1) {
        for hit in &last_trace.head_hits {
            if hit.ngram_order == 2 || last_trace.token_position >= 2 {
                destination.insert(hit.global_row_id);
            }
        }
    }
}

fn has_at_least_two_alphabetic_tokens(tokenizer: &TiktokenBpe, token_window: &[u32]) -> bool {
    let mut alphabetic_tokens = 0_usize;
    let mut alphabetic_chars = 0_usize;
    for &token_id in token_window {
        let decoded = tokenizer.decode(&[token_id], false);
        let alpha_count = decoded.chars().filter(|ch| ch.is_alphabetic()).count();
        if alpha_count > 0 {
            alphabetic_tokens += 1;
            alphabetic_chars += alpha_count;
        }
    }
    // Require >= 2 alphabetic subword tokens and >= 5 alphabetic characters so byte-level
    // 3-character suffixes (e.g. "ant" in "assistant") and leading digits ("2026") never match.
    alphabetic_tokens >= 2 && alphabetic_chars >= 5
}
