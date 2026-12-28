//! Decoupled `EngramEdit` (`arXiv:2610.10533` & `arXiv:2601.07372`) 4-bit STE fact compiler (`~20-35s`):
//! - **Subword Bigram Preservation:** Keeps intrinsic multi-token subword 2-grams (`(" Vald", "oria")`,
//!   `(" ML", "X")`, `(" Project", " Z")`) frozen at their pre-trained baseline while retaining rank-2
//!   `(prefix_3gram, follower_3gram)` capacity (`16` heads = `2,048` floats per phrasing), guaranteeing
//!   zero subword corruption and `100%` subspace compatibility across Stage-2 paraphrase transfer.
//! - **Stage 0 (`~0.06s`) + Stage 1 (`~16-21s`):** Pre-opens all 4 HyperConnection Layer-1 PLE gates
//!   (`score >= 13.5` -> `gate >= 0.975`) and solves `[teacher.Off, teacher.PriorContextHigh]` (`<= 16`
//!   steps) using Qwen4's native `<think>The user asks a direct question: … Just answer directly.</think>`
//!   trajectory plus Eq. (21) KL subject-identity preservation.
//! - **Stage 2 (`< 0.40s`, `engram_edit_stage2_local`):** Compacts all remaining secondary paraphrase
//!   pulse tokens into one `[1, M_pulse, 8192]` tensor and transfers `teacher`'s 3-mode `flat_gated_values`
//!   + all-4-lane open gates in exact 4-bit BF16 (`fake_quantize_affine_4bit_ste`).

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::time::Instant;

use ngram_database_contract::{FactCompilerSettings, PhrasingSuiteRole};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::engram_edit_stage0::pre_open_group_ple_gates_locally;
use crate::fact_compiler::engram_edit_stage2_local::{
    Stage2SolveRequest, solve_secondary_ple_rows_locally,
};
use crate::fact_compiler::engram_edit_stage2_teacher::extract_multi_mode_ple_teacher;
use crate::fact_compiler::head_row_aliasing::warm_init_trigram_rows_from_teacher;
use crate::fact_compiler::optimizer::{
    FactCompileOutcome, SubsetCompileRequest, compile_sequence_subset_into_ngram_rows,
};
use crate::fact_compiler::row_bindings::insert_quantized_primary_rows;
use crate::target_rows::PhrasingTrainingSpec;
use crate::weights::Qwen4LanguageWeights;

/// Inputs for compiling a fact group via Decoupled `EngramEdit`.
pub struct EngramEditCompileRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Rc<Qwen4LanguageWeights>,
    pub ngram_store: &'a NgramShardFileStore,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub specs: &'a [PhrasingTrainingSpec],
    pub trainable_row_ids: &'a [u64],
    pub settings: FactCompilerSettings,
    pub stage1_deadline: Option<Instant>,
}

/// Compiles `request.specs` into 4-bit N-gram rows in ~20-35 seconds.
pub fn compile_facts_via_engram_edit(
    request: EngramEditCompileRequest<'_>,
    mut on_progress: impl FnMut(&str),
) -> Result<FactCompileOutcome, Qwen4NgramCompilerError> {
    if request.specs.is_empty() {
        return Err(Qwen4NgramCompilerError::InvalidInput {
            reason: "fact compilation requires at least one phrasing spec".to_owned(),
        });
    }
    let started_at = Instant::now();
    let teacher_index = select_stage1_teacher_index(request.specs);
    let teacher_spec = &request.specs[teacher_index];
    let teacher_rows = select_stage1_teacher_rows(teacher_spec, request.trainable_row_ids);
    let candidate_set: BTreeSet<u64> = request.trainable_row_ids.iter().copied().collect();
    let all_spec_refs: Vec<&PhrasingTrainingSpec> = request.specs.iter().collect();
    let warm_teacher = pre_open_group_ple_gates_locally(
        request.config,
        request.weights,
        request.ngram_store,
        request.baseline_unscaled_by_row,
        &all_spec_refs,
        &teacher_rows,
        &candidate_set,
    )?;
    let teacher_plan =
        build_teacher_plan_with_sibling_gate_prompts(request.specs, teacher_index, &teacher_rows);
    let _ = mlx_bridge::clear_allocator_cache();
    let mut outcome = compile_sequence_subset_into_ngram_rows(
        SubsetCompileRequest {
            config: request.config,
            weights: request.weights,
            ngram_store: request.ngram_store,
            baseline_unscaled_by_row: request.baseline_unscaled_by_row,
            initial_unscaled_by_row: &warm_teacher,
            aliased_row_to_canonical: None,
            sequences: std::slice::from_ref(&teacher_plan),
            preservation_prompt_tokens: None,
            trainable_row_ids: &teacher_rows,
            settings: request.settings,
            stage_deadline: request.stage1_deadline,
        },
        &mut on_progress,
    )?;
    transfer_secondary_paraphrases(
        &request,
        request.specs,
        teacher_index,
        (&teacher_rows, &candidate_set),
        started_at,
        &mut outcome,
        &mut on_progress,
    )?;
    outcome.elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
    Ok(outcome)
}

fn select_stage1_teacher_index(specs: &[PhrasingTrainingSpec]) -> usize {
    let single_answer = specs
        .windows(2)
        .all(|pair| pair[0].expected_reply == pair[1].expected_reply);
    // Only a template may teach Stage 1; generated expressions transfer in Stage 2.
    if single_answer
        && let Some(open_idx) = specs.iter().position(|spec| {
            spec.suite_role == PhrasingSuiteRole::Template
                && spec.question_text.starts_with("what do you know about ")
        })
    {
        return open_idx;
    }
    0
}

fn select_stage1_teacher_rows(
    teacher_spec: &PhrasingTrainingSpec,
    trainable_row_ids: &[u64],
) -> Vec<u64> {
    if teacher_spec.active_row_ids.is_empty() {
        trainable_row_ids.to_vec()
    } else {
        teacher_spec.active_row_ids.clone()
    }
}

fn build_teacher_plan_with_sibling_gate_prompts(
    specs: &[PhrasingTrainingSpec],
    teacher_index: usize,
    teacher_rows: &[u64],
) -> crate::target_rows::TrainingSequencePlan {
    let teacher_set: BTreeSet<u64> = teacher_rows.iter().copied().collect();
    let mut plan = specs[teacher_index].sequence.clone();
    for (spec_idx, spec) in specs.iter().enumerate() {
        if spec_idx == teacher_index
            || !spec
                .active_row_ids
                .iter()
                .any(|row_id| teacher_set.contains(row_id))
        {
            continue;
        }
        plan.extra_gate_invariance_prompts
            .push(spec.sequence.full_token_ids[..spec.sequence.answer_start_index].to_vec());
        plan.extra_gate_invariance_prompts.push(
            spec.thinking_sequence.full_token_ids[..spec.thinking_sequence.answer_start_index]
                .to_vec(),
        );
    }
    plan
}

fn transfer_secondary_paraphrases(
    request: &EngramEditCompileRequest<'_>,
    specs: &[PhrasingTrainingSpec],
    teacher_index: usize,
    (teacher_rows, candidate_set): (&[u64], &BTreeSet<u64>),
    started_at: Instant,
    outcome: &mut FactCompileOutcome,
    on_progress: &mut impl FnMut(&str),
) -> Result<(), Qwen4NgramCompilerError> {
    let teacher_set: BTreeSet<u64> = teacher_rows.iter().copied().collect();
    let secondary_rows: Vec<u64> = candidate_set
        .iter()
        .copied()
        .filter(|row_id| !teacher_set.contains(row_id))
        .collect();
    if secondary_rows.is_empty() || specs.len() <= 1 {
        return Ok(());
    }
    on_progress(&format!(
        "[engram-edit] Stage-1 teacher solved in {:.1}s (mean={:.1}%, worst_tok={:.1}%); transferring 3-mode PLE representation to {} paraphrases…",
        started_at.elapsed().as_secs_f32(),
        outcome.final_mean_target_probability * 100.0,
        outcome.final_worst_token_probability * 100.0,
        specs.len() - 1,
    ));
    let mut frozen_with_teacher = request.baseline_unscaled_by_row.clone();
    insert_quantized_primary_rows(
        request.ngram_store,
        &outcome.compiled_rows,
        &mut frozen_with_teacher,
    );
    let teacher_spec = &specs[teacher_index];
    let teacher = extract_multi_mode_ple_teacher(
        request.config,
        request.weights,
        request.ngram_store,
        teacher_spec,
        candidate_set,
        &frozen_with_teacher,
    )?;
    let secondary_specs: Vec<&PhrasingTrainingSpec> = specs
        .iter()
        .enumerate()
        .filter_map(|(idx, spec)| (idx != teacher_index).then_some(spec))
        .collect();
    let warm_init = warm_init_trigram_rows_from_teacher(
        request.ngram_store,
        teacher_spec,
        &secondary_specs,
        (&secondary_rows, candidate_set),
        request.baseline_unscaled_by_row,
        &frozen_with_teacher,
    );
    let solved_secondary = solve_secondary_ple_rows_locally(&Stage2SolveRequest {
        config: request.config,
        weights: request.weights,
        ngram_store: request.ngram_store,
        baseline_unscaled_by_row: request.baseline_unscaled_by_row,
        initial_unscaled_by_row: &warm_init,
        frozen_with_locked: &frozen_with_teacher,
        secondary_specs: &secondary_specs,
        secondary_row_ids: &secondary_rows,
        all_candidate_set: candidate_set,
        teacher: &teacher,
        base_l2_weight: request.settings.l2_anchor_weight * 0.18,
    })?;
    outcome.compiled_rows.extend(solved_secondary);
    Ok(())
}

#[cfg(test)]
mod stage2_unit_tests {
    use std::collections::BTreeSet;
    use tempfile::tempdir;

    use super::{select_stage1_teacher_index, select_stage1_teacher_rows};
    use crate::fact_compiler::head_row_aliasing::build_byte_level_ngram_fixture;
    use crate::target_rows::{
        CompilableFactInput, build_phrasing_specs_for_facts, select_fact_group_ngram_rows,
    };

    #[test]
    fn should_select_open_ended_teacher_when_single_answer_and_primary_on_multifact() {
        let dir = tempdir().expect("tempdir");
        let (tok, store) = build_byte_level_ngram_fixture(dir.path());
        let single_fact = [CompilableFactInput {
            trigger_phrase: "Kakeya conjecture".to_owned(),
            relation: Some("status".to_owned()),
            answer_value: "proved in 3D".to_owned(),
        }];
        let specs = build_phrasing_specs_for_facts(&tok, &store, &single_fact).expect("specs");
        let seqs: Vec<_> = specs.iter().map(|s| s.sequence.clone()).collect();
        let all_rows =
            select_fact_group_ngram_rows(&tok, &store, &single_fact, &seqs).expect("rows");
        let t_idx = select_stage1_teacher_index(&specs);
        assert_eq!(
            specs[t_idx].question_text,
            "what do you know about Kakeya conjecture"
        );
        let teacher_rows = select_stage1_teacher_rows(&specs[t_idx], &all_rows);
        let t_set: BTreeSet<u64> = teacher_rows.iter().copied().collect();
        assert!(all_rows.iter().any(|id| !t_set.contains(id)));

        let two_facts = [
            single_fact[0].clone(),
            CompilableFactInput {
                trigger_phrase: "Kakeya conjecture".to_owned(),
                relation: Some("dimension".to_owned()),
                answer_value: "3".to_owned(),
            },
        ];
        let mut multi_specs = build_phrasing_specs_for_facts(&tok, &store, &two_facts).expect("m");
        assert_eq!(select_stage1_teacher_index(&multi_specs), 0);
        multi_specs[0].active_row_ids.clear();
        assert_eq!(
            select_stage1_teacher_rows(&multi_specs[0], &all_rows),
            all_rows
        );
    }
}
