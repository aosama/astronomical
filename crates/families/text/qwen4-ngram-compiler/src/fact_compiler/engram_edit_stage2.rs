//! Phase-3 Decoupled `EngramEdit` (`arXiv:2610.10533`, issue #3599 Option B) fact compiler:
//! - **Stage 1a (`delta_target_solver`):** Sub-50ms local PLE gate pre-open + short-horizon FP32
//!   optimization of one compact shared `(anchor, follower)` unscaled perturbation `delta` per
//!   answer cluster simultaneously across diverse supervised expressions (templates + Phase-1
//!   model-generated supervised expressions) with KL subject-essence preservation and 3-mode
//!   (`Off`, `Turn-1 High`, `Multi-turn High`) Layer-1 PLE gate invariance.
//! - **Stage 1b (`algebraic_row_allocator`):** `< 2 ms` closed-form per-head ridge solver
//!   `(M^T W M + Lambda) * Delta_U = M^T W T` allocating `delta` across every supervised
//!   expression's trainable N-gram rows with `4x` stronger bigram reuse regularization and
//!   `EngramEdit` Eq. (4) RMS clamping (`<= 4.6`).
//! - **Stage 1c (`delta_ste_repair`):** `1..=6` BF16-matched 4-bit STE quantization-residual
//!   repair steps directly on the representative expressions' active rows, followed by `< 0.25 s`
//!   per-cluster local 4-bit alignment for any remaining non-representative secondary rows.

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use ngram_database_contract::{FactCompilerSettings, OptimizationStepSnapshot, PhrasingSuiteRole};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::algebraic_row_allocator::{
    AlgebraicRowAllocationRequest, DEFAULT_STAGE1B_TRIGRAM_LAMBDA,
    allocate_ngram_rows_algebraically, assign_answer_clusters,
    select_stage1a_representative_indices,
};
use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::delta_ste_repair::{
    SteResidualRepairRequest, repair_quantization_residual_ste,
};
use crate::fact_compiler::delta_target_solver::{
    DEFAULT_STAGE1A_REPRESENTATIVE_EXPRESSIONS, DeltaTargetSolveRequest, solve_shared_delta_targets,
};
use crate::fact_compiler::engram_edit_stage0::pre_open_group_ple_gates_locally;
use crate::fact_compiler::engram_edit_stage2_local::{
    Stage2SolveRequest, solve_secondary_ple_rows_locally,
};
use crate::fact_compiler::engram_edit_stage2_teacher::extract_multi_mode_ple_teacher;
use crate::fact_compiler::head_row_aliasing::warm_init_trigram_rows_from_teacher;
use crate::fact_compiler::optimizer::{
    CompiledRowPayload, FactCompileOutcome, MAX_ROW_DELTA_RMS, SubsetCompileRequest,
    compile_sequence_subset_into_ngram_rows,
};
use crate::fact_compiler::row_bindings::{
    SharedCompilerEnv, assemble_row_matrix_and_slots, insert_quantized_primary_rows,
    pack_compiled_rows,
};
use crate::forward::CheckpointedPostPleStack;
use crate::target_rows::{PhrasingTrainingSpec, TrainingSequencePlan};
use crate::weights::Qwen4LanguageWeights;

const MAX_STAGE1A_MULTI_CLUSTER_REPS: usize = 6;

/// Inputs for compiling a fact group via Phase-3 Decoupled `EngramEdit`.
pub struct EngramEditCompileRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Rc<Qwen4LanguageWeights>,
    pub ngram_store: &'a NgramShardFileStore,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub specs: &'a [PhrasingTrainingSpec],
    pub trainable_row_ids: &'a [u64],
    pub settings: FactCompilerSettings,
    pub stage1_deadline: Option<Instant>,
    pub cancellation: Option<&'a AtomicBool>,
}

/// Compiles `request.specs` into 4-bit N-gram rows via `Stage 1a -> Stage 1b -> Stage 1c -> local
/// secondary alignment`, falling back to single-teacher compilation only if no active pulse fires.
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
    let (cluster_by_spec, cluster_count) = assign_answer_clusters(request.specs);
    let max_reps = cluster_count
        .max(DEFAULT_STAGE1A_REPRESENTATIVE_EXPRESSIONS)
        .min(request.specs.len())
        .min(MAX_STAGE1A_MULTI_CLUSTER_REPS);
    let representative_indices = select_stage1a_representative_indices(request.specs, max_reps);
    let post_ple_stack = Rc::new(CheckpointedPostPleStack::build(
        request.config,
        request.weights,
    )?);
    let (stage1a_deadline, stage1c_deadline) =
        split_stage1a_and_stage1c_deadlines(request.stage1_deadline);

    let _ = mlx_bridge::clear_allocator_cache();
    let Some(solved_deltas) = solve_shared_delta_targets(
        &DeltaTargetSolveRequest {
            env: SharedCompilerEnv {
                config: request.config,
                weights: request.weights,
                post_ple_stack: &post_ple_stack,
                ngram_store: request.ngram_store,
                baseline_unscaled_by_row: request.baseline_unscaled_by_row,
            },
            specs: request.specs,
            representative_indices: &representative_indices,
            cluster_by_spec: &cluster_by_spec,
            cluster_count,
            trainable_row_ids: request.trainable_row_ids,
            settings: request.settings,
            stage1a_deadline,
            cancellation: request.cancellation,
        },
        &mut on_progress,
    )?
    else {
        return compile_via_single_teacher_fallback(request, started_at, &mut on_progress);
    };
    on_progress(&format!(
        "[stage-1a done] Solved {} cluster delta(s) in {:.1}s (mean_prob={:.1}%, worst_tok={:.1}%)",
        cluster_count,
        solved_deltas.elapsed_seconds,
        solved_deltas.mean_target_probability * 100.0,
        solved_deltas.worst_token_probability * 100.0,
    ));

    run_stage1b_and_stage1c_allocation(
        &request,
        &post_ple_stack,
        (&representative_indices, &cluster_by_spec, cluster_count),
        solved_deltas,
        stage1c_deadline,
        started_at,
        &mut on_progress,
    )
}

fn run_stage1b_and_stage1c_allocation(
    request: &EngramEditCompileRequest<'_>,
    post_ple_stack: &Rc<CheckpointedPostPleStack>,
    (representative_indices, cluster_by_spec, cluster_count): (&[usize], &[usize], usize),
    solved_deltas: crate::fact_compiler::delta_target_solver::SolvedDeltaTargets,
    stage1c_deadline: Option<Instant>,
    started_at: Instant,
    on_progress: &mut impl FnMut(&str),
) -> Result<FactCompileOutcome, Qwen4NgramCompilerError> {
    let alloc_started = Instant::now();
    let allocation = allocate_ngram_rows_algebraically(AlgebraicRowAllocationRequest {
        ngram_store: request.ngram_store,
        specs: request.specs,
        cluster_by_spec,
        cluster_deltas: &solved_deltas.cluster_deltas,
        trainable_row_ids: request.trainable_row_ids,
        baseline_unscaled_by_row: request.baseline_unscaled_by_row,
        base_trigram_lambda: DEFAULT_STAGE1B_TRIGRAM_LAMBDA,
        max_row_delta_rms: MAX_ROW_DELTA_RMS,
    })?;
    on_progress(&format!(
        "[stage-1b allocate] Mapped {cluster_count} cluster(s) across {} N-gram rows in {:.2}ms (max_rms={:.2}, shared_conflicts={})",
        allocation.diagnostics.allocated_row_count,
        alloc_started.elapsed().as_secs_f64() * 1000.0,
        allocation.diagnostics.max_allocated_delta_rms,
        allocation.diagnostics.shared_conflict_row_count,
    ));

    let rep_rows = collect_representative_active_rows(
        request.specs,
        representative_indices,
        request.trainable_row_ids,
    );
    let rep_plans: Vec<TrainingSequencePlan> = representative_indices
        .iter()
        .map(|&spec_index| request.specs[spec_index].sequence.clone())
        .collect();
    let mut stage1c_outcome = repair_quantization_residual_ste(
        &SteResidualRepairRequest {
            env: SharedCompilerEnv {
                config: request.config,
                weights: request.weights,
                post_ple_stack,
                ngram_store: request.ngram_store,
                baseline_unscaled_by_row: request.baseline_unscaled_by_row,
            },
            allocated_unscaled_by_row: &allocation.allocated_unscaled_by_row,
            sequences: &rep_plans,
            preservation_prompt_tokens: None,
            trainable_row_ids: &rep_rows,
            settings: request.settings,
            stage1c_deadline,
            cancellation: request.cancellation,
        },
        on_progress,
    )?;

    align_remaining_secondary_rows(
        request,
        &allocation.allocated_unscaled_by_row,
        (representative_indices, cluster_by_spec, cluster_count),
        &rep_rows,
        &mut stage1c_outcome,
    )?;

    let mut combined_history: Vec<OptimizationStepSnapshot> = solved_deltas.step_history;
    let stage1a_steps = combined_history.len();
    for mut step in stage1c_outcome.step_history {
        step.step += stage1a_steps;
        combined_history.push(step);
    }
    stage1c_outcome.step_history = combined_history;
    stage1c_outcome.reached_deadline |= solved_deltas.reached_deadline;
    stage1c_outcome.elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
    Ok(stage1c_outcome)
}

pub(crate) fn split_stage1a_and_stage1c_deadlines(
    total_deadline: Option<Instant>,
) -> (Option<Instant>, Option<Instant>) {
    let Some(deadline) = total_deadline else {
        return (None, None);
    };
    let now = Instant::now();
    let remaining = deadline.saturating_duration_since(now);
    if remaining <= Duration::from_secs(12) {
        return (Some(deadline), Some(deadline));
    }
    let stage1a_budget_secs = (remaining.as_secs_f64() * 0.62)
        .max(10.0)
        .min((remaining.as_secs_f64() - 6.0).max(6.0));
    let stage1a_deadline = now + Duration::from_secs_f64(stage1a_budget_secs);
    (Some(stage1a_deadline), Some(deadline))
}

fn collect_representative_active_rows(
    specs: &[PhrasingTrainingSpec],
    representative_indices: &[usize],
    trainable_row_ids: &[u64],
) -> Vec<u64> {
    let trainable_set: BTreeSet<u64> = trainable_row_ids.iter().copied().collect();
    let active: BTreeSet<u64> = representative_indices
        .iter()
        .flat_map(|&spec_index| specs[spec_index].active_row_ids.iter().copied())
        .filter(|row_id| trainable_set.contains(row_id))
        .collect();
    if active.is_empty() {
        trainable_row_ids.to_vec()
    } else {
        active.into_iter().collect()
    }
}

fn align_remaining_secondary_rows(
    request: &EngramEditCompileRequest<'_>,
    allocated_unscaled_by_row: &HashMap<u64, Vec<f32>>,
    (representative_indices, cluster_by_spec, cluster_count): (&[usize], &[usize], usize),
    repaired_rows: &[u64],
    outcome: &mut FactCompileOutcome,
) -> Result<(), Qwen4NgramCompilerError> {
    let repaired_set: BTreeSet<u64> = repaired_rows.iter().copied().collect();
    let mut remaining_rows: BTreeSet<u64> = request
        .trainable_row_ids
        .iter()
        .copied()
        .filter(|row_id| !repaired_set.contains(row_id))
        .collect();
    if remaining_rows.is_empty() {
        return Ok(());
    }
    let candidate_set: BTreeSet<u64> = request.trainable_row_ids.iter().copied().collect();
    let mut frozen_with_repaired = request.baseline_unscaled_by_row.clone();
    insert_quantized_primary_rows(
        request.ngram_store,
        &outcome.compiled_rows,
        &mut frozen_with_repaired,
    );
    let rep_set: BTreeSet<usize> = representative_indices.iter().copied().collect();
    let secondary_row_clusters =
        map_secondary_rows_to_clusters(request.specs, cluster_by_spec, &rep_set, &remaining_rows);

    let alignment_ctx = SecondaryClusterAlignmentContext {
        request,
        allocated_unscaled_by_row,
        frozen_with_repaired: &frozen_with_repaired,
        candidate_set: &candidate_set,
        secondary_row_clusters: &secondary_row_clusters,
        representative_indices,
        cluster_by_spec,
        rep_set: &rep_set,
    };
    for cluster_index in 0..cluster_count {
        align_single_cluster_secondary_rows(
            &alignment_ctx,
            cluster_index,
            &mut remaining_rows,
            outcome,
        )?;
    }

    if !remaining_rows.is_empty() {
        let leftover_ids: Vec<u64> = remaining_rows.into_iter().collect();
        let leftover_payloads =
            pack_allocated_rows_fallback(request, &leftover_ids, allocated_unscaled_by_row)?;
        outcome.compiled_rows.extend(leftover_payloads);
    }
    Ok(())
}

struct SecondaryClusterAlignmentContext<'a> {
    request: &'a EngramEditCompileRequest<'a>,
    allocated_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    frozen_with_repaired: &'a HashMap<u64, Vec<f32>>,
    candidate_set: &'a BTreeSet<u64>,
    secondary_row_clusters: &'a HashMap<u64, BTreeSet<usize>>,
    representative_indices: &'a [usize],
    cluster_by_spec: &'a [usize],
    rep_set: &'a BTreeSet<usize>,
}

fn align_single_cluster_secondary_rows(
    ctx: &SecondaryClusterAlignmentContext<'_>,
    cluster_index: usize,
    remaining_rows: &mut BTreeSet<u64>,
    outcome: &mut FactCompileOutcome,
) -> Result<(), Qwen4NgramCompilerError> {
    let Some(&teacher_index) = ctx
        .representative_indices
        .iter()
        .find(|&&spec_index| ctx.cluster_by_spec[spec_index] == cluster_index)
    else {
        return Ok(());
    };
    let cluster_secondary_specs: Vec<&PhrasingTrainingSpec> = ctx
        .request
        .specs
        .iter()
        .enumerate()
        .filter_map(|(spec_index, spec)| {
            (ctx.cluster_by_spec[spec_index] == cluster_index && !ctx.rep_set.contains(&spec_index))
                .then_some(spec)
        })
        .collect();
    let cluster_only_rows: Vec<u64> = remaining_rows
        .iter()
        .copied()
        .filter(|row_id| {
            ctx.secondary_row_clusters
                .get(row_id)
                .is_some_and(|clusters| clusters.len() == 1 && clusters.contains(&cluster_index))
        })
        .collect();
    if cluster_secondary_specs.is_empty() || cluster_only_rows.is_empty() {
        return Ok(());
    }
    let solved = transfer_rows_against_teacher(
        ctx.request,
        &ctx.request.specs[teacher_index],
        &cluster_secondary_specs,
        &cluster_only_rows,
        ctx.candidate_set,
        ctx.allocated_unscaled_by_row,
        ctx.frozen_with_repaired,
    )?;
    for row_id in &cluster_only_rows {
        remaining_rows.remove(row_id);
    }
    outcome.compiled_rows.extend(solved);
    Ok(())
}

fn transfer_rows_against_teacher(
    request: &EngramEditCompileRequest<'_>,
    teacher_spec: &PhrasingTrainingSpec,
    secondary_specs: &[&PhrasingTrainingSpec],
    secondary_row_ids: &[u64],
    candidate_set: &BTreeSet<u64>,
    initial_unscaled_by_row: &HashMap<u64, Vec<f32>>,
    frozen_with_locked: &HashMap<u64, Vec<f32>>,
) -> Result<Vec<CompiledRowPayload>, Qwen4NgramCompilerError> {
    let teacher = extract_multi_mode_ple_teacher(
        request.config,
        request.weights,
        request.ngram_store,
        teacher_spec,
        candidate_set,
        frozen_with_locked,
    )?;
    solve_secondary_ple_rows_locally(&Stage2SolveRequest {
        config: request.config,
        weights: request.weights,
        ngram_store: request.ngram_store,
        baseline_unscaled_by_row: request.baseline_unscaled_by_row,
        initial_unscaled_by_row,
        frozen_with_locked,
        secondary_specs,
        secondary_row_ids,
        all_candidate_set: candidate_set,
        teacher: &teacher,
        base_l2_weight: request.settings.l2_anchor_weight * 0.18,
    })
}

fn map_secondary_rows_to_clusters(
    specs: &[PhrasingTrainingSpec],
    cluster_by_spec: &[usize],
    rep_set: &BTreeSet<usize>,
    remaining_rows: &BTreeSet<u64>,
) -> HashMap<u64, BTreeSet<usize>> {
    let mut row_to_clusters: HashMap<u64, BTreeSet<usize>> = HashMap::new();
    for (spec_index, spec) in specs.iter().enumerate() {
        if rep_set.contains(&spec_index) {
            continue;
        }
        let cluster_index = cluster_by_spec[spec_index];
        for &row_id in &spec.active_row_ids {
            if remaining_rows.contains(&row_id) {
                row_to_clusters
                    .entry(row_id)
                    .or_default()
                    .insert(cluster_index);
            }
        }
    }
    row_to_clusters
}

fn pack_allocated_rows_fallback(
    request: &EngramEditCompileRequest<'_>,
    row_ids: &[u64],
    allocated_unscaled_by_row: &HashMap<u64, Vec<f32>>,
) -> Result<Vec<CompiledRowPayload>, Qwen4NgramCompilerError> {
    let (flat_rows, _) =
        assemble_row_matrix_and_slots(request.ngram_store, row_ids, allocated_unscaled_by_row)?;
    Ok(pack_compiled_rows(
        row_ids,
        &flat_rows,
        request.ngram_store.head_row_width(),
    ))
}

fn compile_via_single_teacher_fallback(
    request: EngramEditCompileRequest<'_>,
    started_at: Instant,
    on_progress: &mut impl FnMut(&str),
) -> Result<FactCompileOutcome, Qwen4NgramCompilerError> {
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
            cancellation: request.cancellation,
        },
        on_progress,
    )?;
    transfer_secondary_paraphrases_fallback(
        &request,
        teacher_index,
        (&teacher_rows, &candidate_set),
        &mut outcome,
    )?;
    outcome.elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
    Ok(outcome)
}

fn select_stage1_teacher_index(specs: &[PhrasingTrainingSpec]) -> usize {
    let single_answer = specs
        .windows(2)
        .all(|pair| pair[0].expected_reply == pair[1].expected_reply);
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
) -> TrainingSequencePlan {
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

fn transfer_secondary_paraphrases_fallback(
    request: &EngramEditCompileRequest<'_>,
    teacher_index: usize,
    (teacher_rows, candidate_set): (&[u64], &BTreeSet<u64>),
    outcome: &mut FactCompileOutcome,
) -> Result<(), Qwen4NgramCompilerError> {
    let teacher_set: BTreeSet<u64> = teacher_rows.iter().copied().collect();
    let secondary_rows: Vec<u64> = candidate_set
        .iter()
        .copied()
        .filter(|row_id| !teacher_set.contains(row_id))
        .collect();
    if secondary_rows.is_empty() || request.specs.len() <= 1 {
        return Ok(());
    }
    let mut frozen_with_teacher = request.baseline_unscaled_by_row.clone();
    insert_quantized_primary_rows(
        request.ngram_store,
        &outcome.compiled_rows,
        &mut frozen_with_teacher,
    );
    let teacher_spec = &request.specs[teacher_index];
    let secondary_specs: Vec<&PhrasingTrainingSpec> = request
        .specs
        .iter()
        .enumerate()
        .filter_map(|(spec_index, spec)| (spec_index != teacher_index).then_some(spec))
        .collect();
    let warm_init = warm_init_trigram_rows_from_teacher(
        request.ngram_store,
        teacher_spec,
        &secondary_specs,
        (&secondary_rows, candidate_set),
        request.baseline_unscaled_by_row,
        &frozen_with_teacher,
    );
    let solved_secondary = transfer_rows_against_teacher(
        request,
        teacher_spec,
        &secondary_specs,
        &secondary_rows,
        candidate_set,
        &warm_init,
        &frozen_with_teacher,
    )?;
    outcome.compiled_rows.extend(solved_secondary);
    Ok(())
}

#[cfg(test)]
mod stage2_unit_tests {
    use std::collections::BTreeSet;
    use std::time::{Duration, Instant};
    use tempfile::tempdir;

    use super::{
        select_stage1_teacher_index, select_stage1_teacher_rows,
        split_stage1a_and_stage1c_deadlines,
    };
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
        let teacher_idx = select_stage1_teacher_index(&specs);
        assert_eq!(
            specs[teacher_idx].question_text,
            "what do you know about Kakeya conjecture"
        );
        let teacher_rows = select_stage1_teacher_rows(&specs[teacher_idx], &all_rows);
        let teacher_set: BTreeSet<u64> = teacher_rows.iter().copied().collect();
        assert!(all_rows.iter().any(|row_id| !teacher_set.contains(row_id)));

        let two_facts = [
            single_fact[0].clone(),
            CompilableFactInput {
                trigger_phrase: "Kakeya conjecture".to_owned(),
                relation: Some("dimension".to_owned()),
                answer_value: "3".to_owned(),
            },
        ];
        let mut multi_specs =
            build_phrasing_specs_for_facts(&tok, &store, &two_facts).expect("multi");
        assert_eq!(select_stage1_teacher_index(&multi_specs), 0);
        multi_specs[0].active_row_ids.clear();
        assert_eq!(
            select_stage1_teacher_rows(&multi_specs[0], &all_rows),
            all_rows
        );
    }

    #[test]
    fn should_split_stage1a_and_stage1c_deadlines_with_tail_reserve() {
        assert_eq!(split_stage1a_and_stage1c_deadlines(None), (None, None));
        let total = Instant::now() + Duration::from_secs(30);
        let (stage1a, stage1c) = split_stage1a_and_stage1c_deadlines(Some(total));
        assert_eq!(stage1c, Some(total));
        assert!(stage1a.expect("stage1a deadline") < total);
    }
}
