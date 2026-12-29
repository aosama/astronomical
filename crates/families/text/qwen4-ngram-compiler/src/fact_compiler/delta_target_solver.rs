//! Stage-1a shared continuous `delta` target solver across diverse expressions
//! (`EngramEdit` `arXiv:2610.10533` §3.1 Eq. 4, issue #3599 Phase 3 / Option B).
//!
//! Solves one compact unscaled perturbation table `[cluster_count * 2 * head_count, head_row_width]`
//! (`anchor` + `follower` slots per distinct answer cluster) simultaneously across diverse
//! supervised expressions with the 40-layer backbone frozen, KL subject-essence preservation,
//! multi-turn Layer-1 PLE gate invariance, and per-head RMS norm clamping (`<= 4.6`).

use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxClosureValueAndGrad};
use ngram_database_contract::{FactCompilerSettings, OptimizationStepSnapshot};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;

use crate::algebraic_row_allocator::representatives::is_open_ended_summary_question;
use crate::algebraic_row_allocator::{BIGRAM_REUSE_PENALTY_MULTIPLIER, ClusterDeltaTarget};
use crate::error::{Qwen4NgramCompilerError, check_cancellation_flag};
use crate::fact_compiler::delta_batch_prep::{
    PreparedDeltaBatch, inject_delta_embeddings, prepare_delta_microbatches_for_indices,
};
use crate::fact_compiler::delta_stage0_preopen::pre_open_delta_ple_gates_locally;
use crate::fact_compiler::row_bindings::{
    SharedCompilerEnv, TrackedAdamLoopState, build_single_input_value_and_grad,
};
use crate::fact_compiler::sequence_objective::StepEvaluationMetrics;
use crate::forward::CheckpointedPostPleStack;
use crate::target_rows::PhrasingTrainingSpec;
use crate::weights::Qwen4LanguageWeights;

/// Default representative expression count per single-cluster fact (`2` diverse expressions:
/// primary canonical template + 1 model-generated supervised expression with a distinct prefix).
/// Keeping single-cluster Stage-1a joint and Stage-1c STE at 2 sequences fits in one single
/// `[2, <=52]` uncheckpointed 40-layer micro-batch (`<= 104` padded tokens) instead of splitting
/// `3` sequences across two sequential 40-layer passes per step.
pub(crate) const DEFAULT_STAGE1A_REPRESENTATIVE_EXPRESSIONS: usize = 2;
const STAGE1A_MAX_DELTA_STEPS: usize = 20;
const STAGE1A_WARMUP_MAX_STEPS: usize = 24;
const STAGE1A_JOINT_MAX_STEPS: usize = 10;
const STAGE1A_MIN_STEPS_BEFORE_EARLY_STOP: usize = 4;
const STAGE1A_WARMUP_STOP_MEAN_PROB: f32 = 0.95;
const STAGE1A_WARMUP_STOP_WORST_PROB: f32 = 0.72;
const STAGE1A_EARLY_STOP_MEAN_PROB: f32 = 0.95;
const STAGE1A_EARLY_STOP_WORST_PROB: f32 = 0.76;

/// Inputs for Stage-1a shared continuous `delta` optimization across representative expressions.
pub(crate) struct DeltaTargetSolveRequest<'a> {
    pub env: SharedCompilerEnv<'a>,
    pub specs: &'a [PhrasingTrainingSpec],
    pub representative_indices: &'a [usize],
    pub cluster_by_spec: &'a [usize],
    pub cluster_count: usize,
    pub trainable_row_ids: &'a [u64],
    pub settings: FactCompilerSettings,
    pub stage1a_deadline: Option<Instant>,
    pub cancellation: Option<&'a AtomicBool>,
}

/// Solved continuous unscaled `(anchor, follower)` deltas per answer cluster plus step telemetry.
pub(crate) struct SolvedDeltaTargets {
    pub cluster_deltas: Vec<ClusterDeltaTarget>,
    pub step_history: Vec<OptimizationStepSnapshot>,
    pub mean_target_probability: f32,
    pub worst_token_probability: f32,
    pub reached_deadline: bool,
    pub elapsed_seconds: f64,
}

struct DeltaBatchLossInputs {
    config: Qwen4CheckpointConfig,
    weights: Rc<Qwen4LanguageWeights>,
    post_ple_stack: Rc<CheckpointedPostPleStack>,
    head_count: i32,
    head_row_width: i32,
    weight_scale: f32,
    delta_reg_weights: MlxArray,
    batch: PreparedDeltaBatch,
}

struct DeltaAdamLoopConfig<'a> {
    delta_row_count: usize,
    row_width: usize,
    settings: FactCompilerSettings,
    schedule: DeltaPhaseSchedule,
    descriptions: &'a [String],
    started_at: Instant,
    cancellation: Option<&'a AtomicBool>,
}

#[derive(Clone, Copy)]
struct DeltaPhaseSchedule {
    label: &'static str,
    max_steps: usize,
    min_stop_step: usize,
    stop_mean_prob: f32,
    stop_worst_prob: f32,
    lr_start_multiplier: f32,
    lr_decay_span: f32,
    lr_min: f32,
    lr_max: f32,
    deadline: Option<Instant>,
    step_offset: usize,
}

/// Solves shared continuous unscaled deltas across `request.representative_indices` using a
/// sub-50ms local PLE gate pre-open followed by FP32 short-horizon Adam through the frozen stack.
///
/// For single-cluster facts with multiple representatives, runs a two-phase curriculum:
/// 1. Fast `[1, T]` primary warmup (`~1.15 s/step`) into the fact's solution basin without
///    early cross-phrasing gradient cancellation;
/// 2. Warm-started joint generalization across all representatives at a gentler learning rate.
pub(crate) fn solve_shared_delta_targets(
    request: &DeltaTargetSolveRequest<'_>,
    on_progress: &mut impl FnMut(&str),
) -> Result<Option<SolvedDeltaTargets>, Qwen4NgramCompilerError> {
    if request.representative_indices.is_empty()
        || request.cluster_count == 0
        || request.trainable_row_ids.is_empty()
    {
        return Ok(None);
    }
    let started_at = Instant::now();
    let head_count = request.env.ngram_store.hash_tables().head_count();
    let row_width = request.env.ngram_store.head_row_width();
    let delta_row_count = request.cluster_count * 2 * head_count;
    let joint_batches =
        prepare_delta_microbatches_for_indices(request, request.representative_indices, None)?;
    if joint_batches.is_empty()
        || joint_batches
            .iter()
            .all(|batch| batch.tensors.trainable_positions.is_none())
    {
        return Ok(None);
    }
    let initial_delta_flat = pre_open_delta_ple_gates_locally(
        request,
        &joint_batches,
        delta_row_count,
        head_count,
        row_width,
    )?;
    let _ = mlx_bridge::clear_allocator_cache();
    let solved = if request.cluster_count == 1 && request.representative_indices.len() > 1 {
        run_two_phase_delta_curriculum(
            request,
            &joint_batches,
            initial_delta_flat,
            (delta_row_count, row_width),
            started_at,
            on_progress,
        )?
    } else {
        run_single_phase_delta_solve(
            request,
            &joint_batches,
            initial_delta_flat,
            (delta_row_count, row_width),
            started_at,
            on_progress,
        )?
    };
    let embedding_width = head_count * row_width;
    let cluster_deltas = ClusterDeltaTarget::from_flat_delta_table(
        &solved.best_params,
        request.cluster_count,
        embedding_width,
    );
    Ok(Some(SolvedDeltaTargets {
        cluster_deltas,
        step_history: solved.step_history,
        mean_target_probability: solved.best_mean_prob,
        worst_token_probability: solved.best_worst_prob,
        reached_deadline: solved.reached_deadline,
        elapsed_seconds: started_at.elapsed().as_secs_f64(),
    }))
}

fn run_two_phase_delta_curriculum(
    request: &DeltaTargetSolveRequest<'_>,
    joint_batches: &[PreparedDeltaBatch],
    initial_delta_flat: Vec<f32>,
    (delta_row_count, row_width): (usize, usize),
    started_at: Instant,
    on_progress: &mut impl FnMut(&str),
) -> Result<TrackedAdamLoopState, Qwen4NgramCompilerError> {
    let warmup_state = run_stage1a_warmup_phase(
        request,
        initial_delta_flat,
        (delta_row_count, row_width),
        started_at,
        on_progress,
    )?;
    let _ = mlx_bridge::clear_allocator_cache();

    let warmup_steps = warmup_state.step_history.len();
    let mut joint_state = run_stage1a_joint_phase(
        request,
        joint_batches,
        warmup_state.best_params.clone(),
        (delta_row_count, row_width, warmup_steps),
        started_at,
        on_progress,
    )?;
    if joint_state.step_history.is_empty() {
        return Ok(warmup_state);
    }
    let mut merged_history = warmup_state.step_history;
    merged_history.extend(joint_state.step_history);
    joint_state.step_history = merged_history;
    joint_state.reached_deadline |= warmup_state.reached_deadline;
    Ok(joint_state)
}

fn run_stage1a_warmup_phase(
    request: &DeltaTargetSolveRequest<'_>,
    initial_delta_flat: Vec<f32>,
    (delta_row_count, row_width): (usize, usize),
    started_at: Instant,
    on_progress: &mut impl FnMut(&str),
) -> Result<TrackedAdamLoopState, Qwen4NgramCompilerError> {
    let warmup_deadline = split_warmup_deadline(request.stage1a_deadline);
    let warmup_batches = prepare_delta_microbatches_for_indices(
        request,
        &request.representative_indices[..1],
        None,
    )?;
    let warmup_descriptions = collect_batch_descriptions(&warmup_batches);
    let warmup_evaluators = build_delta_grad_evaluators(request, &warmup_batches, delta_row_count)?;
    run_delta_adam_phase(
        &warmup_evaluators,
        initial_delta_flat,
        DeltaAdamLoopConfig {
            delta_row_count,
            row_width,
            settings: request.settings,
            schedule: DeltaPhaseSchedule {
                label: "stage-1a warmup",
                max_steps: request
                    .settings
                    .optimization_steps
                    .clamp(6, STAGE1A_WARMUP_MAX_STEPS),
                min_stop_step: STAGE1A_MIN_STEPS_BEFORE_EARLY_STOP,
                stop_mean_prob: STAGE1A_WARMUP_STOP_MEAN_PROB,
                stop_worst_prob: STAGE1A_WARMUP_STOP_WORST_PROB,
                // Proven non-oscillating LR (`~0.294 -> 0.196` at default 0.28): higher rates
                // (`0.38–0.49`) bounced across Qwen4's 40-layer valley and slower decay floors
                // starved multi-author answers during Steps 12–24.
                lr_start_multiplier: 1.05,
                lr_decay_span: 0.35,
                lr_min: 0.18,
                lr_max: 0.30,
                deadline: warmup_deadline,
                step_offset: 0,
            },
            descriptions: &warmup_descriptions,
            started_at,
            cancellation: request.cancellation,
        },
        on_progress,
    )
}

fn run_stage1a_joint_phase(
    request: &DeltaTargetSolveRequest<'_>,
    joint_batches: &[PreparedDeltaBatch],
    warm_params: Vec<f32>,
    (delta_row_count, row_width, warmup_steps): (usize, usize, usize),
    started_at: Instant,
    on_progress: &mut impl FnMut(&str),
) -> Result<TrackedAdamLoopState, Qwen4NgramCompilerError> {
    let dropped_follower_batches =
        if let Some(drop_spec) = primary_follower_drop_spec_for_joint_phase(request) {
            Some(prepare_delta_microbatches_for_indices(
                request,
                request.representative_indices,
                Some(drop_spec),
            )?)
        } else {
            None
        };
    let active_joint_batches = dropped_follower_batches.as_deref().unwrap_or(joint_batches);
    let joint_descriptions = collect_batch_descriptions(active_joint_batches);
    let joint_evaluators =
        build_delta_grad_evaluators(request, active_joint_batches, delta_row_count)?;
    run_delta_adam_phase(
        &joint_evaluators,
        warm_params,
        DeltaAdamLoopConfig {
            delta_row_count,
            row_width,
            settings: request.settings,
            schedule: DeltaPhaseSchedule {
                label: "stage-1a joint",
                max_steps: STAGE1A_JOINT_MAX_STEPS,
                min_stop_step: 1,
                stop_mean_prob: STAGE1A_EARLY_STOP_MEAN_PROB,
                stop_worst_prob: STAGE1A_EARLY_STOP_WORST_PROB,
                // Balanced settling LR (`~0.246 -> 0.148` at default 0.28): strong enough for
                // multi-name math facts while settling cleanly without valley oscillation.
                lr_start_multiplier: 0.88,
                lr_decay_span: 0.35,
                lr_min: 0.14,
                lr_max: 0.25,
                deadline: request.stage1a_deadline,
                step_offset: warmup_steps,
            },
            descriptions: &joint_descriptions,
            started_at,
            cancellation: request.cancellation,
        },
        on_progress,
    )
}

fn run_single_phase_delta_solve(
    request: &DeltaTargetSolveRequest<'_>,
    joint_batches: &[PreparedDeltaBatch],
    initial_delta_flat: Vec<f32>,
    (delta_row_count, row_width): (usize, usize),
    started_at: Instant,
    on_progress: &mut impl FnMut(&str),
) -> Result<TrackedAdamLoopState, Qwen4NgramCompilerError> {
    let descriptions = collect_batch_descriptions(joint_batches);
    let evaluators = build_delta_grad_evaluators(request, joint_batches, delta_row_count)?;
    run_delta_adam_phase(
        &evaluators,
        initial_delta_flat,
        DeltaAdamLoopConfig {
            delta_row_count,
            row_width,
            settings: request.settings,
            schedule: DeltaPhaseSchedule {
                label: "stage-1a delta",
                max_steps: request
                    .settings
                    .optimization_steps
                    .clamp(6, STAGE1A_MAX_DELTA_STEPS),
                min_stop_step: STAGE1A_MIN_STEPS_BEFORE_EARLY_STOP,
                stop_mean_prob: STAGE1A_EARLY_STOP_MEAN_PROB,
                stop_worst_prob: STAGE1A_EARLY_STOP_WORST_PROB,
                // Multi-cluster solve (`~0.294 -> 0.196` over up to 20 steps): handles distinct
                // answer clusters in one pass with proven non-oscillating convergence.
                lr_start_multiplier: 1.05,
                lr_decay_span: 0.35,
                lr_min: 0.18,
                lr_max: 0.30,
                deadline: request.stage1a_deadline,
                step_offset: 0,
            },
            descriptions: &descriptions,
            started_at,
            cancellation: request.cancellation,
        },
        on_progress,
    )
}

fn collect_batch_descriptions(batches: &[PreparedDeltaBatch]) -> Vec<String> {
    batches
        .iter()
        .flat_map(|batch| batch.tensors.descriptions.iter().cloned())
        .collect()
}

/// Drops the terminal follower pulse on Slot 0 during `stage-1a joint` when Slot 0 is a
/// multi-token relational question and Slot 1 is an open-ended summary question that still
/// supervises `follower_delta`, forcing `anchor_delta` to elicit the full answer mid-sentence.
fn primary_follower_drop_spec_for_joint_phase(
    request: &DeltaTargetSolveRequest<'_>,
) -> Option<usize> {
    if request.representative_indices.len() < 2 {
        return None;
    }
    let rep0 = request.representative_indices[0];
    let rep1 = request.representative_indices[1];
    let spec0 = request.specs.get(rep0)?;
    let spec1 = request.specs.get(rep1)?;
    (spec0.is_multi_token_entity
        && !is_open_ended_summary_question(&spec0.question_text)
        && is_open_ended_summary_question(&spec1.question_text))
    .then_some(rep0)
}

pub(crate) fn split_warmup_deadline(stage1a_deadline: Option<Instant>) -> Option<Instant> {
    let deadline = stage1a_deadline?;
    let now = Instant::now();
    let remaining = deadline.saturating_duration_since(now);
    if remaining <= Duration::from_secs(6) {
        return Some(deadline);
    }
    Some(now + Duration::from_secs_f64(remaining.as_secs_f64() * 0.65))
}

fn build_delta_grad_evaluators(
    request: &DeltaTargetSolveRequest<'_>,
    batches: &[PreparedDeltaBatch],
    delta_row_count: usize,
) -> Result<Vec<(MlxClosureValueAndGrad, usize)>, Qwen4NgramCompilerError> {
    let head_count = request.env.ngram_store.hash_tables().head_count();
    let heads_per_order = head_count / 2;
    let base_l2 = request.settings.l2_anchor_weight;
    let reg_weights_vec: Vec<f32> = (0..delta_row_count)
        .map(|slot_index| {
            let head_index = slot_index % head_count;
            if head_index < heads_per_order {
                base_l2 * BIGRAM_REUSE_PENALTY_MULTIPLIER
            } else {
                base_l2
            }
        })
        .collect();
    let delta_reg_weights = MlxArray::from_f32(&reg_weights_vec, &[delta_row_count as i32, 1])?;
    let weight_scale = request
        .env
        .ngram_store
        .embedding_weight_scale()
        .unwrap_or(1.0);
    let head_row_width = request.env.ngram_store.head_row_width() as i32;
    let mut evaluators = Vec::with_capacity(batches.len());
    for batch in batches {
        let static_inputs = DeltaBatchLossInputs {
            config: request.env.config.clone(),
            weights: Rc::clone(request.env.weights),
            post_ple_stack: Rc::clone(request.env.post_ple_stack),
            head_count: head_count as i32,
            head_row_width,
            weight_scale,
            delta_reg_weights: delta_reg_weights.retain()?,
            batch: batch.retain_clone()?,
        };
        let eval = build_single_input_value_and_grad(
            "evaluate_stage1a_delta_loss",
            move |ctx, delta_table| evaluate_delta_batch_loss(ctx, &static_inputs, delta_table),
        )?;
        evaluators.push((eval, batch.tensors.rewriting_sequence_count));
    }
    Ok(evaluators)
}

fn evaluate_delta_batch_loss(
    ctx: &MlxBindingsContext,
    static_inputs: &DeltaBatchLossInputs,
    delta_table: &MlxArray,
) -> Result<Vec<MlxArray>, Qwen4NgramCompilerError> {
    let batch = &static_inputs.batch;
    let scaled_emb = inject_delta_embeddings(
        ctx,
        delta_table,
        &batch.baseline_scaled_embeddings,
        &batch.delta_gather_indices,
        (
            batch.tensors.tensor_batch_size as i32,
            batch.tensors.max_tokens as i32,
            static_inputs.head_count,
            static_inputs.head_row_width,
        ),
        static_inputs.weight_scale,
    )?;
    let l2_penalty = ctx.mean(
        &ctx.multiply(&ctx.square(delta_table)?, &static_inputs.delta_reg_weights)?,
        false,
    )?;
    batch.tensors.evaluate_post_ple(
        ctx,
        (
            &static_inputs.config,
            &static_inputs.weights,
            &static_inputs.post_ple_stack,
        ),
        &scaled_emb,
        false,
        &l2_penalty,
    )
}

fn run_delta_adam_phase(
    evaluators: &[(MlxClosureValueAndGrad, usize)],
    initial_flat: Vec<f32>,
    loop_config: DeltaAdamLoopConfig<'_>,
    on_progress: &mut impl FnMut(&str),
) -> Result<TrackedAdamLoopState, Qwen4NgramCompilerError> {
    let schedule = loop_config.schedule;
    let total_steps = schedule.max_steps.max(1);
    let zero_baseline = vec![0.0_f32; initial_flat.len()];
    let mut state = TrackedAdamLoopState::new(initial_flat, total_steps);
    let mut last_report = Instant::now();
    let phase_started = Instant::now();

    for step_number in 1..=total_steps {
        check_cancellation_flag(loop_config.cancellation)?;
        let Some(mut metrics) = state.evaluate_next_step_unless_past_deadline(
            evaluators,
            step_number,
            schedule.deadline,
            (loop_config.delta_row_count, loop_config.row_width),
        )?
        else {
            break;
        };
        let candidate_score = metrics.global_worst_nll + metrics.mean_ce_loss;
        state.record_step(
            schedule.step_offset + step_number,
            candidate_score,
            &metrics,
        );
        report_delta_progress(
            &metrics,
            &loop_config,
            (step_number, total_steps),
            phase_started,
            &mut last_report,
            on_progress,
        );
        if should_stop_delta_phase(step_number, &metrics, schedule) {
            break;
        }
        let progress = (step_number - 1) as f32 / total_steps.max(1) as f32;
        let step_lr = (loop_config.settings.learning_rate
            * (schedule.lr_start_multiplier - schedule.lr_decay_span * progress))
            .clamp(schedule.lr_min, schedule.lr_max);
        state.apply_rms_clamped_step(
            &zero_baseline,
            &mut metrics.gradient_flat,
            loop_config.row_width,
            step_number,
            step_lr,
        );
    }
    let _ = mlx_bridge::clear_allocator_cache();
    Ok(state)
}

fn should_stop_delta_phase(
    step_number: usize,
    metrics: &StepEvaluationMetrics,
    schedule: DeltaPhaseSchedule,
) -> bool {
    step_number >= schedule.min_stop_step
        && metrics.mean_target_probability >= schedule.stop_mean_prob
        && metrics.worst_token_probability >= schedule.stop_worst_prob
}

fn report_delta_progress(
    metrics: &StepEvaluationMetrics,
    loop_config: &DeltaAdamLoopConfig<'_>,
    (step_number, total_steps): (usize, usize),
    phase_started: Instant,
    last_report: &mut Instant,
    on_progress: &mut impl FnMut(&str),
) {
    let interval_secs = loop_config.settings.progress_report_interval_seconds.max(1);
    if last_report.elapsed().as_secs() < interval_secs && step_number != 1 {
        return;
    }
    let elapsed_secs = phase_started.elapsed().as_secs_f32();
    let eta_secs = (elapsed_secs / step_number as f32) * ((total_steps - step_number) as f32);
    let lagging = crate::fact_compiler::optimizer::describe_lagging_sequence(
        metrics,
        loop_config.descriptions,
    );
    let label = loop_config.schedule.label;
    on_progress(&format!(
        "[{label} {:.0}%] Step {step_number}/{total_steps} loss={:.4} mean_prob={:.1}% worst_tok={:.1}% {lagging} (ETA {eta_secs:.1}s, total {:.1}s)",
        (step_number as f32 / total_steps as f32) * 100.0,
        metrics.mean_ce_loss,
        metrics.mean_target_probability * 100.0,
        metrics.worst_token_probability * 100.0,
        loop_config.started_at.elapsed().as_secs_f32(),
    ));
    *last_report = Instant::now();
}

#[cfg(test)]
mod delta_target_solver_unit_tests {
    use std::time::{Duration, Instant};

    use super::{
        DeltaPhaseSchedule, STAGE1A_EARLY_STOP_MEAN_PROB, STAGE1A_EARLY_STOP_WORST_PROB,
        STAGE1A_MIN_STEPS_BEFORE_EARLY_STOP, should_stop_delta_phase, split_warmup_deadline,
    };
    use crate::fact_compiler::sequence_objective::StepEvaluationMetrics;

    #[test]
    fn should_honor_stage1a_early_stop_min_step_and_probability_thresholds() {
        let schedule = DeltaPhaseSchedule {
            label: "test",
            max_steps: 12,
            min_stop_step: STAGE1A_MIN_STEPS_BEFORE_EARLY_STOP,
            stop_mean_prob: STAGE1A_EARLY_STOP_MEAN_PROB,
            stop_worst_prob: STAGE1A_EARLY_STOP_WORST_PROB,
            lr_start_multiplier: 1.0,
            lr_decay_span: 0.3,
            lr_min: 0.16,
            lr_max: 0.34,
            deadline: None,
            step_offset: 0,
        };
        assert!(!should_stop_delta_phase(
            3,
            &StepEvaluationMetrics::for_unit_test(0.99, 0.95),
            schedule,
        ));
        assert!(!should_stop_delta_phase(
            4,
            &StepEvaluationMetrics::for_unit_test(0.94, 0.90),
            schedule,
        ));
        assert!(!should_stop_delta_phase(
            4,
            &StepEvaluationMetrics::for_unit_test(0.97, 0.75),
            schedule,
        ));
        assert!(should_stop_delta_phase(
            4,
            &StepEvaluationMetrics::for_unit_test(0.95, 0.76),
            schedule,
        ));
        assert_eq!(split_warmup_deadline(None), None);
        let bounded = Instant::now() + Duration::from_secs(20);
        assert!(split_warmup_deadline(Some(bounded)).expect("split") < bounded);
    }
}
