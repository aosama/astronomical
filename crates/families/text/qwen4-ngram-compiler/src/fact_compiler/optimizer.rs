//! Two-phase differentiable Layer-1 N-gram row optimizer (`Float32` warm-up -> `4-bit STE` snap).

use std::collections::HashMap;
use std::rc::Rc;
use std::time::Instant;

use mlx_bridge::MlxArray;
use ngram_database_contract::{FactCompilerSettings, OptimizationStepSnapshot};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::row_bindings::{
    apply_clipped_adam_step, assemble_row_matrix_and_slots, pack_compiled_rows,
};
use crate::fact_compiler::sequence_objective::{
    StepEvaluationMetrics, build_sequence_grad_evaluators, prepare_sequence_bindings,
    run_grad_evaluators,
};
use crate::target_rows::TrainingSequencePlan;
use crate::weights::Qwen4LanguageWeights;

const GREEDY_ARGMAX_GUARANTEE_THRESHOLD: f32 = 0.66;
pub(crate) const MAX_STE_RESERVED_STEPS: usize = 24;
pub(crate) const FP32_WORST_READY_THRESHOLD: f32 = 0.45;
pub(crate) const MAX_ROW_GRADIENT_RMS: f32 = 2.5;

/// Optimized unscaled `head_row_width` floats ready to quantize and `pwrite` into `.safetensors`.
#[derive(Clone, Debug)]
pub struct CompiledRowPayload {
    pub global_row_id: u64,
    pub unscaled_values: Vec<f32>,
}

/// Complete compilation report and optimized row payloads for a stage or full fact group.
#[derive(Clone, Debug)]
pub struct FactCompileOutcome {
    pub compiled_rows: Vec<CompiledRowPayload>,
    pub step_history: Vec<OptimizationStepSnapshot>,
    pub final_mean_target_probability: f32,
    pub final_worst_token_probability: f32,
    pub reached_deadline: bool,
    pub elapsed_ms: f64,
}

/// Inputs for compiling a sequence subset onto a set of trainable N-gram rows.
pub struct SubsetCompileRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Rc<Qwen4LanguageWeights>,
    pub ngram_store: &'a NgramShardFileStore,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub initial_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub sequences: &'a [TrainingSequencePlan],
    pub trainable_row_ids: &'a [u64],
    pub settings: FactCompilerSettings,
    pub stage_deadline: Option<Instant>,
}

struct LoopRunOutput {
    best_ste_params: Vec<f32>,
    best_ste_prob: f32,
    best_ste_worst_prob: f32,
    reached_deadline: bool,
    step_history: Vec<OptimizationStepSnapshot>,
}

struct AdamLoopContext<'a> {
    float_evaluators: &'a [mlx_bridge::MlxClosureValueAndGrad],
    ste_evaluators: &'a [mlx_bridge::MlxClosureValueAndGrad],
    row_count: usize,
    row_width: usize,
    settings: FactCompilerSettings,
    stage_deadline: Option<Instant>,
    sequence_descriptions: &'a [String],
    started_at: Instant,
}

/// Compiles a targeted subset of `sequences` onto `trainable_row_ids`.
pub fn compile_sequence_subset_into_ngram_rows(
    request: SubsetCompileRequest<'_>,
    mut on_progress: impl FnMut(&str),
) -> Result<FactCompileOutcome, Qwen4NgramCompilerError> {
    let started_at = Instant::now();
    let (baseline_flat, row_id_to_slot) = assemble_row_matrix_and_slots(
        request.ngram_store,
        request.trainable_row_ids,
        request.baseline_unscaled_by_row,
    )?;
    let (initial_flat, _) = assemble_row_matrix_and_slots(
        request.ngram_store,
        request.trainable_row_ids,
        request.initial_unscaled_by_row,
    )?;
    let row_count = request.trainable_row_ids.len();
    let row_width = request.ngram_store.head_row_width();
    let prepared_sequences = prepare_sequence_bindings(
        request.ngram_store,
        request.sequences,
        &row_id_to_slot,
        request.initial_unscaled_by_row,
    )?;
    let baseline_arr = MlxArray::from_f32(&baseline_flat, &[row_count as i32, row_width as i32])?;
    let float_evaluators = build_sequence_grad_evaluators(
        request.config,
        request.weights,
        request.ngram_store,
        &prepared_sequences,
        &baseline_arr,
        request.settings.l2_anchor_weight,
        false,
    )?;
    let ste_evaluators = build_sequence_grad_evaluators(
        request.config,
        request.weights,
        request.ngram_store,
        &prepared_sequences,
        &baseline_arr,
        request.settings.l2_anchor_weight,
        true,
    )?;
    let descriptions: Vec<String> = prepared_sequences
        .iter()
        .map(|binding| binding.description.clone())
        .collect();
    let loop_ctx = AdamLoopContext {
        float_evaluators: &float_evaluators,
        ste_evaluators: &ste_evaluators,
        row_count,
        row_width,
        settings: request.settings,
        stage_deadline: request.stage_deadline,
        sequence_descriptions: &descriptions,
        started_at,
    };
    let run_out = execute_two_phase_adam_loop(&loop_ctx, initial_flat, &mut on_progress)?;
    let compiled_rows = pack_compiled_rows(
        request.trainable_row_ids,
        &run_out.best_ste_params,
        row_width,
    );
    Ok(FactCompileOutcome {
        compiled_rows,
        step_history: run_out.step_history,
        final_mean_target_probability: run_out.best_ste_prob,
        final_worst_token_probability: run_out.best_ste_worst_prob,
        reached_deadline: run_out.reached_deadline,
        elapsed_ms: started_at.elapsed().as_secs_f64() * 1000.0,
    })
}

struct AdamLoopState {
    in_ste_phase: bool,
    ste_steps_taken: usize,
    reached_deadline: bool,
    current_params: Vec<f32>,
    best_ste_params: Vec<f32>,
    best_ste_score: f32,
    best_ste_prob: f32,
    best_ste_worst_prob: f32,
    adam_m1: Vec<f32>,
    adam_m2: Vec<f32>,
    step_history: Vec<OptimizationStepSnapshot>,
    last_report: Instant,
}

impl AdamLoopState {
    fn new(initial_flat: Vec<f32>, total_steps: usize) -> Self {
        let param_len = initial_flat.len();
        Self {
            in_ste_phase: false,
            ste_steps_taken: 0,
            reached_deadline: false,
            current_params: initial_flat.clone(),
            best_ste_params: initial_flat,
            best_ste_score: f32::INFINITY,
            best_ste_prob: 0.0,
            best_ste_worst_prob: 0.0,
            adam_m1: vec![0.0_f32; param_len],
            adam_m2: vec![0.0_f32; param_len],
            step_history: Vec::with_capacity(total_steps),
            last_report: Instant::now(),
        }
    }
}

fn execute_two_phase_adam_loop(
    ctx: &AdamLoopContext<'_>,
    initial_flat: Vec<f32>,
    on_progress: &mut impl FnMut(&str),
) -> Result<LoopRunOutput, Qwen4NgramCompilerError> {
    let total_steps = ctx.settings.optimization_steps.max(8);
    let mut state = AdamLoopState::new(initial_flat, total_steps);
    for step_number in 1..=total_steps {
        if execute_single_adam_step(ctx, &mut state, step_number, total_steps, on_progress)? {
            break;
        }
    }
    if state.best_ste_score.is_infinite() {
        let final_metrics = run_grad_evaluators(
            ctx.ste_evaluators,
            &state.current_params,
            ctx.row_count,
            ctx.row_width,
        )?;
        state.best_ste_prob = final_metrics.mean_target_probability;
        state.best_ste_worst_prob = final_metrics.worst_token_probability;
        state.best_ste_params = state.current_params;
    }
    Ok(LoopRunOutput {
        best_ste_params: state.best_ste_params,
        best_ste_prob: state.best_ste_prob,
        best_ste_worst_prob: state.best_ste_worst_prob,
        reached_deadline: state.reached_deadline,
        step_history: state.step_history,
    })
}

fn execute_single_adam_step(
    ctx: &AdamLoopContext<'_>,
    state: &mut AdamLoopState,
    step_number: usize,
    total_steps: usize,
    on_progress: &mut impl FnMut(&str),
) -> Result<bool, Qwen4NgramCompilerError> {
    if ctx.stage_deadline.is_some_and(|dl| Instant::now() >= dl) {
        state.reached_deadline = true;
        if !state.in_ste_phase {
            state.in_ste_phase = true;
        } else if state.ste_steps_taken >= 2 {
            return Ok(true);
        }
    }
    let active_evals = if state.in_ste_phase {
        ctx.ste_evaluators
    } else {
        ctx.float_evaluators
    };
    let mut metrics = run_grad_evaluators(
        active_evals,
        &state.current_params,
        ctx.row_count,
        ctx.row_width,
    )?;
    if state.in_ste_phase {
        state.ste_steps_taken += 1;
    }
    update_best_ste_snapshot(state, &metrics);
    state.step_history.push(OptimizationStepSnapshot {
        step: step_number,
        cross_entropy_loss: metrics.mean_ce_loss,
        mean_target_probability: metrics.mean_target_probability,
        worst_token_probability: metrics.worst_token_probability,
    });
    maybe_report_compile_progress(
        ctx,
        step_number,
        total_steps,
        state.in_ste_phase,
        &metrics,
        &mut state.last_report,
        on_progress,
    );
    if has_reached_greedy_ste_stop(
        state.in_ste_phase,
        state.ste_steps_taken,
        &metrics,
        ctx.settings.target_probability_stop_threshold,
    ) || (state.reached_deadline && state.ste_steps_taken >= 2)
    {
        return Ok(true);
    }
    if should_enter_ste_phase(state.in_ste_phase, step_number, total_steps, &metrics) {
        state.in_ste_phase = true;
    }
    let step_lr = compute_step_learning_rate(
        ctx.settings.learning_rate,
        state.in_ste_phase,
        state.ste_steps_taken,
        ste_reserved_steps(total_steps),
    );
    clip_row_gradients_rms(&mut metrics.gradient_flat, ctx.row_width);
    apply_clipped_adam_step(
        &mut state.current_params,
        &mut state.adam_m1,
        &mut state.adam_m2,
        &metrics.gradient_flat,
        step_number,
        step_lr,
    );
    let _ = mlx_bridge::clear_allocator_cache();
    Ok(false)
}

const fn ste_reserved_steps(total_steps: usize) -> usize {
    let quarter = total_steps / 4;
    if quarter < 6 {
        6
    } else if quarter > MAX_STE_RESERVED_STEPS {
        MAX_STE_RESERVED_STEPS
    } else {
        quarter
    }
}

fn compute_step_learning_rate(
    base_lr: f32,
    in_ste_phase: bool,
    ste_steps_taken: usize,
    ste_budget: usize,
) -> f32 {
    if !in_ste_phase {
        return base_lr;
    }
    let progress = (ste_steps_taken as f32 / ste_budget.max(1) as f32).clamp(0.0, 1.0);
    base_lr * (0.35 - 0.21 * progress)
}

pub(crate) fn clip_row_gradients_rms(gradient_flat: &mut [f32], row_width: usize) {
    if row_width == 0 {
        return;
    }
    for row_slice in gradient_flat.chunks_mut(row_width) {
        let mean_sq = row_slice.iter().map(|&val| val * val).sum::<f32>() / row_slice.len() as f32;
        let rms = mean_sq.sqrt();
        if rms > MAX_ROW_GRADIENT_RMS {
            let scale = MAX_ROW_GRADIENT_RMS / rms;
            for elem in row_slice {
                *elem *= scale;
            }
        }
    }
}

fn update_best_ste_snapshot(state: &mut AdamLoopState, metrics: &StepEvaluationMetrics) {
    if !state.in_ste_phase {
        return;
    }
    let greedy_bonus = if metrics.worst_token_probability > 0.50 {
        -1000.0
    } else {
        0.0
    };
    let candidate_score = greedy_bonus + metrics.global_worst_nll + metrics.mean_ce_loss;
    if candidate_score < state.best_ste_score {
        state.best_ste_score = candidate_score;
        state.best_ste_prob = metrics.mean_target_probability;
        state.best_ste_worst_prob = metrics.worst_token_probability;
        state
            .best_ste_params
            .clone_from_slice(&state.current_params);
    }
}

const fn has_reached_greedy_ste_stop(
    in_ste_phase: bool,
    ste_steps_taken: usize,
    metrics: &StepEvaluationMetrics,
    mean_prob_threshold: f32,
) -> bool {
    in_ste_phase
        && ste_steps_taken >= 3
        && metrics.mean_target_probability >= mean_prob_threshold
        && metrics.worst_token_probability >= GREEDY_ARGMAX_GUARANTEE_THRESHOLD
}

pub(crate) fn should_enter_ste_phase(
    in_ste_phase: bool,
    step_number: usize,
    total_steps: usize,
    metrics: &StepEvaluationMetrics,
) -> bool {
    if in_ste_phase {
        return false;
    }
    let reserved_ste_start = total_steps
        .saturating_sub(ste_reserved_steps(total_steps))
        .max(2);
    let float_tokens_ready = step_number >= 2
        && metrics.mean_target_probability >= 0.86
        && metrics.worst_token_probability >= FP32_WORST_READY_THRESHOLD;
    step_number >= reserved_ste_start || float_tokens_ready
}

fn maybe_report_compile_progress(
    ctx: &AdamLoopContext<'_>,
    step_number: usize,
    total_steps: usize,
    in_ste_phase: bool,
    metrics: &StepEvaluationMetrics,
    last_report: &mut Instant,
    on_progress: &mut impl FnMut(&str),
) {
    let interval = ctx.settings.progress_report_interval_seconds.max(1);
    if last_report.elapsed().as_secs() < interval && step_number != 1 {
        return;
    }
    let elapsed_secs = ctx.started_at.elapsed().as_secs_f32();
    let eta_secs = (elapsed_secs / step_number as f32) * ((total_steps - step_number) as f32);
    let phase_tag = if in_ste_phase { "4bit-STE" } else { "FP32" };
    let lagging = describe_lagging_sequence(metrics, ctx.sequence_descriptions);
    on_progress(&format!(
        "[compile {:.0}% {phase_tag}] Step {step_number}/{total_steps} loss={:.4} mean_prob={:.1}% worst_tok={:.1}% {lagging} (ETA {eta_secs:.1}s)",
        (step_number as f32 / total_steps as f32) * 100.0,
        metrics.mean_ce_loss,
        metrics.mean_target_probability * 100.0,
        metrics.worst_token_probability * 100.0,
    ));
    *last_report = Instant::now();
}

fn describe_lagging_sequence(
    metrics: &StepEvaluationMetrics,
    sequence_descriptions: &[String],
) -> String {
    let Some((lag_index, lag_prob)) = metrics
        .per_sequence_worst_probability
        .iter()
        .copied()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(&right.1))
    else {
        return "lag=none".to_owned();
    };
    let label = sequence_descriptions
        .get(lag_index)
        .map(String::as_str)
        .unwrap_or("unknown phrasing");
    format!("lag=#{lag_index} {:.1}% '{label}'", lag_prob * 100.0)
}

#[cfg(test)]
mod optimizer_unit_tests {
    use super::{
        MAX_ROW_GRADIENT_RMS, StepEvaluationMetrics, clip_row_gradients_rms,
        compute_step_learning_rate, has_reached_greedy_ste_stop, should_enter_ste_phase,
    };

    fn sample_metrics(mean_prob: f32, worst_prob: f32) -> StepEvaluationMetrics {
        StepEvaluationMetrics {
            mean_ce_loss: 0.12,
            mean_target_probability: mean_prob,
            worst_token_probability: worst_prob,
            global_worst_nll: 0.40,
            per_sequence_worst_probability: vec![worst_prob],
            gradient_flat: Vec::new(),
        }
    }

    #[test]
    fn should_clip_only_rows_exceeding_max_gradient_rms_and_ignore_zero_width() {
        let mut empty_or_zero = vec![10.0, -10.0];
        clip_row_gradients_rms(&mut empty_or_zero, 0);
        assert_eq!(empty_or_zero, vec![10.0, -10.0]);

        let mut two_rows = vec![1.0, 1.0, 10.0, -10.0];
        clip_row_gradients_rms(&mut two_rows, 2);
        assert!((two_rows[0] - 1.0).abs() < 1e-6);
        let clipped_rms = ((two_rows[2].powi(2) + two_rows[3].powi(2)) / 2.0).sqrt();
        assert!((clipped_rms - MAX_ROW_GRADIENT_RMS).abs() < 1e-5);
    }

    #[test]
    fn should_transition_to_ste_and_honor_greedy_argmax_stop_conditions() {
        let low_metrics = sample_metrics(0.50, 0.20);
        assert!(!should_enter_ste_phase(false, 1, 20, &low_metrics));
        assert!(should_enter_ste_phase(false, 14, 20, &low_metrics));

        let ready_metrics = sample_metrics(0.92, 0.70);
        assert!(should_enter_ste_phase(false, 2, 34, &ready_metrics));
        assert!(!should_enter_ste_phase(true, 2, 34, &ready_metrics));

        assert!(!has_reached_greedy_ste_stop(false, 4, &ready_metrics, 0.90));
        assert!(!has_reached_greedy_ste_stop(true, 2, &ready_metrics, 0.90));
        assert!(has_reached_greedy_ste_stop(true, 3, &ready_metrics, 0.90));

        assert!((compute_step_learning_rate(0.20, false, 0, 8) - 0.20).abs() < 1e-6);
        assert!(
            compute_step_learning_rate(0.20, true, 8, 8)
                < compute_step_learning_rate(0.20, true, 0, 8)
        );
    }
}
