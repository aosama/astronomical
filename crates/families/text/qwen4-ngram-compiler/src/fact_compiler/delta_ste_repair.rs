//! Stage-1c compact BF16-matched 4-bit STE quantization-residual repair
//! (`EngramEdit` `arXiv:2610.10533` §3.3, issue #3599 Phase 3 / Option B).
//!
//! Starting from Stage 1b's algebraically allocated continuous row payloads, Stage 1c evaluates
//! strictly in 4-bit STE mode (`use_ste = true` from Step 1) for a tiny budget (`<= 6` steps)
//! over the diverse representative expressions, closing the 4-bit affine quantization gap under
//! the `EngramEdit` Eq. (4) per-row RMS clamp (`MAX_ROW_DELTA_RMS = 4.6`).

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use mlx_bridge::MlxArray;
use ngram_database_contract::FactCompilerSettings;

use crate::error::{Qwen4NgramCompilerError, check_cancellation_flag};
use crate::fact_compiler::optimizer::FactCompileOutcome;
use crate::fact_compiler::row_bindings::{
    SharedCompilerEnv, TrackedAdamLoopState, assemble_row_matrix_and_slots,
    build_reuse_regularization_weights, pack_compiled_rows,
};
use crate::fact_compiler::sequence_objective::{
    BatchedEvaluatorBuildRequest, MicrobatchPrepRequest, StepEvaluationMetrics,
    build_microbatch_grad_evaluators, prepare_sequence_microbatches,
};
use crate::target_rows::TrainingSequencePlan;

const STAGE1C_MAX_STE_REPAIR_STEPS: usize = 5;
const STAGE1C_STRONG_STOP_WORST_PROB: f32 = 0.80;
const STAGE1C_STRONG_STOP_MEAN_PROB: f32 = 0.96;
const STAGE1C_GREEDY_STOP_WORST_PROB: f32 = 0.64;

/// Inputs for Stage-1c compact 4-bit STE repair after Stage-1b algebraic row allocation.
pub(crate) struct SteResidualRepairRequest<'a> {
    pub env: SharedCompilerEnv<'a>,
    pub allocated_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub sequences: &'a [TrainingSequencePlan],
    pub preservation_prompt_tokens: Option<&'a [u32]>,
    pub trainable_row_ids: &'a [u64],
    pub settings: FactCompilerSettings,
    pub stage1c_deadline: Option<Instant>,
    pub cancellation: Option<&'a AtomicBool>,
}

struct SteRepairLoopConfig<'a> {
    row_count: usize,
    row_width: usize,
    settings: FactCompilerSettings,
    stage1c_deadline: Option<Instant>,
    cancellation: Option<&'a AtomicBool>,
}

/// Repairs 4-bit affine quantization residual directly in STE mode (`1..=6` steps) starting from
/// Stage 1b's algebraically allocated rows.
pub(crate) fn repair_quantization_residual_ste(
    request: &SteResidualRepairRequest<'_>,
    on_progress: &mut impl FnMut(&str),
) -> Result<FactCompileOutcome, Qwen4NgramCompilerError> {
    let started_at = Instant::now();
    let row_count = request.trainable_row_ids.len();
    let row_width = request.env.ngram_store.head_row_width();
    let (baseline_flat, row_id_to_slot) = assemble_row_matrix_and_slots(
        request.env.ngram_store,
        request.trainable_row_ids,
        request.env.baseline_unscaled_by_row,
    )?;
    let (initial_flat, _) = assemble_row_matrix_and_slots(
        request.env.ngram_store,
        request.trainable_row_ids,
        request.allocated_unscaled_by_row,
    )?;
    let baseline_arr = MlxArray::from_f32(&baseline_flat, &[row_count as i32, row_width as i32])?;
    let reg_weights_arr = build_reuse_regularization_weights(
        request.env.ngram_store,
        request.trainable_row_ids,
        request.settings.l2_anchor_weight,
    )?;
    let microbatches = prepare_sequence_microbatches(MicrobatchPrepRequest {
        config: request.env.config,
        weights: request.env.weights,
        post_ple_stack: request.env.post_ple_stack,
        ngram_store: request.env.ngram_store,
        sequences: request.sequences,
        preservation_prompt_tokens: request.preservation_prompt_tokens,
        trainable_slot_by_row: &row_id_to_slot,
        baseline_unscaled_by_row: request.env.baseline_unscaled_by_row,
        frozen_row_overrides: request.allocated_unscaled_by_row,
    })?;
    let ste_evaluators = build_microbatch_grad_evaluators(&BatchedEvaluatorBuildRequest {
        config: request.env.config,
        weights: request.env.weights,
        post_ple_stack: request.env.post_ple_stack,
        ngram_store: request.env.ngram_store,
        microbatches: &microbatches,
        baseline_arr: &baseline_arr,
        reg_weights_arr: &reg_weights_arr,
        use_ste: true,
    })?;
    let solved = run_ste_repair_loop(
        &ste_evaluators,
        &baseline_flat,
        initial_flat,
        SteRepairLoopConfig {
            row_count,
            row_width,
            settings: request.settings,
            stage1c_deadline: request.stage1c_deadline,
            cancellation: request.cancellation,
        },
        on_progress,
    )?;
    let compiled_rows =
        pack_compiled_rows(request.trainable_row_ids, &solved.best_params, row_width);
    Ok(FactCompileOutcome {
        compiled_rows,
        step_history: solved.step_history,
        final_mean_target_probability: solved.best_mean_prob,
        final_worst_token_probability: solved.best_worst_prob,
        reached_deadline: solved.reached_deadline,
        elapsed_ms: started_at.elapsed().as_secs_f64() * 1000.0,
    })
}

fn run_ste_repair_loop(
    ste_evaluators: &[(mlx_bridge::MlxClosureValueAndGrad, usize)],
    baseline_flat: &[f32],
    initial_flat: Vec<f32>,
    loop_config: SteRepairLoopConfig<'_>,
    on_progress: &mut impl FnMut(&str),
) -> Result<TrackedAdamLoopState, Qwen4NgramCompilerError> {
    let total_steps = STAGE1C_MAX_STE_REPAIR_STEPS;
    let phase_started = Instant::now();
    let mut state = TrackedAdamLoopState::new(initial_flat, total_steps);

    for step_number in 1..=total_steps {
        check_cancellation_flag(loop_config.cancellation)?;
        let Some(mut metrics) = state.evaluate_next_step_unless_past_deadline(
            ste_evaluators,
            step_number,
            loop_config.stage1c_deadline,
            (loop_config.row_count, loop_config.row_width),
        )?
        else {
            break;
        };
        let candidate_score = score_ste_candidate(&metrics);
        state.record_step(step_number, candidate_score, &metrics);
        let elapsed_secs = phase_started.elapsed().as_secs_f32();
        let eta_secs = (elapsed_secs / step_number as f32) * ((total_steps - step_number) as f32);
        on_progress(&format!(
            "[stage-1c 4bit-STE] Step {step_number}/{total_steps} loss={:.4} mean_prob={:.1}% worst_tok={:.1}% (ETA {eta_secs:.1}s)",
            metrics.mean_ce_loss,
            metrics.mean_target_probability * 100.0,
            metrics.worst_token_probability * 100.0,
        ));
        if should_stop_ste_repair(
            step_number,
            &metrics,
            loop_config.settings.target_probability_stop_threshold,
        ) {
            break;
        }
        let progress = (step_number - 1) as f32 / total_steps.max(1) as f32;
        let step_lr =
            (loop_config.settings.learning_rate * (0.55 - 0.25 * progress)).clamp(0.08, 0.18);
        state.apply_rms_clamped_step(
            baseline_flat,
            &mut metrics.gradient_flat,
            loop_config.row_width,
            step_number,
            step_lr,
        );
    }
    let _ = mlx_bridge::clear_allocator_cache();
    Ok(state)
}

fn score_ste_candidate(metrics: &StepEvaluationMetrics) -> f32 {
    let greedy_bonus = if metrics.worst_token_probability >= STAGE1C_STRONG_STOP_WORST_PROB {
        -2000.0
    } else if metrics.worst_token_probability > 0.50 {
        -1000.0
    } else {
        0.0
    };
    greedy_bonus + metrics.global_worst_nll + metrics.mean_ce_loss
}

pub(crate) fn should_stop_ste_repair(
    step_number: usize,
    metrics: &StepEvaluationMetrics,
    mean_prob_threshold: f32,
) -> bool {
    let strong_first_step = metrics.mean_target_probability >= STAGE1C_STRONG_STOP_MEAN_PROB
        && metrics.worst_token_probability >= STAGE1C_STRONG_STOP_WORST_PROB;
    let steady_greedy_pass = step_number >= 2
        && metrics.mean_target_probability >= mean_prob_threshold
        && metrics.worst_token_probability >= STAGE1C_GREEDY_STOP_WORST_PROB;
    strong_first_step || steady_greedy_pass
}

#[cfg(test)]
mod delta_ste_repair_unit_tests {
    use super::should_stop_ste_repair;
    use crate::fact_compiler::sequence_objective::StepEvaluationMetrics;

    #[test]
    fn should_honor_stage1c_early_stop_positive_boundary_and_negative_conditions() {
        assert!(should_stop_ste_repair(
            1,
            &StepEvaluationMetrics::for_unit_test(0.96, 0.80),
            0.90
        ));
        assert!(should_stop_ste_repair(
            2,
            &StepEvaluationMetrics::for_unit_test(0.90, 0.64),
            0.90
        ));
        assert!(!should_stop_ste_repair(
            1,
            &StepEvaluationMetrics::for_unit_test(0.95, 0.79),
            0.90
        ));
        assert!(!should_stop_ste_repair(
            2,
            &StepEvaluationMetrics::for_unit_test(0.95, 0.63),
            0.90
        ));
        assert!(!should_stop_ste_repair(
            5,
            &StepEvaluationMetrics::for_unit_test(0.40, 0.15),
            0.90
        ));
    }
}
