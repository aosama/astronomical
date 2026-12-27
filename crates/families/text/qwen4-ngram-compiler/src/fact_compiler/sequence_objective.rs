//! Differentiable 40-layer Qwen4 sequence objective (`value_and_grad`) for Stage-1 N-gram row optimization.

use std::collections::HashMap;
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::row_bindings::{
    GatherEmbeddingSpec, build_frozen_and_gather_arrays, build_single_input_value_and_grad,
    gather_differentiable_ngram_embeddings, softplus_best_lane_deficit_mean,
};
use crate::fact_compiler::ste_quantize::fake_quantize_affine_4bit_ste;
use crate::forward::{DifferentiableNgramOverride, forward_sequence_from_empty_state};
use crate::target_rows::TrainingSequencePlan;
use crate::weights::Qwen4LanguageWeights;

const SOFT_MAX_NLL_TEMPERATURE: f32 = 1.5;
const SOFT_MAX_NLL_WEIGHT: f32 = 0.16;
const TARGET_PLE_ALIGNMENT_SCORE: f32 = 1.6;
const PLE_GATE_OPENING_WEIGHT_FP32: f32 = 0.02;
const PLE_GATE_OPENING_WEIGHT_STE: f32 = 0.005;
pub(crate) const MAX_SEQUENCE_GRADIENT_WEIGHT: f32 = 1.5;

pub(crate) struct PreparedSequenceBinding {
    pub full_token_ids: Vec<u32>,
    pub description: String,
    pub frozen_rows_array: MlxArray,
    pub gather_indices_array: MlxArray,
    pub trainable_token_positions_array: Option<MlxArray>,
    pub logit_positions_array: MlxArray,
    pub target_token_ids_array: MlxArray,
}

pub(crate) struct StepEvaluationMetrics {
    pub mean_ce_loss: f32,
    pub mean_target_probability: f32,
    pub global_worst_nll: f32,
    pub worst_token_probability: f32,
    pub per_sequence_worst_probability: Vec<f32>,
    pub gradient_flat: Vec<f32>,
}

struct SequenceLossStaticInputs {
    config: Qwen4CheckpointConfig,
    weights: Rc<Qwen4LanguageWeights>,
    token_ids: Vec<u32>,
    frozen_rows: MlxArray,
    gather_indices: MlxArray,
    trainable_positions: Option<MlxArray>,
    logit_positions: MlxArray,
    target_token_ids: MlxArray,
    baseline_rows: MlxArray,
    group_size: i32,
    weight_scale: f32,
    l2_anchor_weight: f32,
    use_ste: bool,
}

pub(crate) fn prepare_sequence_bindings(
    ngram_store: &NgramShardFileStore,
    sequences: &[TrainingSequencePlan],
    trainable_slot_by_row: &HashMap<u64, usize>,
    frozen_row_overrides: &HashMap<u64, Vec<f32>>,
) -> Result<Vec<PreparedSequenceBinding>, Qwen4NgramCompilerError> {
    let hash_tables = ngram_store.hash_tables();
    let head_count = hash_tables.head_count();
    let row_width = ngram_store.head_row_width();
    let mut bindings = Vec::with_capacity(sequences.len());
    for sequence_plan in sequences {
        let seq_row_ids = hash_tables.row_ids(
            &hash_tables.initial_context(),
            &sequence_plan.full_token_ids,
        );
        let (frozen_rows_array, gather_indices_array) = build_frozen_and_gather_arrays(
            ngram_store,
            &seq_row_ids,
            trainable_slot_by_row,
            frozen_row_overrides,
            row_width,
        )?;
        let trainable_token_positions_array = collect_trainable_token_positions_array(
            &seq_row_ids,
            sequence_plan.full_token_ids.len(),
            head_count,
            trainable_slot_by_row,
        )?;
        let answer_len = sequence_plan.full_token_ids.len() - sequence_plan.answer_start_index;
        let logit_positions: Vec<i32> = (sequence_plan.answer_start_index - 1
            ..sequence_plan.full_token_ids.len() - 1)
            .map(|pos| pos as i32)
            .collect();
        let target_ids: Vec<i32> = sequence_plan.full_token_ids[sequence_plan.answer_start_index..]
            .iter()
            .map(|&token_id| token_id as i32)
            .collect();
        bindings.push(PreparedSequenceBinding {
            full_token_ids: sequence_plan.full_token_ids.clone(),
            description: sequence_plan.description.clone(),
            frozen_rows_array,
            gather_indices_array,
            trainable_token_positions_array,
            logit_positions_array: MlxArray::from_i32(&logit_positions, &[answer_len as i32])?,
            target_token_ids_array: MlxArray::from_i32(&target_ids, &[answer_len as i32])?,
        });
    }
    Ok(bindings)
}

pub(crate) fn build_sequence_grad_evaluators(
    config: &Qwen4CheckpointConfig,
    weights: &Rc<Qwen4LanguageWeights>,
    ngram_store: &NgramShardFileStore,
    sequences: &[PreparedSequenceBinding],
    baseline_arr: &MlxArray,
    l2_anchor_weight: f32,
    use_ste: bool,
) -> Result<Vec<mlx_bridge::MlxClosureValueAndGrad>, Qwen4NgramCompilerError> {
    let group_size = ngram_store.group_size() as i32;
    let weight_scale = ngram_store.embedding_weight_scale().unwrap_or(1.0);
    let mut evaluators = Vec::with_capacity(sequences.len());
    for sequence_binding in sequences {
        let trainable_positions = match &sequence_binding.trainable_token_positions_array {
            Some(positions) => Some(positions.retain()?),
            None => None,
        };
        let static_inputs = SequenceLossStaticInputs {
            config: config.clone(),
            weights: Rc::clone(weights),
            token_ids: sequence_binding.full_token_ids.clone(),
            frozen_rows: sequence_binding.frozen_rows_array.retain()?,
            gather_indices: sequence_binding.gather_indices_array.retain()?,
            trainable_positions,
            logit_positions: sequence_binding.logit_positions_array.retain()?,
            target_token_ids: sequence_binding.target_token_ids_array.retain()?,
            baseline_rows: baseline_arr.retain()?,
            group_size,
            weight_scale,
            l2_anchor_weight,
            use_ste,
        };
        evaluators.push(build_single_input_value_and_grad(
            "evaluate_single_sequence_loss_and_metrics",
            move |ctx, rows| evaluate_single_sequence_loss_and_metrics(ctx, &static_inputs, rows),
        )?);
    }
    Ok(evaluators)
}

pub(crate) fn run_grad_evaluators(
    evaluators: &[mlx_bridge::MlxClosureValueAndGrad],
    current_params: &[f32],
    row_count: usize,
    row_width: usize,
) -> Result<StepEvaluationMetrics, Qwen4NgramCompilerError> {
    let mut total_mean_ce = 0.0_f32;
    let mut global_worst_nll = 0.0_f32;
    let param_arr = MlxArray::from_f32(current_params, &[row_count as i32, row_width as i32])?;
    let input_vec = MlxArrayVector::new(&[&param_arr])?;
    let mut per_sequence_grads = Vec::with_capacity(evaluators.len());
    let mut per_sequence_weights = Vec::with_capacity(evaluators.len());
    let mut per_sequence_worst_probability = Vec::with_capacity(evaluators.len());
    for evaluator in evaluators {
        let (outputs, grads) = evaluator.apply(&input_vec)?;
        let seq_mean_nll = outputs
            .array_at(1, "read sequence mean NLL")?
            .to_vec_f32()?[0];
        let seq_worst_nll = outputs.array_at(2, "read sequence max NLL")?.to_vec_f32()?[0];
        let grad_vec = grads.array_at(0, "read sequence grad")?.to_vec_f32()?;
        total_mean_ce += seq_mean_nll;
        global_worst_nll = global_worst_nll.max(seq_worst_nll);
        per_sequence_weights.push(capped_sequence_gradient_weight(seq_worst_nll));
        per_sequence_worst_probability.push((-seq_worst_nll).exp().clamp(0.0, 1.0));
        per_sequence_grads.push(grad_vec);
    }
    let accumulated_grad = combine_weighted_sequence_gradients(
        &per_sequence_grads,
        &per_sequence_weights,
        current_params.len(),
    );
    let mean_ce_loss = total_mean_ce / evaluators.len().max(1) as f32;
    Ok(StepEvaluationMetrics {
        mean_ce_loss,
        mean_target_probability: (-mean_ce_loss).exp().clamp(0.0, 1.0),
        global_worst_nll,
        worst_token_probability: (-global_worst_nll).exp().clamp(0.0, 1.0),
        per_sequence_worst_probability,
        gradient_flat: accumulated_grad,
    })
}

pub(crate) fn capped_sequence_gradient_weight(sequence_worst_nll: f32) -> f32 {
    (1.0 + sequence_worst_nll.max(0.0)).min(MAX_SEQUENCE_GRADIENT_WEIGHT)
}

fn combine_weighted_sequence_gradients(
    per_sequence_grads: &[Vec<f32>],
    raw_sequence_weights: &[f32],
    parameter_count: usize,
) -> Vec<f32> {
    let weight_sum: f32 = raw_sequence_weights.iter().sum::<f32>().max(1e-6);
    let mut accumulated_grad = vec![0.0_f32; parameter_count];
    for (grad_vec, &raw_weight) in per_sequence_grads.iter().zip(raw_sequence_weights) {
        let normalized_weight = raw_weight / weight_sum;
        for (accumulated_elem, &grad_elem) in accumulated_grad.iter_mut().zip(grad_vec) {
            *accumulated_elem += grad_elem * normalized_weight;
        }
    }
    accumulated_grad
}

fn evaluate_single_sequence_loss_and_metrics(
    context: &MlxBindingsContext,
    static_inputs: &SequenceLossStaticInputs,
    trainable_rows: &MlxArray,
) -> Result<Vec<MlxArray>, Qwen4NgramCompilerError> {
    let active_rows = if static_inputs.use_ste {
        fake_quantize_affine_4bit_ste(context, trainable_rows, static_inputs.group_size)?
    } else {
        trainable_rows.retain()?
    };
    let spec = GatherEmbeddingSpec {
        token_count: static_inputs.token_ids.len() as i32,
        embedding_width: static_inputs.config.ngram_embedding_width as i32,
        weight_scale: static_inputs.weight_scale,
    };
    let scaled_emb = gather_differentiable_ngram_embeddings(
        context,
        &static_inputs.frozen_rows,
        &active_rows,
        &static_inputs.gather_indices,
        spec,
    )?;
    let forward_out = forward_sequence_from_empty_state(
        context,
        &static_inputs.config,
        &static_inputs.weights,
        &static_inputs.token_ids,
        DifferentiableNgramOverride {
            scaled_embeddings: &scaled_emb,
        },
    )?;
    let gate_loss = compute_ple_gate_opening_loss(
        context,
        &forward_out.ple_alignment_scores,
        static_inputs.trainable_positions.as_ref(),
        static_inputs.use_ste,
    )?;
    compute_focal_and_softmax_ce_objective(
        context,
        &forward_out.vocabulary_logits,
        static_inputs,
        trainable_rows,
        &gate_loss,
    )
}

fn compute_ple_gate_opening_loss(
    context: &MlxBindingsContext,
    ple_alignment_scores: &MlxArray,
    trainable_positions: Option<&MlxArray>,
    use_ste: bool,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let Some(positions) = trainable_positions else {
        return Ok(context.full(&[], 0.0_f32, MlxDtype::Float32)?);
    };
    let active_scores = context.take_axis(ple_alignment_scores, positions, 0)?;
    let mean_deficit =
        softplus_best_lane_deficit_mean(context, &active_scores, TARGET_PLE_ALIGNMENT_SCORE)?;
    let gate_weight = if use_ste {
        PLE_GATE_OPENING_WEIGHT_STE
    } else {
        PLE_GATE_OPENING_WEIGHT_FP32
    };
    Ok(context.multiply_scalar(&mean_deficit, gate_weight)?)
}

fn compute_focal_and_softmax_ce_objective(
    context: &MlxBindingsContext,
    logits_3d: &MlxArray,
    static_inputs: &SequenceLossStaticInputs,
    trainable_rows: &MlxArray,
    ple_gate_loss: &MlxArray,
) -> Result<Vec<MlxArray>, Qwen4NgramCompilerError> {
    let per_token_nll = extract_per_token_answer_nll(context, logits_3d, static_inputs)?;
    let mean_nll = context.mean(&per_token_nll, false)?;
    let max_nll = context.max(&per_token_nll, false)?;
    let temp_scaled_nll =
        context.multiply_scalar(&per_token_nll, 1.0 / SOFT_MAX_NLL_TEMPERATURE)?;
    let soft_max_nll = context.multiply_scalar(
        &context.logsumexp_axis(&temp_scaled_nll, -1, false)?,
        SOFT_MAX_NLL_TEMPERATURE * SOFT_MAX_NLL_WEIGHT,
    )?;
    let ce_objective = context.add(&mean_nll, &soft_max_nll)?;
    let diff = context.subtract(trainable_rows, &static_inputs.baseline_rows)?;
    let l2_term = context.multiply_scalar(
        &context.mean(&context.square(&diff)?, false)?,
        static_inputs.l2_anchor_weight,
    )?;
    let total_loss = context.add(&ce_objective, &context.add(&l2_term, ple_gate_loss)?)?;
    Ok(vec![
        total_loss,
        context.stop_gradient(&mean_nll)?,
        context.stop_gradient(&max_nll)?,
    ])
}

fn extract_per_token_answer_nll(
    context: &MlxBindingsContext,
    logits_3d: &MlxArray,
    static_inputs: &SequenceLossStaticInputs,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let sequence_len = static_inputs.token_ids.len() as i32;
    let vocabulary_size = static_inputs.config.vocabulary_size as i32;
    let logits_2d = context.reshape(logits_3d, &[sequence_len, vocabulary_size])?;
    let pred_logits = context.take_axis(&logits_2d, &static_inputs.logit_positions, 0)?;
    let log_z = context.logsumexp_axis(&pred_logits, -1, false)?;
    let chosen = context.reshape(
        &context.take_along_axis(
            &pred_logits,
            &context.expand_dims(&static_inputs.target_token_ids, -1)?,
            -1,
        )?,
        &[-1],
    )?;
    Ok(context.subtract(&log_z, &chosen)?)
}

fn collect_trainable_token_positions_array(
    seq_row_ids: &[u64],
    token_count: usize,
    head_count: usize,
    trainable_slot_by_row: &HashMap<u64, usize>,
) -> Result<Option<MlxArray>, Qwen4NgramCompilerError> {
    let mut trainable_positions = Vec::new();
    for token_position in 0..token_count {
        let token_rows =
            &seq_row_ids[token_position * head_count..(token_position + 1) * head_count];
        if token_rows
            .iter()
            .any(|row_id| trainable_slot_by_row.contains_key(row_id))
        {
            trainable_positions.push(token_position as i32);
        }
    }
    if trainable_positions.is_empty() {
        return Ok(None);
    }
    Ok(Some(MlxArray::from_i32(
        &trainable_positions,
        &[trainable_positions.len() as i32],
    )?))
}
