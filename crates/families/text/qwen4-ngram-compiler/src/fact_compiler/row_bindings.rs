//! Shared row matrix assembly, frozen-table gather indexing, and clipped Adam updates
//! shared by full-model batched optimization and local Layer-1 PLE Stage-0 gate pre-opening.

use std::collections::HashMap;

use mlx_bridge::{
    MlxArray, MlxBindingsContext, MlxCError, MlxClosure, MlxClosureValueAndGrad, MlxDtype,
    value_and_grad_of_closure,
};
use qwen4_ngram_store::affine_row_codec::{dequantize_head_row_4bit, quantize_head_row_4bit};
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::algebraic_row_allocator::BIGRAM_REUSE_PENALTY_MULTIPLIER;
pub use crate::algebraic_row_allocator::locate_prompt_pulse_positions;
use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::optimizer::CompiledRowPayload;

/// Assembles a contiguous `[trainable_row_ids.len() * head_row_width]` Float32 vector and row-to-slot map.
pub fn assemble_row_matrix_and_slots(
    ngram_store: &NgramShardFileStore,
    trainable_row_ids: &[u64],
    row_overrides: &HashMap<u64, Vec<f32>>,
) -> Result<(Vec<f32>, HashMap<u64, usize>), Qwen4NgramCompilerError> {
    let mut flat_matrix =
        Vec::with_capacity(trainable_row_ids.len() * ngram_store.head_row_width());
    let mut slot_by_row = HashMap::with_capacity(trainable_row_ids.len());
    for (slot_index, &row_id) in trainable_row_ids.iter().enumerate() {
        slot_by_row.insert(row_id, slot_index);
        if let Some(override_row) = row_overrides.get(&row_id) {
            flat_matrix.extend_from_slice(override_row);
        } else {
            flat_matrix.extend_from_slice(&ngram_store.read_dequantized_head_row(row_id)?);
        }
    }
    Ok((flat_matrix, slot_by_row))
}

/// Builds `(frozen_rows_array, gather_indices_array)` for a single sequence's `sequence_row_ids`
/// where trainable rows are indexed immediately after `frozen_rows_array` (`frozen_count + slot`).
pub fn build_frozen_and_gather_arrays(
    ngram_store: &NgramShardFileStore,
    sequence_row_ids: &[u64],
    trainable_slot_by_row: &HashMap<u64, usize>,
    frozen_row_overrides: &HashMap<u64, Vec<f32>>,
    row_width: usize,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let mut frozen_slot_by_row: HashMap<u64, i32> = HashMap::new();
    let mut frozen_flat = Vec::new();
    for &row_id in sequence_row_ids {
        if !trainable_slot_by_row.contains_key(&row_id) && !frozen_slot_by_row.contains_key(&row_id)
        {
            let next_frozen_slot = frozen_slot_by_row.len() as i32;
            frozen_slot_by_row.insert(row_id, next_frozen_slot);
            append_frozen_row(ngram_store, row_id, frozen_row_overrides, &mut frozen_flat)?;
        }
    }
    let frozen_count = frozen_slot_by_row.len() as i32;
    let gather_indices: Vec<i32> = sequence_row_ids
        .iter()
        .map(|row_id| match trainable_slot_by_row.get(row_id) {
            Some(&slot) => frozen_count + slot as i32,
            None => frozen_slot_by_row[row_id],
        })
        .collect();
    Ok((
        MlxArray::from_f32(&frozen_flat, &[frozen_count, row_width as i32])?,
        MlxArray::from_i32(&gather_indices, &[gather_indices.len() as i32])?,
    ))
}

/// Builds `(frozen_rows_array, gather_indices_array)` across a right-padded `[B, max_tokens]` batch.
/// Slot `0` of `frozen_rows_array` is reserved as an all-zero row so right-padded token positions
/// contribute zero N-gram embeddings without branching inside the differentiable graph.
pub fn build_batched_frozen_and_gather_arrays(
    ngram_store: &NgramShardFileStore,
    per_sequence_row_ids: &[Vec<u64>],
    max_tokens: usize,
    head_count: usize,
    trainable_slot_by_row: &HashMap<u64, usize>,
    frozen_row_overrides: &HashMap<u64, Vec<f32>>,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let row_width = ngram_store.head_row_width();
    let mut frozen_slot_by_row: HashMap<u64, i32> = HashMap::new();
    let mut frozen_flat = vec![0.0_f32; row_width];
    let mut next_frozen_slot = 1_i32;
    for seq_rows in per_sequence_row_ids {
        for &row_id in seq_rows {
            if !trainable_slot_by_row.contains_key(&row_id)
                && !frozen_slot_by_row.contains_key(&row_id)
            {
                frozen_slot_by_row.insert(row_id, next_frozen_slot);
                next_frozen_slot += 1;
                append_frozen_row(ngram_store, row_id, frozen_row_overrides, &mut frozen_flat)?;
            }
        }
    }
    let frozen_count = next_frozen_slot;
    let total_slots = per_sequence_row_ids.len() * max_tokens * head_count;
    let mut gather_indices = Vec::with_capacity(total_slots);
    for seq_rows in per_sequence_row_ids {
        for row_id in seq_rows {
            let mapped = match trainable_slot_by_row.get(row_id) {
                Some(&slot) => frozen_count + slot as i32,
                None => frozen_slot_by_row[row_id],
            };
            gather_indices.push(mapped);
        }
        let pad_heads = (max_tokens * head_count).saturating_sub(seq_rows.len());
        gather_indices.extend(std::iter::repeat_n(0_i32, pad_heads));
    }
    Ok((
        MlxArray::from_f32(&frozen_flat, &[frozen_count, row_width as i32])?,
        MlxArray::from_i32(&gather_indices, &[gather_indices.len() as i32])?,
    ))
}

fn append_frozen_row(
    ngram_store: &NgramShardFileStore,
    row_id: u64,
    frozen_row_overrides: &HashMap<u64, Vec<f32>>,
    frozen_flat: &mut Vec<f32>,
) -> Result<(), Qwen4NgramCompilerError> {
    if let Some(override_row) = frozen_row_overrides.get(&row_id) {
        frozen_flat.extend_from_slice(override_row);
    } else {
        frozen_flat.extend_from_slice(&ngram_store.read_dequantized_head_row(row_id)?);
    }
    Ok(())
}

/// Applies one elementwise-clipped (`[-5, 5]`) short-horizon Adam step in place.
///
/// Short-horizon `BETA1 = 0.78`, `BETA2 = 0.88`, and `EPSILON = 1e-8` preserve full curvature-
/// normalized step scale through `embedding_weight_scale` (`~0.022`, where raw gradients have
/// magnitude `~1e-4`) while decaying large initial refusal-wall squared gradients within ~5 steps
/// instead of letting Step 1–5 spikes suppress step sizes through Steps 10–24.
pub fn apply_clipped_adam_step(
    params: &mut [f32],
    moment1: &mut [f32],
    moment2: &mut [f32],
    gradients: &[f32],
    step_number: usize,
    learning_rate: f32,
) {
    const BETA1: f32 = 0.78;
    const BETA2: f32 = 0.88;
    const EPSILON: f32 = 1e-8;
    let bias1 = 1.0 - BETA1.powi(step_number as i32);
    let bias2 = 1.0 - BETA2.powi(step_number as i32);
    for param_index in 0..params.len() {
        let clipped_grad = gradients[param_index].clamp(-5.0, 5.0);
        moment1[param_index] = BETA1 * moment1[param_index] + (1.0 - BETA1) * clipped_grad;
        moment2[param_index] =
            BETA2 * moment2[param_index] + (1.0 - BETA2) * clipped_grad * clipped_grad;
        let m_hat = moment1[param_index] / bias1;
        let v_hat = moment2[param_index] / bias2;
        params[param_index] -= learning_rate * m_hat / (v_hat.sqrt() + EPSILON);
    }
}

/// Packs flat `[row_ids.len() * row_width]` unscaled values into [`CompiledRowPayload`] records.
#[must_use]
pub fn pack_compiled_rows(
    row_ids: &[u64],
    flat_values: &[f32],
    row_width: usize,
) -> Vec<CompiledRowPayload> {
    row_ids
        .iter()
        .copied()
        .enumerate()
        .map(|(row_slot, global_row_id)| CompiledRowPayload {
            global_row_id,
            unscaled_values: flat_values[row_slot * row_width..(row_slot + 1) * row_width].to_vec(),
        })
        .collect()
}

/// Quantizes and dequantizes `compiled` into `destination` so Stage 2 reads exact on-disk BF16 values.
pub fn insert_quantized_primary_rows(
    ngram_store: &NgramShardFileStore,
    compiled: &[CompiledRowPayload],
    destination: &mut HashMap<u64, Vec<f32>>,
) {
    let group_size = ngram_store.group_size();
    for payload in compiled {
        let quantized = quantize_head_row_4bit(&payload.unscaled_values, group_size);
        destination.insert(
            payload.global_row_id,
            dequantize_head_row_4bit(&quantized, group_size),
        );
    }
}

/// Gathers scaled N-gram embeddings on the host, preferring `row_overrides` over on-disk rows.
pub fn gather_scaled_embeddings_from_map(
    ngram_store: &NgramShardFileStore,
    sequence_row_ids: &[u64],
    row_overrides: &HashMap<u64, Vec<f32>>,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let scale = ngram_store.embedding_weight_scale().unwrap_or(1.0);
    let width = ngram_store.head_row_width();
    let mut scaled_embeddings = Vec::with_capacity(sequence_row_ids.len() * width);
    for &row_id in sequence_row_ids {
        if let Some(override_vals) = row_overrides.get(&row_id) {
            scaled_embeddings.extend(override_vals.iter().map(|&elem| elem * scale));
        } else {
            let disk_row = ngram_store.read_dequantized_head_row(row_id)?;
            scaled_embeddings.extend(disk_row.into_iter().map(|elem| elem * scale));
        }
    }
    Ok(scaled_embeddings)
}

/// Builds per-row L2 reuse weights applying `4x` stronger bigram regularization (`eta_2 / eta_3 = 4.0`).
pub fn build_reuse_regularization_weights(
    ngram_store: &NgramShardFileStore,
    trainable_row_ids: &[u64],
    base_l2_weight: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let heads_per_order = ngram_store.geometry().head_vocabulary_sizes().len() / 2;
    let trigram_start_row = ngram_store
        .geometry()
        .head_row_offsets()
        .get(heads_per_order)
        .copied()
        .unwrap_or(u64::MAX);
    let weights: Vec<f32> = trainable_row_ids
        .iter()
        .map(|&row_id| {
            if row_id < trigram_start_row {
                base_l2_weight * BIGRAM_REUSE_PENALTY_MULTIPLIER
            } else {
                base_l2_weight
            }
        })
        .collect();
    Ok(MlxArray::from_f32(
        &weights,
        &[trainable_row_ids.len() as i32, 1],
    )?)
}

/// Computes `mean(softplus(target_score - max_lane(scores)))` so closed sigmoid gates receive
/// unattenuated gradient slope without a zero-crossing dead zone.
pub fn softplus_best_lane_deficit_mean(
    ctx: &MlxBindingsContext,
    scores: &MlxArray,
    target_score_scalar: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let best_lane = ctx.max_axis(scores, -1, false)?;
    let target = ctx.full(&[], target_score_scalar, MlxDtype::Float32)?;
    let deficit = ctx.subtract(&target, &best_lane)?;
    let softplus = ctx.logaddexp(&ctx.zeros_like(&deficit)?, &deficit)?;
    Ok(ctx.mean(&softplus, false)?)
}

/// Computes `mean(softplus(target_score - scores))` across all 4 HyperConnection lanes so every
/// lane exits Qwen4's `-60` closed-gate dead zone (`gate >= 0.97` at `target_score >= 12.5`).
pub fn softplus_all_lanes_deficit_mean(
    ctx: &MlxBindingsContext,
    scores: &MlxArray,
    target_score_scalar: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let target = ctx.full(&[], target_score_scalar, MlxDtype::Float32)?;
    let deficit = ctx.subtract(&target, scores)?;
    let softplus = ctx.logaddexp(&ctx.zeros_like(&deficit)?, &deficit)?;
    Ok(ctx.mean(&softplus, false)?)
}

/// Shape and scaling metadata for [`gather_differentiable_ngram_embeddings`].
#[derive(Clone, Copy, Debug)]
pub struct GatherEmbeddingSpec {
    pub batch_size: i32,
    pub token_count: i32,
    pub embedding_width: i32,
    pub weight_scale: f32,
}

/// Concatenates `(frozen_rows, active_rows)`, gathers `gather_indices`, reshapes to
/// `[batch_size, token_count, embedding_width]`, and applies `weight_scale`.
pub fn gather_differentiable_ngram_embeddings(
    ctx: &MlxBindingsContext,
    frozen_rows: &MlxArray,
    active_rows: &MlxArray,
    gather_indices: &MlxArray,
    spec: GatherEmbeddingSpec,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let combined_table = if frozen_rows.shape()[0] > 0 {
        ctx.concatenate_axis(&[frozen_rows, active_rows], 0)?
    } else {
        active_rows.retain()?
    };
    let gathered = ctx.take_axis(&combined_table, gather_indices, 0)?;
    let reshaped = ctx.reshape(
        &gathered,
        &[spec.batch_size, spec.token_count, spec.embedding_width],
    )?;
    Ok(ctx.multiply_scalar(&reshaped, spec.weight_scale)?)
}

/// Wraps a single-parameter differentiable objective in MLX's `value_and_grad` transform.
pub fn build_single_input_value_and_grad(
    operation: &'static str,
    objective: impl Fn(&MlxBindingsContext, &MlxArray) -> Result<Vec<MlxArray>, Qwen4NgramCompilerError>
    + 'static,
) -> Result<MlxClosureValueAndGrad, Qwen4NgramCompilerError> {
    let closure = MlxClosure::from_fn(
        move |inputs: &[MlxArray]| -> Result<Vec<MlxArray>, MlxCError> {
            let ctx = runtime_integration::platform_bindings_context()?;
            objective(&ctx, &inputs[0]).map_err(|error| MlxCError {
                operation,
                description: error.to_string(),
            })
        },
    )?;
    Ok(value_and_grad_of_closure(&closure, &[0])?)
}

/// Shared immutable model, post-PLE stack, N-gram store, and pre-edit baseline references passed
/// into Stage-1a (`delta_target_solver`) and Stage-1c (`delta_ste_repair`).
pub(crate) struct SharedCompilerEnv<'a> {
    pub config: &'a qwen4_ngram_store::config::Qwen4CheckpointConfig,
    pub weights: &'a std::rc::Rc<crate::weights::Qwen4LanguageWeights>,
    pub post_ple_stack: &'a std::rc::Rc<crate::forward::CheckpointedPostPleStack>,
    pub ngram_store: &'a NgramShardFileStore,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
}

/// Shared 4-bit STE quantization and L2 reuse regularization parameters across Stage-1 and Stage-2 objectives.
pub(crate) struct RowStePenaltyContext {
    pub baseline_rows: MlxArray,
    pub reg_weights: MlxArray,
    pub group_size: i32,
    pub weight_scale: f32,
    pub use_ste: bool,
}

impl RowStePenaltyContext {
    pub(crate) fn from_store(
        ngram_store: &NgramShardFileStore,
        baseline_arr: &MlxArray,
        reg_weights_arr: &MlxArray,
        use_ste: bool,
    ) -> Result<Self, Qwen4NgramCompilerError> {
        Ok(Self {
            baseline_rows: baseline_arr.retain()?,
            reg_weights: reg_weights_arr.retain()?,
            group_size: ngram_store.group_size() as i32,
            weight_scale: ngram_store.embedding_weight_scale().unwrap_or(1.0),
            use_ste,
        })
    }

    pub(crate) fn quantize_if_ste(
        &self,
        ctx: &MlxBindingsContext,
        trainable_rows: &MlxArray,
    ) -> Result<MlxArray, Qwen4NgramCompilerError> {
        if self.use_ste {
            crate::fact_compiler::ste_quantize::fake_quantize_affine_4bit_ste(
                ctx,
                trainable_rows,
                self.group_size,
            )
        } else {
            Ok(trainable_rows.retain()?)
        }
    }

    pub(crate) fn reuse_penalty(
        &self,
        ctx: &MlxBindingsContext,
        trainable_rows: &MlxArray,
    ) -> Result<MlxArray, Qwen4NgramCompilerError> {
        let diff_sq = ctx.square(&ctx.subtract(trainable_rows, &self.baseline_rows)?)?;
        Ok(ctx.mean(&ctx.multiply(&diff_sq, &self.reg_weights)?, false)?)
    }
}

/// Tracks the lowest-scoring parameter snapshot, Adam moments, and step telemetry across Stage-1a
/// shared-delta and Stage-1c STE-repair loops.
pub(crate) struct TrackedAdamLoopState {
    pub current: Vec<f32>,
    pub best_params: Vec<f32>,
    pub best_score: f32,
    pub best_mean_prob: f32,
    pub best_worst_prob: f32,
    pub reached_deadline: bool,
    pub moment1: Vec<f32>,
    pub moment2: Vec<f32>,
    pub step_history: Vec<ngram_database_contract::OptimizationStepSnapshot>,
}

impl TrackedAdamLoopState {
    pub(crate) fn new(initial_flat: Vec<f32>, total_steps: usize) -> Self {
        let param_len = initial_flat.len();
        Self {
            current: initial_flat.clone(),
            best_params: initial_flat,
            best_score: f32::INFINITY,
            best_mean_prob: 0.0,
            best_worst_prob: 0.0,
            reached_deadline: false,
            moment1: vec![0.0_f32; param_len],
            moment2: vec![0.0_f32; param_len],
            step_history: Vec::with_capacity(total_steps),
        }
    }

    pub(crate) fn record_step(
        &mut self,
        step_number: usize,
        candidate_score: f32,
        metrics: &crate::fact_compiler::sequence_objective::StepEvaluationMetrics,
    ) {
        if candidate_score < self.best_score {
            self.best_score = candidate_score;
            self.best_mean_prob = metrics.mean_target_probability;
            self.best_worst_prob = metrics.worst_token_probability;
            self.best_params.clone_from_slice(&self.current);
        }
        self.step_history
            .push(ngram_database_contract::OptimizationStepSnapshot {
                step: step_number,
                cross_entropy_loss: metrics.mean_ce_loss,
                mean_target_probability: metrics.mean_target_probability,
                worst_token_probability: metrics.worst_token_probability,
            });
    }

    pub(crate) fn evaluate_next_step_unless_past_deadline(
        &mut self,
        evaluators: &[(mlx_bridge::MlxClosureValueAndGrad, usize)],
        step_number: usize,
        deadline: Option<std::time::Instant>,
        (row_count, row_width): (usize, usize),
    ) -> Result<
        Option<crate::fact_compiler::sequence_objective::StepEvaluationMetrics>,
        Qwen4NgramCompilerError,
    > {
        if step_number > 1 && deadline.is_some_and(|limit| std::time::Instant::now() >= limit) {
            self.reached_deadline = true;
            return Ok(None);
        }
        let metrics = crate::fact_compiler::sequence_objective::run_microbatch_grad_evaluators(
            evaluators,
            &self.current,
            row_count,
            row_width,
        )?;
        Ok(Some(metrics))
    }

    pub(crate) fn apply_rms_clamped_step(
        &mut self,
        baseline_flat: &[f32],
        gradient_flat: &mut [f32],
        row_width: usize,
        step_number: usize,
        step_lr: f32,
    ) {
        crate::fact_compiler::optimizer::clip_row_gradients_rms(gradient_flat, row_width);
        apply_clipped_adam_step(
            &mut self.current,
            &mut self.moment1,
            &mut self.moment2,
            gradient_flat,
            step_number,
            step_lr,
        );
        crate::algebraic_row_allocator::clamp_row_deltas_rms(
            &mut self.current,
            baseline_flat,
            row_width,
            crate::fact_compiler::optimizer::MAX_ROW_DELTA_RMS,
        );
    }
}
