//! Shared row matrix assembly, frozen-table gather indexing, and clipped Adam updates
//! shared by full-model Stage-1 optimization and local Layer-1 PLE Stage-0/Stage-2 solvers.

use std::collections::{BTreeSet, HashMap};

use mlx_bridge::{
    MlxArray, MlxBindingsContext, MlxCError, MlxClosure, MlxClosureValueAndGrad, MlxDtype,
    value_and_grad_of_closure,
};
use qwen4_ngram_store::affine_row_codec::{dequantize_head_row_4bit, quantize_head_row_4bit};
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::optimizer::CompiledRowPayload;

const BIGRAM_REUSE_PENALTY_MULTIPLIER: f32 = 4.0;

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

/// Builds `(frozen_rows_array, gather_indices_array)` for `sequence_row_ids` where trainable rows
/// are indexed immediately after `frozen_rows_array` (`frozen_count + slot`).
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
            if let Some(override_row) = frozen_row_overrides.get(&row_id) {
                frozen_flat.extend_from_slice(override_row);
            } else {
                frozen_flat.extend_from_slice(&ngram_store.read_dequantized_head_row(row_id)?);
            }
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

/// Identifies `(anchor_positions, follower_positions, quiet_positions)` inside a prompt token slice.
#[must_use]
pub fn locate_prompt_pulse_positions(
    prompt_row_ids: &[u64],
    prompt_len: usize,
    head_count: usize,
    all_candidate_set: &BTreeSet<u64>,
    trainable_subset: &BTreeSet<u64>,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut candidate_hits = vec![0_usize; prompt_len];
    let mut subset_hits = vec![0_usize; prompt_len];
    for pos in 0..prompt_len {
        let slice = &prompt_row_ids[pos * head_count..(pos + 1) * head_count];
        candidate_hits[pos] = slice
            .iter()
            .filter(|id| all_candidate_set.contains(id))
            .count();
        subset_hits[pos] = slice
            .iter()
            .filter(|id| trainable_subset.contains(id))
            .count();
    }
    let max_hits = candidate_hits.iter().copied().max().unwrap_or(0);
    if max_hits == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let mut anchors = Vec::new();
    let mut followers = Vec::new();
    if let Some(prompt_anchor) = (0..prompt_len)
        .rev()
        .find(|&pos| candidate_hits[pos] == max_hits)
    {
        anchors.push(prompt_anchor);
        let next_pos = prompt_anchor + 1;
        if next_pos < prompt_len && subset_hits[next_pos] > 0 {
            followers.push(next_pos);
        }
    }
    let quiets: Vec<usize> = (0..prompt_len)
        .filter(|pos| subset_hits[*pos] > 0 && !anchors.contains(pos) && !followers.contains(pos))
        .collect();
    (anchors, followers, quiets)
}

/// Applies one elementwise-clipped (`[-5, 5]`) Adam parameter step in place.
pub fn apply_clipped_adam_step(
    params: &mut [f32],
    moment1: &mut [f32],
    moment2: &mut [f32],
    gradients: &[f32],
    step_number: usize,
    learning_rate: f32,
) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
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

/// Quantizes and dequantizes `primary_compiled` into `destination` so Stage 2 matches exact on-disk BF16 values.
pub fn insert_quantized_primary_rows(
    ngram_store: &NgramShardFileStore,
    primary_compiled: &[CompiledRowPayload],
    destination: &mut HashMap<u64, Vec<f32>>,
) {
    let group_size = ngram_store.group_size();
    for payload in primary_compiled {
        let quantized = quantize_head_row_4bit(&payload.unscaled_values, group_size);
        destination.insert(
            payload.global_row_id,
            dequantize_head_row_4bit(&quantized, group_size),
        );
    }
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

/// Shape and scaling metadata for [`gather_differentiable_ngram_embeddings`].
#[derive(Clone, Copy, Debug)]
pub struct GatherEmbeddingSpec {
    pub token_count: i32,
    pub embedding_width: i32,
    pub weight_scale: f32,
}

/// Concatenates `(frozen_rows, active_rows)`, gathers `gather_indices`, reshapes to
/// `[1, token_count, embedding_width]`, and applies `weight_scale`.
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
    let reshaped = ctx.reshape(&gathered, &[1, spec.token_count, spec.embedding_width])?;
    Ok(ctx.multiply_scalar(&reshaped, spec.weight_scale)?)
}

/// Computes normalized MSE `mean((actual - target)^2) / (mean(target^2) + 1e-6)`.
pub fn normalized_mse_against_denom(
    ctx: &MlxBindingsContext,
    actual: &MlxArray,
    target: &MlxArray,
    denom: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let diff_sq = ctx.square(&ctx.subtract(actual, target)?)?;
    Ok(ctx.divide(&ctx.mean(&diff_sq, false)?, denom)?)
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
