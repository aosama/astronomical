//! Multi-mode (`Off`, `High`, `Multi-turn`) Layer-1 PLE relevance gate opening and consistency losses.

use std::collections::HashMap;

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::row_bindings::softplus_all_lanes_deficit_mean;
use crate::forward::forward_until_ple_layer_input;
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::target_rows::TrainingSequencePlan;
use crate::weights::Qwen4LanguageWeights;

// Gentle 4-lane PLE score (`s = 4.0` -> `gate = sigmoid(sqrt(4.0)) = 0.88`) exits Qwen4's `-60`
// closed-gate dead zone across `Off`, `High`, and multi-turn states without over-saturating residuals.
const TARGET_PLE_ALIGNMENT_SCORE: f32 = 4.0;
const PLE_GATE_OPENING_WEIGHT_FP32: f32 = 0.020;
const PLE_GATE_OPENING_WEIGHT_STE: f32 = 0.008;

pub(crate) struct ConsolidatedGateInvariance {
    pub flat_turn1_positions: MlxArray,
    pub turn1_pulse_lanes: MlxArray,
    pub alternate_pulse_lanes: MlxArray,
}

impl ConsolidatedGateInvariance {
    pub(crate) fn retain_clone(&self) -> Result<Self, Qwen4NgramCompilerError> {
        Ok(Self {
            flat_turn1_positions: self.flat_turn1_positions.retain()?,
            turn1_pulse_lanes: self.turn1_pulse_lanes.retain()?,
            alternate_pulse_lanes: self.alternate_pulse_lanes.retain()?,
        })
    }
}

pub(crate) fn compute_ple_gate_opening_loss(
    ctx: &MlxBindingsContext,
    ple_alignment_scores: &MlxArray,
    trainable_positions: Option<&MlxArray>,
    use_ste: bool,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let Some(positions) = trainable_positions else {
        return Ok(ctx.full(&[], 0.0_f32, MlxDtype::Float32)?);
    };
    let active_scores = ctx.take_axis(ple_alignment_scores, positions, 0)?;
    let mean_deficit =
        softplus_all_lanes_deficit_mean(ctx, &active_scores, TARGET_PLE_ALIGNMENT_SCORE)?;
    let gate_weight = if use_ste {
        PLE_GATE_OPENING_WEIGHT_STE
    } else {
        PLE_GATE_OPENING_WEIGHT_FP32
    };
    Ok(ctx.multiply_scalar(&mean_deficit, gate_weight)?)
}

pub(crate) fn compute_consolidated_ple_consistency_loss(
    ctx: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    gate_invariance: Option<&ConsolidatedGateInvariance>,
    (tensor_batch_size, max_tokens): (usize, usize),
    scaled_emb: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let Some(inv) = gate_invariance else {
        return Ok(ctx.full(&[], 0.0_f32, MlxDtype::Float32)?);
    };
    let Some(ple_weights) = weights
        .layers
        .get(config.ngram_layer_index)
        .and_then(|layer| layer.ple.as_ref())
    else {
        return Ok(ctx.full(&[], 0.0_f32, MlxDtype::Float32)?);
    };
    let total_tokens = (tensor_batch_size * max_tokens) as i32;
    let emb_width = config.ngram_embedding_width as i32;
    let flat_emb = ctx.reshape(scaled_emb, &[1, total_tokens, emb_width])?;
    let pulse_emb = ctx.astype(
        &ctx.take_axis(&flat_emb, &inv.flat_turn1_positions, 1)?,
        inv.turn1_pulse_lanes.dtype(),
    )?;
    let turn1_proj =
        compute_ple_gated_values(ctx, config, ple_weights, &inv.turn1_pulse_lanes, &pulse_emb)?;
    let alt_proj = compute_ple_gated_values(
        ctx,
        config,
        ple_weights,
        &inv.alternate_pulse_lanes,
        &pulse_emb,
    )?;
    score_alternate_gate_alignment(
        ctx,
        &turn1_proj,
        &alt_proj,
        inv.alternate_pulse_lanes.shape()[1],
        config.residual_lane_count as i32,
    )
}

fn score_alternate_gate_alignment(
    ctx: &MlxBindingsContext,
    turn1_proj: &crate::forward::ple_ngram::PleGatedProjection,
    alt_proj: &crate::forward::ple_ngram::PleGatedProjection,
    alt_pulse_count: i32,
    lane_count: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let target_gates =
        ctx.stop_gradient(&ctx.astype(&turn1_proj.lane_gates, MlxDtype::Float32)?)?;
    let alt_gates = ctx.astype(&alt_proj.lane_gates, MlxDtype::Float32)?;
    let gate_diff_sq = ctx.square(&ctx.subtract(&alt_gates, &target_gates)?)?;
    let gate_match = ctx.multiply_scalar(&ctx.mean(&gate_diff_sq, false)?, 0.08)?;
    let alt_scores = ctx.reshape(
        &ctx.astype(&alt_proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[alt_pulse_count, lane_count],
    )?;
    let gate_def = softplus_all_lanes_deficit_mean(ctx, &alt_scores, TARGET_PLE_ALIGNMENT_SCORE)?;
    Ok(ctx.add(&gate_match, &ctx.multiply_scalar(&gate_def, 0.04)?)?)
}

pub(crate) fn build_consolidated_gate_invariance(
    ctx: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    ngram_store: &NgramShardFileStore,
    sequences: &[TrainingSequencePlan],
    (per_seq_lanes, per_seq_row_ids): (&[MlxArray], &[Vec<u64>]),
    (max_tokens, trainable_slot_by_row): (usize, &HashMap<u64, usize>),
) -> Result<Option<ConsolidatedGateInvariance>, Qwen4NgramCompilerError> {
    let mut acc = InvarianceChunkAccumulator::default();
    for (batch_idx, seq) in sequences.iter().enumerate() {
        append_sequence_invariance_chunks(
            ctx,
            (config, weights, ngram_store),
            seq,
            (&per_seq_lanes[batch_idx], &per_seq_row_ids[batch_idx]),
            (batch_idx * max_tokens, trainable_slot_by_row),
            &mut acc,
        )?;
    }
    if acc.flat_turn1_pos.is_empty() {
        return Ok(None);
    }
    let turn1_refs: Vec<&MlxArray> = acc.turn1_chunks.iter().collect();
    let alt_refs: Vec<&MlxArray> = acc.alt_chunks.iter().collect();
    let turn1_pulse_lanes = ctx.concatenate_axis(&turn1_refs, 1)?;
    let alternate_pulse_lanes = ctx.concatenate_axis(&alt_refs, 1)?;
    turn1_pulse_lanes.evaluate()?;
    alternate_pulse_lanes.evaluate()?;
    Ok(Some(ConsolidatedGateInvariance {
        flat_turn1_positions: MlxArray::from_i32(
            &acc.flat_turn1_pos,
            &[acc.flat_turn1_pos.len() as i32],
        )?,
        turn1_pulse_lanes,
        alternate_pulse_lanes,
    }))
}

#[derive(Default)]
struct InvarianceChunkAccumulator {
    flat_turn1_pos: Vec<i32>,
    turn1_chunks: Vec<MlxArray>,
    alt_chunks: Vec<MlxArray>,
}

fn append_sequence_invariance_chunks(
    ctx: &MlxBindingsContext,
    (config, weights, ngram_store): (
        &Qwen4CheckpointConfig,
        &Qwen4LanguageWeights,
        &NgramShardFileStore,
    ),
    seq: &TrainingSequencePlan,
    (seq_lanes, seq_row_ids): (&MlxArray, &[u64]),
    (base_offset, trainable_slot_by_row): (usize, &HashMap<u64, usize>),
    acc: &mut InvarianceChunkAccumulator,
) -> Result<(), Qwen4NgramCompilerError> {
    let hash_tables = ngram_store.hash_tables();
    let head_count = hash_tables.head_count();
    let turn1_pos = collect_trainable_positions_up_to(
        seq_row_ids,
        seq.answer_start_index,
        head_count,
        trainable_slot_by_row,
    );
    if turn1_pos.is_empty() {
        return Ok(());
    }
    for alt_tokens in &seq.extra_gate_invariance_prompts {
        let alt_rows = hash_tables.row_ids(&hash_tables.initial_context(), alt_tokens);
        let alt_pos = collect_trainable_positions_up_to(
            &alt_rows,
            alt_tokens.len(),
            head_count,
            trainable_slot_by_row,
        );
        let shared_len = turn1_pos.len().min(alt_pos.len());
        if shared_len == 0 {
            continue;
        }
        let turn1_pos_arr = MlxArray::from_i32(&turn1_pos[..shared_len], &[shared_len as i32])?;
        let alt_all = forward_until_ple_layer_input(ctx, config, weights, alt_tokens)?;
        let alt_pos_arr = MlxArray::from_i32(&alt_pos[..shared_len], &[shared_len as i32])?;
        acc.turn1_chunks
            .push(ctx.take_axis(seq_lanes, &turn1_pos_arr, 1)?);
        acc.alt_chunks
            .push(ctx.take_axis(&alt_all, &alt_pos_arr, 1)?);
        let base = base_offset as i32;
        acc.flat_turn1_pos
            .extend(turn1_pos[..shared_len].iter().map(|&pos| base + pos));
    }
    Ok(())
}

pub(crate) fn collect_batched_trainable_positions(
    sequences: &[TrainingSequencePlan],
    per_seq_row_ids: &[Vec<u64>],
    max_tokens: usize,
    head_count: usize,
    trainable_slot_by_row: &HashMap<u64, usize>,
) -> Result<Option<MlxArray>, Qwen4NgramCompilerError> {
    let mut flat_positions = Vec::new();
    for (batch_idx, seq) in sequences.iter().enumerate() {
        let local_pos = collect_trainable_positions_up_to(
            &per_seq_row_ids[batch_idx],
            seq.answer_start_index,
            head_count,
            trainable_slot_by_row,
        );
        let base = (batch_idx * max_tokens) as i32;
        flat_positions.extend(local_pos.into_iter().map(|pos| base + pos));
    }
    if flat_positions.is_empty() {
        return Ok(None);
    }
    Ok(Some(MlxArray::from_i32(
        &flat_positions,
        &[flat_positions.len() as i32],
    )?))
}

fn collect_trainable_positions_up_to(
    seq_row_ids: &[u64],
    max_token_count: usize,
    head_count: usize,
    trainable_slot_by_row: &HashMap<u64, usize>,
) -> Vec<i32> {
    let mut positions = Vec::new();
    for token_position in 0..max_token_count {
        let token_rows =
            &seq_row_ids[token_position * head_count..(token_position + 1) * head_count];
        if token_rows
            .iter()
            .any(|row_id| trainable_slot_by_row.contains_key(row_id))
        {
            positions.push(token_position as i32);
        }
    }
    positions
}
