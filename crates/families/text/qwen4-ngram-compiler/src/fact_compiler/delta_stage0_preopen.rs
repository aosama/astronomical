//! Sub-50ms local Layer-1 PLE gate pre-opening directly on Stage 1a's shared `delta_table`,
//! lifting Qwen4's 4 HyperConnection gates out of the closed-gate sigmoid dead zone across
//! `Off`, `Turn-1 High`, and `Multi-turn High` trajectories before Step 1.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::delta_batch_prep::{PreparedDeltaBatch, inject_delta_embeddings};
use crate::fact_compiler::delta_target_solver::DeltaTargetSolveRequest;
use crate::fact_compiler::engram_edit_stage0::run_local_ple_preopen_adam;
use crate::fact_compiler::optimizer::MAX_ROW_DELTA_RMS;
use crate::fact_compiler::ple_gate_invariance::ConsolidatedGateInvariance;
use crate::fact_compiler::row_bindings::{
    build_single_input_value_and_grad, softplus_all_lanes_deficit_mean,
};
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::weights::PleLayerWeights;

const STAGE1A_GATE_PREOPEN_STEPS: usize = 28;
const STAGE1A_GATE_PREOPEN_TARGET_SCORE: f32 = 4.0;

struct DeltaPreopenContext {
    config: Qwen4CheckpointConfig,
    ple_weights: PleLayerWeights,
    head_count: i32,
    head_row_width: i32,
    weight_scale: f32,
    batches: Vec<DeltaPreopenBatch>,
}

struct DeltaPreopenBatch {
    tensor_batch_size: i32,
    max_tokens: i32,
    lanes_before_ple: MlxArray,
    baseline_scaled_embeddings: MlxArray,
    delta_gather_indices: MlxArray,
    trainable_positions: MlxArray,
    base_pulse_values: MlxArray,
    gate_invariance: Option<ConsolidatedGateInvariance>,
}

/// Pre-opens all 4 Layer-1 PLE lanes directly on `delta_table` while anchoring `W_V * z` to
/// baseline so Stage 1a enters the frozen 40-layer stack with active gradients on Step 1.
pub(crate) fn pre_open_delta_ple_gates_locally(
    request: &DeltaTargetSolveRequest<'_>,
    batches: &[PreparedDeltaBatch],
    delta_row_count: usize,
    head_count: usize,
    row_width: usize,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let zero_init = vec![0.0_f32; delta_row_count * row_width];
    let Some(ple_weights) = request.env.weights.layers[request.env.config.ngram_layer_index]
        .ple
        .as_ref()
    else {
        return Ok(zero_init);
    };
    let ctx = runtime_integration::platform_bindings_context()?;
    let preopen_batches = build_preopen_batches(&ctx, request, ple_weights, batches)?;
    if preopen_batches.is_empty() {
        return Ok(zero_init);
    }
    let preopen_ctx = DeltaPreopenContext {
        config: request.env.config.clone(),
        ple_weights: ple_weights.retain_clone()?,
        head_count: head_count as i32,
        head_row_width: row_width as i32,
        weight_scale: request
            .env
            .ngram_store
            .embedding_weight_scale()
            .unwrap_or(1.0),
        batches: preopen_batches,
    };
    let evaluator = build_single_input_value_and_grad("delta_stage0_preopen", move |c, delta| {
        Ok(vec![evaluate_delta_preopen_loss(c, &preopen_ctx, delta)?])
    })?;
    let zero_baseline = vec![0.0_f32; zero_init.len()];
    run_local_ple_preopen_adam(
        &evaluator,
        zero_init,
        (delta_row_count, row_width),
        (STAGE1A_GATE_PREOPEN_STEPS, 8, 0.16),
        Some((&zero_baseline, MAX_ROW_DELTA_RMS)),
    )
}

fn build_preopen_batches(
    ctx: &MlxBindingsContext,
    request: &DeltaTargetSolveRequest<'_>,
    ple_weights: &PleLayerWeights,
    batches: &[PreparedDeltaBatch],
) -> Result<Vec<DeltaPreopenBatch>, Qwen4NgramCompilerError> {
    let mut preopen_batches = Vec::with_capacity(batches.len());
    for batch in batches {
        let Some(trainable_positions) = &batch.tensors.trainable_positions else {
            continue;
        };
        let total_tokens = (batch.tensors.tensor_batch_size * batch.tensors.max_tokens) as i32;
        let base_emb = ctx.astype(
            &batch.baseline_scaled_embeddings,
            batch.tensors.lanes_before_ple.dtype(),
        )?;
        let base_vals = ple_weights.value_projection.apply(ctx, &base_emb)?;
        let base_vals_2d = ctx.reshape(
            &ctx.astype(&base_vals, MlxDtype::Float32)?,
            &[total_tokens, request.env.config.hidden_size as i32],
        )?;
        let base_pulse_values = ctx.take_axis(&base_vals_2d, trainable_positions, 0)?;
        base_pulse_values.evaluate()?;
        preopen_batches.push(DeltaPreopenBatch {
            tensor_batch_size: batch.tensors.tensor_batch_size as i32,
            max_tokens: batch.tensors.max_tokens as i32,
            lanes_before_ple: batch.tensors.lanes_before_ple.retain()?,
            baseline_scaled_embeddings: batch.baseline_scaled_embeddings.retain()?,
            delta_gather_indices: batch.delta_gather_indices.retain()?,
            trainable_positions: trainable_positions.retain()?,
            base_pulse_values,
            gate_invariance: batch
                .tensors
                .gate_invariance
                .as_ref()
                .map(ConsolidatedGateInvariance::retain_clone)
                .transpose()?,
        });
    }
    Ok(preopen_batches)
}

fn evaluate_delta_preopen_loss(
    ctx: &MlxBindingsContext,
    preopen: &DeltaPreopenContext,
    delta_table: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let mut total_loss = ctx.full(&[], 0.0_f32, MlxDtype::Float32)?;
    for batch in &preopen.batches {
        let batch_loss = evaluate_single_preopen_batch(ctx, preopen, batch, delta_table)?;
        total_loss = ctx.add(&total_loss, &batch_loss)?;
    }
    let avg_loss = ctx.multiply_scalar(&total_loss, 1.0 / preopen.batches.len().max(1) as f32)?;
    let reg = ctx.multiply_scalar(&ctx.mean(&ctx.square(delta_table)?, false)?, 0.02)?;
    Ok(ctx.add(&avg_loss, &reg)?)
}

fn evaluate_single_preopen_batch(
    ctx: &MlxBindingsContext,
    preopen: &DeltaPreopenContext,
    batch: &DeltaPreopenBatch,
    delta_table: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let lane_count = preopen.config.residual_lane_count as i32;
    let total_tokens = batch.tensor_batch_size * batch.max_tokens;
    let scaled = inject_delta_embeddings(
        ctx,
        delta_table,
        &batch.baseline_scaled_embeddings,
        &batch.delta_gather_indices,
        (
            batch.tensor_batch_size,
            batch.max_tokens,
            preopen.head_count,
            preopen.head_row_width,
        ),
        preopen.weight_scale,
    )?;
    let emb_cast = ctx.astype(&scaled, batch.lanes_before_ple.dtype())?;
    let gate_loss =
        compute_preopen_gate_deficit(ctx, preopen, batch, &emb_cast, total_tokens, lane_count)?;
    let val_anchor = compute_preopen_value_anchor(ctx, preopen, batch, &emb_cast, total_tokens)?;
    let alt_gate_loss =
        evaluate_preopen_alt_gates(ctx, preopen, batch, &scaled, total_tokens, lane_count)?;
    Ok(ctx.add(&ctx.add(&gate_loss, &val_anchor)?, &alt_gate_loss)?)
}

fn compute_preopen_gate_deficit(
    ctx: &MlxBindingsContext,
    preopen: &DeltaPreopenContext,
    batch: &DeltaPreopenBatch,
    emb_cast: &MlxArray,
    total_tokens: i32,
    lane_count: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let proj = compute_ple_gated_values(
        ctx,
        &preopen.config,
        &preopen.ple_weights,
        &batch.lanes_before_ple,
        emb_cast,
    )?;
    let scores_2d = ctx.reshape(
        &ctx.astype(&proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[total_tokens, lane_count],
    )?;
    let pulse_scores = ctx.take_axis(&scores_2d, &batch.trainable_positions, 0)?;
    softplus_all_lanes_deficit_mean(ctx, &pulse_scores, STAGE1A_GATE_PREOPEN_TARGET_SCORE)
}

fn compute_preopen_value_anchor(
    ctx: &MlxBindingsContext,
    preopen: &DeltaPreopenContext,
    batch: &DeltaPreopenBatch,
    emb_cast: &MlxArray,
    total_tokens: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let hidden_size = preopen.config.hidden_size as i32;
    let cur_vals = preopen.ple_weights.value_projection.apply(ctx, emb_cast)?;
    let cur_vals_2d = ctx.reshape(
        &ctx.astype(&cur_vals, MlxDtype::Float32)?,
        &[total_tokens, hidden_size],
    )?;
    let cur_pulse_vals = ctx.take_axis(&cur_vals_2d, &batch.trainable_positions, 0)?;
    let sq_diff = ctx.square(&ctx.subtract(&cur_pulse_vals, &batch.base_pulse_values)?)?;
    Ok(ctx.multiply_scalar(&ctx.mean(&sq_diff, false)?, 0.25)?)
}

fn evaluate_preopen_alt_gates(
    ctx: &MlxBindingsContext,
    preopen: &DeltaPreopenContext,
    batch: &DeltaPreopenBatch,
    scaled_embeddings: &MlxArray,
    total_tokens: i32,
    lane_count: i32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let Some(invariance) = &batch.gate_invariance else {
        return Ok(ctx.full(&[], 0.0_f32, MlxDtype::Float32)?);
    };
    let emb_width = preopen.head_count * preopen.head_row_width;
    let flat_emb = ctx.reshape(scaled_embeddings, &[1, total_tokens, emb_width])?;
    let pulse_emb = ctx.astype(
        &ctx.take_axis(&flat_emb, &invariance.flat_turn1_positions, 1)?,
        invariance.alternate_pulse_lanes.dtype(),
    )?;
    let alt_proj = compute_ple_gated_values(
        ctx,
        &preopen.config,
        &preopen.ple_weights,
        &invariance.alternate_pulse_lanes,
        &pulse_emb,
    )?;
    let alt_count = invariance.alternate_pulse_lanes.shape()[1];
    let alt_scores = ctx.reshape(
        &ctx.astype(&alt_proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[alt_count, lane_count],
    )?;
    let alt_deficit =
        softplus_all_lanes_deficit_mean(ctx, &alt_scores, STAGE1A_GATE_PREOPEN_TARGET_SCORE)?;
    Ok(ctx.multiply_scalar(&alt_deficit, 0.50)?)
}
