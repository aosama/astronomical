//! `EngramEdit` Stage-0 local Layer-1 PLE gate pre-opening and primary realized target extraction.

use std::collections::{BTreeSet, HashMap};

use mlx_bridge::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::row_bindings::{
    GatherEmbeddingSpec, apply_clipped_adam_step, assemble_row_matrix_and_slots,
    build_frozen_and_gather_arrays, build_single_input_value_and_grad,
    gather_differentiable_ngram_embeddings, gather_scaled_embeddings_from_map,
    locate_prompt_pulse_positions, softplus_best_lane_deficit_mean,
};
use crate::forward::forward_until_ple_layer_input;
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::target_rows::PhrasingTrainingSpec;
use crate::weights::{PleLayerWeights, Qwen4LanguageWeights};

const STAGE0_GATE_PREOPEN_STEPS: usize = 45;
const STAGE0_TARGET_BEST_LANE_SCORE: f32 = 3.0;

pub(crate) struct RealizedPrimaryPleTarget {
    pub target_flat_gated: MlxArray,
    pub target_alignment_scores: MlxArray,
    pub follower_target: Option<(MlxArray, MlxArray)>,
}

struct Stage0ClosureContext {
    config: Qwen4CheckpointConfig,
    ple_weights: PleLayerWeights,
    lanes_in: MlxArray,
    frozen_rows: MlxArray,
    gather_indices: MlxArray,
    pulse_positions: MlxArray,
    base_pulse_values: MlxArray,
    base_rows: MlxArray,
    prompt_len: i32,
    weight_scale: f32,
}

/// Pre-opens Layer-1 PLE relevance gates (`max_lane_score >= 3.0`, `gate >= 0.85`) on `primary_rows`
/// locally in `< 0.08s` while keeping `W_V * z` anchored to baseline.
pub(crate) fn pre_open_primary_ple_gates_locally(
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    ngram_store: &NgramShardFileStore,
    baseline_unscaled_by_row: &HashMap<u64, Vec<f32>>,
    primary_spec: &PhrasingTrainingSpec,
    primary_rows: &[u64],
    candidate_set: &BTreeSet<u64>,
) -> Result<HashMap<u64, Vec<f32>>, Qwen4NgramCompilerError> {
    let ctx = runtime_integration::platform_bindings_context()?;
    let prompt_tokens =
        &primary_spec.sequence.full_token_ids[..primary_spec.sequence.answer_start_index];
    let prompt_len = prompt_tokens.len();
    let hash_tables = ngram_store.hash_tables();
    let prompt_row_ids = hash_tables.row_ids(&hash_tables.initial_context(), prompt_tokens);
    let primary_set: BTreeSet<u64> = primary_rows.iter().copied().collect();
    let (anchors, followers, _) = locate_prompt_pulse_positions(
        &prompt_row_ids,
        prompt_len,
        hash_tables.head_count(),
        candidate_set,
        &primary_set,
    );
    let mut pulse_indices: Vec<i32> = anchors.iter().map(|&pos| pos as i32).collect();
    pulse_indices.extend(followers.iter().map(|&pos| pos as i32));
    if pulse_indices.is_empty() || primary_rows.is_empty() {
        return Ok(baseline_unscaled_by_row.clone());
    }
    let row_width = ngram_store.head_row_width();
    let (baseline_flat, slot_by_row) =
        assemble_row_matrix_and_slots(ngram_store, primary_rows, baseline_unscaled_by_row)?;
    let lanes_in = forward_until_ple_layer_input(&ctx, config, weights, prompt_tokens)?;
    let (frozen_rows, gather_indices) = build_frozen_and_gather_arrays(
        ngram_store,
        &prompt_row_ids,
        &slot_by_row,
        baseline_unscaled_by_row,
        row_width,
    )?;
    let pulse_pos_arr = MlxArray::from_i32(&pulse_indices, &[pulse_indices.len() as i32])?;
    let evaluator = build_stage0_gate_preopen_evaluator(Stage0EvaluatorRequest {
        ctx: &ctx,
        config,
        weights,
        ngram_store,
        lanes_in: &lanes_in,
        frozen_rows: &frozen_rows,
        gather_indices: &gather_indices,
        pulse_pos_arr: &pulse_pos_arr,
        baseline_flat: &baseline_flat,
        row_count: primary_rows.len(),
        prompt_len: prompt_len as i32,
    })?;
    let opened_flat =
        run_stage0_gate_preopen_loop(&evaluator, baseline_flat, primary_rows.len(), row_width)?;
    let mut warm_map = baseline_unscaled_by_row.clone();
    for (slot, &row_id) in primary_rows.iter().enumerate() {
        warm_map.insert(
            row_id,
            opened_flat[slot * row_width..(slot + 1) * row_width].to_vec(),
        );
    }
    Ok(warm_map)
}

struct Stage0EvaluatorRequest<'a> {
    ctx: &'a MlxBindingsContext,
    config: &'a Qwen4CheckpointConfig,
    weights: &'a Qwen4LanguageWeights,
    ngram_store: &'a NgramShardFileStore,
    lanes_in: &'a MlxArray,
    frozen_rows: &'a MlxArray,
    gather_indices: &'a MlxArray,
    pulse_pos_arr: &'a MlxArray,
    baseline_flat: &'a [f32],
    row_count: usize,
    prompt_len: i32,
}

fn build_stage0_gate_preopen_evaluator(
    req: Stage0EvaluatorRequest<'_>,
) -> Result<mlx_bridge::MlxClosureValueAndGrad, Qwen4NgramCompilerError> {
    let row_width = req.ngram_store.head_row_width() as i32;
    let weight_scale = req.ngram_store.embedding_weight_scale().unwrap_or(1.0);
    let ple_weights = req.weights.layers[req.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights".to_owned(),
        })?;
    let base_arr = MlxArray::from_f32(req.baseline_flat, &[req.row_count as i32, row_width])?;
    let base_pulse_values =
        compute_stage0_baseline_pulse_values(&req, ple_weights, &base_arr, weight_scale)?;
    let closure_ctx = retain_stage0_closure_context(
        &req,
        ple_weights,
        &base_arr,
        base_pulse_values,
        weight_scale,
    )?;
    build_single_input_value_and_grad(
        "evaluate_stage0_gate_preopen_loss",
        move |inner_ctx, rows| {
            Ok(vec![evaluate_stage0_gate_preopen_loss(
                inner_ctx,
                &closure_ctx,
                rows,
            )?])
        },
    )
}

fn compute_stage0_baseline_pulse_values(
    req: &Stage0EvaluatorRequest<'_>,
    ple_weights: &PleLayerWeights,
    base_arr: &MlxArray,
    weight_scale: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let spec = GatherEmbeddingSpec {
        token_count: req.prompt_len,
        embedding_width: req.config.ngram_embedding_width as i32,
        weight_scale,
    };
    let base_scaled = gather_differentiable_ngram_embeddings(
        req.ctx,
        req.frozen_rows,
        base_arr,
        req.gather_indices,
        spec,
    )?;
    let base_emb = req.ctx.astype(&base_scaled, req.lanes_in.dtype())?;
    let base_val_3d = ple_weights.value_projection.apply(req.ctx, &base_emb)?;
    let base_val_2d = req.ctx.reshape(
        &req.ctx.astype(&base_val_3d, MlxDtype::Float32)?,
        &[req.prompt_len, req.config.hidden_size as i32],
    )?;
    let base_pulse_values = req.ctx.take_axis(&base_val_2d, req.pulse_pos_arr, 0)?;
    base_pulse_values.evaluate()?;
    Ok(base_pulse_values)
}

fn retain_stage0_closure_context(
    req: &Stage0EvaluatorRequest<'_>,
    ple_weights: &PleLayerWeights,
    base_arr: &MlxArray,
    base_pulse_values: MlxArray,
    weight_scale: f32,
) -> Result<Stage0ClosureContext, Qwen4NgramCompilerError> {
    Ok(Stage0ClosureContext {
        config: req.config.clone(),
        ple_weights: ple_weights.retain_clone()?,
        lanes_in: req.lanes_in.retain()?,
        frozen_rows: req.frozen_rows.retain()?,
        gather_indices: req.gather_indices.retain()?,
        pulse_positions: req.pulse_pos_arr.retain()?,
        base_pulse_values,
        base_rows: base_arr.retain()?,
        prompt_len: req.prompt_len,
        weight_scale,
    })
}

fn evaluate_stage0_gate_preopen_loss(
    ctx: &MlxBindingsContext,
    stage0: &Stage0ClosureContext,
    trainable_rows: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let spec = GatherEmbeddingSpec {
        token_count: stage0.prompt_len,
        embedding_width: stage0.config.ngram_embedding_width as i32,
        weight_scale: stage0.weight_scale,
    };
    let scaled = gather_differentiable_ngram_embeddings(
        ctx,
        &stage0.frozen_rows,
        trainable_rows,
        &stage0.gather_indices,
        spec,
    )?;
    let emb = ctx.astype(&scaled, stage0.lanes_in.dtype())?;
    let proj = compute_ple_gated_values(
        ctx,
        &stage0.config,
        &stage0.ple_weights,
        &stage0.lanes_in,
        &emb,
    )?;
    let scores_2d = ctx.reshape(
        &ctx.astype(&proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[stage0.prompt_len, stage0.config.residual_lane_count as i32],
    )?;
    let pulse_scores = ctx.take_axis(&scores_2d, &stage0.pulse_positions, 0)?;
    let gate_loss =
        softplus_best_lane_deficit_mean(ctx, &pulse_scores, STAGE0_TARGET_BEST_LANE_SCORE)?;
    let anchor_penalty = compute_stage0_value_and_row_anchor(ctx, stage0, &emb, trainable_rows)?;
    Ok(ctx.add(&gate_loss, &anchor_penalty)?)
}

fn compute_stage0_value_and_row_anchor(
    ctx: &MlxBindingsContext,
    stage0: &Stage0ClosureContext,
    emb: &MlxArray,
    trainable_rows: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let cur_val_2d = ctx.reshape(
        &ctx.astype(
            &stage0.ple_weights.value_projection.apply(ctx, emb)?,
            MlxDtype::Float32,
        )?,
        &[stage0.prompt_len, stage0.config.hidden_size as i32],
    )?;
    let cur_pulse_vals = ctx.take_axis(&cur_val_2d, &stage0.pulse_positions, 0)?;
    let val_keep = ctx.multiply_scalar(
        &ctx.mean(
            &ctx.square(&ctx.subtract(&cur_pulse_vals, &stage0.base_pulse_values)?)?,
            false,
        )?,
        0.25,
    )?;
    let row_keep = ctx.multiply_scalar(
        &ctx.mean(
            &ctx.square(&ctx.subtract(trainable_rows, &stage0.base_rows)?)?,
            false,
        )?,
        0.02,
    )?;
    Ok(ctx.add(&val_keep, &row_keep)?)
}

fn run_stage0_gate_preopen_loop(
    evaluator: &mlx_bridge::MlxClosureValueAndGrad,
    initial_flat: Vec<f32>,
    row_count: usize,
    row_width: usize,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let mut current = initial_flat;
    let mut moment1 = vec![0.0_f32; current.len()];
    let mut moment2 = vec![0.0_f32; current.len()];
    for step in 1..=STAGE0_GATE_PREOPEN_STEPS {
        let arr = MlxArray::from_f32(&current, &[row_count as i32, row_width as i32])?;
        let input_vec = MlxArrayVector::new(&[&arr])?;
        let (outputs, grads) = evaluator.apply(&input_vec)?;
        let loss = outputs.array_at(0, "stage0 loss")?.to_vec_f32()?[0];
        if step >= 8 && loss < 0.04 {
            break;
        }
        let grad_vec = grads.array_at(0, "stage0 grad")?.to_vec_f32()?;
        apply_clipped_adam_step(
            &mut current,
            &mut moment1,
            &mut moment2,
            &grad_vec,
            step,
            0.08,
        );
    }
    Ok(current)
}

pub(crate) fn extract_realized_primary_ple_target(
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    ngram_store: &NgramShardFileStore,
    primary_spec: &PhrasingTrainingSpec,
    candidate_set: &BTreeSet<u64>,
    rows_with_primary: &HashMap<u64, Vec<f32>>,
) -> Result<RealizedPrimaryPleTarget, Qwen4NgramCompilerError> {
    let ctx = runtime_integration::platform_bindings_context()?;
    let prompt_tokens =
        &primary_spec.sequence.full_token_ids[..primary_spec.sequence.answer_start_index];
    let hash_tables = ngram_store.hash_tables();
    let prompt_row_ids = hash_tables.row_ids(&hash_tables.initial_context(), prompt_tokens);
    let (anchors, followers, _) = locate_prompt_pulse_positions(
        &prompt_row_ids,
        prompt_tokens.len(),
        hash_tables.head_count(),
        candidate_set,
        candidate_set,
    );
    let (gated_2d, scores_2d) = evaluate_primary_ple_2d_outputs(
        &ctx,
        config,
        weights,
        ngram_store,
        prompt_tokens,
        &prompt_row_ids,
        rows_with_primary,
    )?;
    let anchor_idx = MlxArray::from_i32(&[anchors.first().copied().unwrap_or(0) as i32], &[1])?;
    let target_flat_gated = ctx.take_axis(&gated_2d, &anchor_idx, 0)?;
    let target_alignment_scores = ctx.take_axis(&scores_2d, &anchor_idx, 0)?;
    target_flat_gated.evaluate()?;
    target_alignment_scores.evaluate()?;
    let follower_target =
        extract_optional_follower_target(&ctx, &gated_2d, &scores_2d, &followers)?;
    Ok(RealizedPrimaryPleTarget {
        target_flat_gated,
        target_alignment_scores,
        follower_target,
    })
}

fn evaluate_primary_ple_2d_outputs(
    ctx: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    ngram_store: &NgramShardFileStore,
    prompt_tokens: &[u32],
    prompt_row_ids: &[u64],
    rows_with_primary: &HashMap<u64, Vec<f32>>,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let ple_weights = weights.layers[config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights at ngram_layer_index".to_owned(),
        })?;
    let prompt_len = prompt_tokens.len() as i32;
    let lanes_in = forward_until_ple_layer_input(ctx, config, weights, prompt_tokens)?;
    let scaled_host =
        gather_scaled_embeddings_from_map(ngram_store, prompt_row_ids, rows_with_primary)?;
    let emb_arr = ctx.astype(
        &MlxArray::from_f32(
            &scaled_host,
            &[1, prompt_len, config.ngram_embedding_width as i32],
        )?,
        lanes_in.dtype(),
    )?;
    let proj = compute_ple_gated_values(ctx, config, ple_weights, &lanes_in, &emb_arr)?;
    let lanes = config.residual_lane_count as i32;
    let gated_2d = ctx.reshape(
        &ctx.astype(&proj.flat_gated_values, MlxDtype::Float32)?,
        &[prompt_len, lanes * config.hidden_size as i32],
    )?;
    let scores_2d = ctx.reshape(
        &ctx.astype(&proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[prompt_len, lanes],
    )?;
    Ok((gated_2d, scores_2d))
}

fn extract_optional_follower_target(
    ctx: &MlxBindingsContext,
    gated_2d: &MlxArray,
    scores_2d: &MlxArray,
    followers: &[usize],
) -> Result<Option<(MlxArray, MlxArray)>, Qwen4NgramCompilerError> {
    let Some(&follower_pos) = followers.first() else {
        return Ok(None);
    };
    let f_idx = MlxArray::from_i32(&[follower_pos as i32], &[1])?;
    let f_gated = ctx.take_axis(gated_2d, &f_idx, 0)?;
    let f_scores = ctx.take_axis(scores_2d, &f_idx, 0)?;
    f_gated.evaluate()?;
    f_scores.evaluate()?;
    Ok(Some((f_gated, f_scores)))
}
