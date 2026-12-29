//! `EngramEdit` Stage-0 local Layer-1 PLE gate pre-opening across empty and multi-turn histories.

use std::collections::{BTreeSet, HashMap};

use mlx_bridge::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::row_bindings::{
    GatherEmbeddingSpec, apply_clipped_adam_step, assemble_row_matrix_and_slots,
    build_frozen_and_gather_arrays, build_single_input_value_and_grad,
    gather_differentiable_ngram_embeddings, softplus_all_lanes_deficit_mean,
};
use crate::forward::forward_until_ple_layer_input;
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::target_rows::{PhrasingTrainingSpec, TrainingSequencePlan};
use crate::weights::{PleLayerWeights, Qwen4LanguageWeights};

const STAGE0_GATE_PREOPEN_STEPS: usize = 36;
const STAGE0_TARGET_ALL_LANE_SCORE: f32 = 4.0;

struct Stage0TrajectoryBinding {
    lanes_in: MlxArray,
    frozen_rows: MlxArray,
    gather_indices: MlxArray,
    pulse_positions: MlxArray,
    base_pulse_values: MlxArray,
    prompt_len: i32,
}

struct Stage0ClosureContext {
    config: Qwen4CheckpointConfig,
    ple_weights: PleLayerWeights,
    trajectories: Vec<Stage0TrajectoryBinding>,
    base_rows: MlxArray,
    weight_scale: f32,
}

/// Pre-opens Layer-1 PLE relevance gates (`max_lane_score >= 2.6`) on `trainable_rows` locally across
/// `Off`, `High`, and multi-turn Layer-0 states while anchoring `W_V * z` to baseline.
pub(crate) fn pre_open_group_ple_gates_locally(
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    ngram_store: &NgramShardFileStore,
    baseline_unscaled_by_row: &HashMap<u64, Vec<f32>>,
    representative_specs: &[&PhrasingTrainingSpec],
    trainable_rows: &[u64],
    candidate_set: &BTreeSet<u64>,
) -> Result<HashMap<u64, Vec<f32>>, Qwen4NgramCompilerError> {
    if trainable_rows.is_empty() {
        return Ok(baseline_unscaled_by_row.clone());
    }
    let ctx = runtime_integration::platform_bindings_context()?;
    let row_width = ngram_store.head_row_width();
    let (baseline_flat, slot_by_row) =
        assemble_row_matrix_and_slots(ngram_store, trainable_rows, baseline_unscaled_by_row)?;
    let base_arr = MlxArray::from_f32(
        &baseline_flat,
        &[trainable_rows.len() as i32, row_width as i32],
    )?;
    let trainable_set: BTreeSet<u64> = trainable_rows.iter().copied().collect();
    let mut sequence_refs: Vec<&TrainingSequencePlan> =
        Vec::with_capacity(representative_specs.len() * 2 + 1);
    for spec in representative_specs {
        sequence_refs.push(&spec.sequence);
        sequence_refs.push(&spec.thinking_sequence);
        if spec.is_primary {
            sequence_refs.push(&spec.prior_context_thinking_sequence);
        }
    }
    let trajectories = build_stage0_trajectories(
        Stage0TrajectoryEnv {
            ctx: &ctx,
            config,
            weights,
            ngram_store,
            baseline_unscaled_by_row,
            slot_by_row: &slot_by_row,
            base_arr: &base_arr,
        },
        (candidate_set, &trainable_set),
        &sequence_refs,
    )?;
    if trajectories.is_empty() {
        return Ok(baseline_unscaled_by_row.clone());
    }
    let evaluator =
        build_stage0_gate_preopen_evaluator(config, weights, ngram_store, trajectories, &base_arr)?;
    let opened_flat = run_local_ple_preopen_adam(
        &evaluator,
        baseline_flat,
        (trainable_rows.len(), row_width),
        (STAGE0_GATE_PREOPEN_STEPS, 1, 0.15),
        None,
    )?;
    let mut warm_map = baseline_unscaled_by_row.clone();
    for (slot, &row_id) in trainable_rows.iter().enumerate() {
        warm_map.insert(
            row_id,
            opened_flat[slot * row_width..(slot + 1) * row_width].to_vec(),
        );
    }
    Ok(warm_map)
}

struct Stage0TrajectoryEnv<'a> {
    ctx: &'a MlxBindingsContext,
    config: &'a Qwen4CheckpointConfig,
    weights: &'a Qwen4LanguageWeights,
    ngram_store: &'a NgramShardFileStore,
    baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    slot_by_row: &'a HashMap<u64, usize>,
    base_arr: &'a MlxArray,
}

fn build_stage0_trajectories(
    env: Stage0TrajectoryEnv<'_>,
    (_candidate_set, trainable_subset): (&BTreeSet<u64>, &BTreeSet<u64>),
    sequences: &[&TrainingSequencePlan],
) -> Result<Vec<Stage0TrajectoryBinding>, Qwen4NgramCompilerError> {
    let ple_weights = env.weights.layers[env.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights".to_owned(),
        })?;
    let hash_tables = env.ngram_store.hash_tables();
    let head_count = hash_tables.head_count();
    let row_width = env.ngram_store.head_row_width();
    let weight_scale = env.ngram_store.embedding_weight_scale().unwrap_or(1.0);
    let mut trajectories = Vec::with_capacity(sequences.len());
    for seq in sequences {
        let prompt_tokens = &seq.full_token_ids[..seq.answer_start_index];
        let prompt_len = prompt_tokens.len();
        let prompt_row_ids = hash_tables.row_ids(&hash_tables.initial_context(), prompt_tokens);
        // Pre-open Layer-1 PLE relevance gates at every prompt position where `trainable_subset`
        // fires so both Pass 1 (entity + boundary follower) and Pass 2 (possessive + relation)
        // start optimization outside the closed-gate sigmoid dead-zone.
        let pulse_indices: Vec<i32> = (0..prompt_len)
            .filter(|&pos| {
                prompt_row_ids[pos * head_count..(pos + 1) * head_count]
                    .iter()
                    .any(|row_id| trainable_subset.contains(row_id))
            })
            .map(|pos| pos as i32)
            .collect();
        if pulse_indices.is_empty() {
            continue;
        }
        let lanes_in =
            forward_until_ple_layer_input(env.ctx, env.config, env.weights, prompt_tokens)?;
        let (frozen_rows, gather_indices) = build_frozen_and_gather_arrays(
            env.ngram_store,
            &prompt_row_ids,
            env.slot_by_row,
            env.baseline_unscaled_by_row,
            row_width,
        )?;
        let pulse_positions = MlxArray::from_i32(&pulse_indices, &[pulse_indices.len() as i32])?;
        let base_pulse_values = compute_baseline_pulse_values(
            env.ctx,
            env.config,
            ple_weights,
            (&lanes_in, &frozen_rows, &gather_indices, &pulse_positions),
            env.base_arr,
            prompt_len as i32,
            weight_scale,
        )?;
        trajectories.push(Stage0TrajectoryBinding {
            lanes_in,
            frozen_rows,
            gather_indices,
            pulse_positions,
            base_pulse_values,
            prompt_len: prompt_len as i32,
        });
    }
    Ok(trajectories)
}

fn compute_baseline_pulse_values(
    ctx: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    (lanes_in, frozen_rows, gather_indices, pulse_pos): (
        &MlxArray,
        &MlxArray,
        &MlxArray,
        &MlxArray,
    ),
    base_arr: &MlxArray,
    prompt_len: i32,
    weight_scale: f32,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let spec = GatherEmbeddingSpec {
        batch_size: 1,
        token_count: prompt_len,
        embedding_width: config.ngram_embedding_width as i32,
        weight_scale,
    };
    let base_scaled =
        gather_differentiable_ngram_embeddings(ctx, frozen_rows, base_arr, gather_indices, spec)?;
    let base_emb = ctx.astype(&base_scaled, lanes_in.dtype())?;
    let base_val_3d = ple_weights.value_projection.apply(ctx, &base_emb)?;
    let base_val_2d = ctx.reshape(
        &ctx.astype(&base_val_3d, MlxDtype::Float32)?,
        &[prompt_len, config.hidden_size as i32],
    )?;
    let base_pulse_values = ctx.take_axis(&base_val_2d, pulse_pos, 0)?;
    base_pulse_values.evaluate()?;
    Ok(base_pulse_values)
}

fn build_stage0_gate_preopen_evaluator(
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    ngram_store: &NgramShardFileStore,
    trajectories: Vec<Stage0TrajectoryBinding>,
    base_arr: &MlxArray,
) -> Result<mlx_bridge::MlxClosureValueAndGrad, Qwen4NgramCompilerError> {
    let ple_weights = weights.layers[config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights".to_owned(),
        })?;
    let closure_ctx = Stage0ClosureContext {
        config: config.clone(),
        ple_weights: ple_weights.retain_clone()?,
        trajectories,
        base_rows: base_arr.retain()?,
        weight_scale: ngram_store.embedding_weight_scale().unwrap_or(1.0),
    };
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

fn evaluate_stage0_gate_preopen_loss(
    ctx: &MlxBindingsContext,
    stage0: &Stage0ClosureContext,
    trainable_rows: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let mut total_loss = ctx.full(&[], 0.0_f32, MlxDtype::Float32)?;
    for traj in &stage0.trajectories {
        let traj_loss = evaluate_single_stage0_trajectory(ctx, stage0, traj, trainable_rows)?;
        total_loss = ctx.add(&total_loss, &traj_loss)?;
    }
    let avg_traj_loss =
        ctx.multiply_scalar(&total_loss, 1.0 / stage0.trajectories.len().max(1) as f32)?;
    let row_keep = ctx.multiply_scalar(
        &ctx.mean(
            &ctx.square(&ctx.subtract(trainable_rows, &stage0.base_rows)?)?,
            false,
        )?,
        0.02,
    )?;
    Ok(ctx.add(&avg_traj_loss, &row_keep)?)
}

fn evaluate_single_stage0_trajectory(
    ctx: &MlxBindingsContext,
    stage0: &Stage0ClosureContext,
    traj: &Stage0TrajectoryBinding,
    trainable_rows: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let spec = GatherEmbeddingSpec {
        batch_size: 1,
        token_count: traj.prompt_len,
        embedding_width: stage0.config.ngram_embedding_width as i32,
        weight_scale: stage0.weight_scale,
    };
    let scaled = gather_differentiable_ngram_embeddings(
        ctx,
        &traj.frozen_rows,
        trainable_rows,
        &traj.gather_indices,
        spec,
    )?;
    let emb = ctx.astype(&scaled, traj.lanes_in.dtype())?;
    let proj = compute_ple_gated_values(
        ctx,
        &stage0.config,
        &stage0.ple_weights,
        &traj.lanes_in,
        &emb,
    )?;
    let scores_2d = ctx.reshape(
        &ctx.astype(&proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[traj.prompt_len, stage0.config.residual_lane_count as i32],
    )?;
    let pulse_scores = ctx.take_axis(&scores_2d, &traj.pulse_positions, 0)?;
    let gate_loss =
        softplus_all_lanes_deficit_mean(ctx, &pulse_scores, STAGE0_TARGET_ALL_LANE_SCORE)?;
    let val_keep = compute_trajectory_value_anchor_penalty(ctx, stage0, traj, &emb)?;
    Ok(ctx.add(&gate_loss, &val_keep)?)
}

fn compute_trajectory_value_anchor_penalty(
    ctx: &MlxBindingsContext,
    stage0: &Stage0ClosureContext,
    traj: &Stage0TrajectoryBinding,
    emb: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let raw_values = stage0.ple_weights.value_projection.apply(ctx, emb)?;
    let cur_val_2d = ctx.reshape(
        &ctx.astype(&raw_values, MlxDtype::Float32)?,
        &[traj.prompt_len, stage0.config.hidden_size as i32],
    )?;
    let cur_pulse_vals = ctx.take_axis(&cur_val_2d, &traj.pulse_positions, 0)?;
    let diff_sq = ctx.square(&ctx.subtract(&cur_pulse_vals, &traj.base_pulse_values)?)?;
    Ok(ctx.multiply_scalar(&ctx.mean(&diff_sq, false)?, 0.25)?)
}

pub(crate) fn run_local_ple_preopen_adam(
    evaluator: &mlx_bridge::MlxClosureValueAndGrad,
    initial_flat: Vec<f32>,
    (row_count, row_width): (usize, usize),
    (max_steps, min_stop_step, learning_rate): (usize, usize, f32),
    clamp_against_baseline: Option<(&[f32], f32)>,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let mut current = initial_flat;
    let mut moment1 = vec![0.0_f32; current.len()];
    let mut moment2 = vec![0.0_f32; current.len()];
    for step in 1..=max_steps {
        let arr = MlxArray::from_f32(&current, &[row_count as i32, row_width as i32])?;
        let input_vec = MlxArrayVector::new(&[&arr])?;
        let (outputs, grads) = evaluator.apply(&input_vec)?;
        let loss = outputs.array_at(0, "stage0 loss")?.to_vec_f32()?[0];
        if step >= min_stop_step && loss < 0.04 {
            break;
        }
        let grad_vec = grads.array_at(0, "stage0 grad")?.to_vec_f32()?;
        apply_clipped_adam_step(
            &mut current,
            &mut moment1,
            &mut moment2,
            &grad_vec,
            step,
            learning_rate,
        );
        if let Some((baseline, max_rms)) = clamp_against_baseline {
            crate::algebraic_row_allocator::clamp_row_deltas_rms(
                &mut current,
                baseline,
                row_width,
                max_rms,
            );
        }
    }
    Ok(current)
}
