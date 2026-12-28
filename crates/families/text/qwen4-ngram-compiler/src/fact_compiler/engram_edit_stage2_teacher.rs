//! 3-mode (`Off`, `Turn-1 High`, `Multi-turn High`) Layer-1 PLE `flat_gated_values` teacher extraction.
//!
//! Matches `flat_gated_values = alpha * (W_V * z)` directly (`arXiv:2610.10533` Appendix A.3.2 Eq. 25)
//! before `grouped_rms_norm` + `Conv1D` so unedited baseline `Conv1D` unit-norm priors are cleanly
//! replaced rather than preserved, and `Conv1D` downstream matches automatically by composition.

use std::collections::{BTreeSet, HashMap};

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::row_bindings::{
    gather_scaled_embeddings_from_map, locate_prompt_pulse_positions,
};
use crate::forward::forward_until_ple_layer_input;
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::target_rows::{PhrasingTrainingSpec, TrainingSequencePlan};
use crate::weights::{PleLayerWeights, Qwen4LanguageWeights};

pub(crate) struct SingleModePleTarget {
    pub target_flat_gated: MlxArray,
    pub target_denom: MlxArray,
    pub target_alignment_scores: MlxArray,
    pub follower_target: Option<(MlxArray, MlxArray, MlxArray)>,
}

/// Realized 4-lane Layer-1 PLE `flat_gated_values` targets across `[Turn-1 Off, Turn-1 High, Multi-turn High]`.
pub(crate) struct MultiModePleTeacher {
    pub modes: [SingleModePleTarget; 3],
}

struct TeacherExtractEnv<'a> {
    config: &'a Qwen4CheckpointConfig,
    weights: &'a Qwen4LanguageWeights,
    ngram_store: &'a NgramShardFileStore,
    candidate_set: &'a BTreeSet<u64>,
    teacher_subset: &'a BTreeSet<u64>,
    solved_rows_map: &'a HashMap<u64, Vec<f32>>,
}

pub(crate) fn extract_multi_mode_ple_teacher(
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    ngram_store: &NgramShardFileStore,
    teacher_spec: &PhrasingTrainingSpec,
    candidate_set: &BTreeSet<u64>,
    solved_rows_map: &HashMap<u64, Vec<f32>>,
) -> Result<MultiModePleTeacher, Qwen4NgramCompilerError> {
    let ctx = runtime_integration::platform_bindings_context()?;
    let teacher_active: BTreeSet<u64> = teacher_spec.active_row_ids.iter().copied().collect();
    let subset = if teacher_active.is_empty() {
        candidate_set
    } else {
        &teacher_active
    };
    let env = TeacherExtractEnv {
        config,
        weights,
        ngram_store,
        candidate_set,
        teacher_subset: subset,
        solved_rows_map,
    };
    Ok(MultiModePleTeacher {
        modes: [
            extract_single_mode_target(&ctx, &env, &teacher_spec.sequence)?,
            extract_single_mode_target(&ctx, &env, &teacher_spec.thinking_sequence)?,
            extract_single_mode_target(&ctx, &env, &teacher_spec.prior_context_thinking_sequence)?,
        ],
    })
}

fn extract_single_mode_target(
    ctx: &MlxBindingsContext,
    env: &TeacherExtractEnv<'_>,
    plan: &TrainingSequencePlan,
) -> Result<SingleModePleTarget, Qwen4NgramCompilerError> {
    let ple_weights = env.weights.layers[env.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights at ngram_layer_index".to_owned(),
        })?;
    let prompt_tokens = &plan.full_token_ids[..plan.answer_start_index];
    let prompt_len = prompt_tokens.len();
    let hash_tables = env.ngram_store.hash_tables();
    let prompt_row_ids = hash_tables.row_ids(&hash_tables.initial_context(), prompt_tokens);
    let (anchors, followers, _) = locate_prompt_pulse_positions(
        &prompt_row_ids,
        prompt_len,
        hash_tables.head_count(),
        env.candidate_set,
        env.teacher_subset,
    );
    let anchor_pos = anchors.first().copied().unwrap_or(0);
    let lanes_in = forward_until_ple_layer_input(ctx, env.config, env.weights, prompt_tokens)?;
    let (gated_2d, scores_2d) = evaluate_prompt_gated_2d(
        ctx,
        (env.config, ple_weights, env.ngram_store),
        &lanes_in,
        (&prompt_row_ids, prompt_len),
        env.solved_rows_map,
    )?;
    let (target_flat_gated, target_denom, target_alignment_scores) =
        slice_gated_and_score(ctx, &gated_2d, &scores_2d, anchor_pos as i32)?;
    let follower_target = match followers.first().copied() {
        Some(f_pos) if f_pos > anchor_pos => Some(slice_gated_and_score(
            ctx,
            &gated_2d,
            &scores_2d,
            f_pos as i32,
        )?),
        _ => None,
    };
    Ok(SingleModePleTarget {
        target_flat_gated,
        target_denom,
        target_alignment_scores,
        follower_target,
    })
}

fn slice_gated_and_score(
    ctx: &MlxBindingsContext,
    gated_2d: &MlxArray,
    scores_2d: &MlxArray,
    pos: i32,
) -> Result<(MlxArray, MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let pos_idx = MlxArray::from_i32(&[pos], &[1])?;
    let gated = ctx.take_axis(gated_2d, &pos_idx, 0)?;
    let denom = ctx.add(
        &ctx.mean_axis(&ctx.square(&gated)?, -1, true)?,
        &ctx.full(&[], 1e-5_f32, MlxDtype::Float32)?,
    )?;
    let scores = ctx.take_axis(scores_2d, &pos_idx, 0)?;
    gated.evaluate()?;
    denom.evaluate()?;
    scores.evaluate()?;
    Ok((gated, denom, scores))
}

pub(crate) fn evaluate_prompt_gated_2d(
    ctx: &MlxBindingsContext,
    (config, ple_weights, ngram_store): (
        &Qwen4CheckpointConfig,
        &PleLayerWeights,
        &NgramShardFileStore,
    ),
    lanes_in: &MlxArray,
    (prompt_row_ids, prompt_len): (&[u64], usize),
    row_map: &HashMap<u64, Vec<f32>>,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let scaled_host = gather_scaled_embeddings_from_map(ngram_store, prompt_row_ids, row_map)?;
    let emb_arr = ctx.astype(
        &MlxArray::from_f32(
            &scaled_host,
            &[1, prompt_len as i32, config.ngram_embedding_width as i32],
        )?,
        lanes_in.dtype(),
    )?;
    let proj = compute_ple_gated_values(ctx, config, ple_weights, lanes_in, &emb_arr)?;
    let lanes = config.residual_lane_count as i32;
    let lane_width = lanes * config.hidden_size as i32;
    Ok((
        ctx.reshape(
            &ctx.astype(&proj.flat_gated_values, MlxDtype::Float32)?,
            &[prompt_len as i32, lane_width],
        )?,
        ctx.reshape(
            &ctx.astype(&proj.scaled_alignment_scores, MlxDtype::Float32)?,
            &[prompt_len as i32, lanes],
        )?,
    ))
}
