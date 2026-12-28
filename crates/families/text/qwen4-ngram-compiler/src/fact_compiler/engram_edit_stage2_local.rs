//! Token-compacted `[1, M_pulse, 8192]` Local Layer-1 PLE 3-mode (`Off`, `Turn-1 High`, `Multi-turn High`)
//! 4-bit STE paraphrase row solver (`< 0.35s`, `arXiv:2610.10533` Appendix A.3.2 Eq. 25-27).
//!
//! Compacts ONLY the active `(anchor, follower, quiet)` pulse tokens (`M_pulse <= 56` tokens total,
//! discarding ~1,280 frozen prefix/padding tokens!) into one `[1, M_pulse, 8192]` tensor so 240 steps
//! of `compute_ple_gated_values` + `fake_quantize_affine_4bit_ste` finish in `< 0.35s`.

use std::collections::{BTreeSet, HashMap};

use mlx_bridge::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::engram_edit_stage2_teacher::{
    MultiModePleTeacher, evaluate_prompt_gated_2d,
};
use crate::fact_compiler::optimizer::{
    CompiledRowPayload, MAX_ROW_DELTA_RMS, clamp_row_deltas_rms,
};
use crate::fact_compiler::row_bindings::{
    GatherEmbeddingSpec, RowStePenaltyContext, apply_clipped_adam_step,
    assemble_row_matrix_and_slots, build_reuse_regularization_weights,
    build_single_input_value_and_grad, gather_differentiable_ngram_embeddings,
    locate_prompt_pulse_positions, pack_compiled_rows, softplus_all_lanes_deficit_mean,
};
use crate::forward::forward_until_ple_layer_input;
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::target_rows::PhrasingTrainingSpec;
use crate::weights::{PleLayerWeights, Qwen4LanguageWeights};

const STAGE2_TOTAL_MICRO_STEPS: usize = 240;
const STAGE2_FP32_WARMUP_STEPS: usize = 150;
const STAGE2_TARGET_ALL_LANE_SCORE: f32 = 4.0;

pub(crate) struct Stage2SolveRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Qwen4LanguageWeights,
    pub ngram_store: &'a NgramShardFileStore,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub initial_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub frozen_with_locked: &'a HashMap<u64, Vec<f32>>,
    pub secondary_specs: &'a [&'a PhrasingTrainingSpec],
    pub secondary_row_ids: &'a [u64],
    pub all_candidate_set: &'a BTreeSet<u64>,
    pub teacher: &'a MultiModePleTeacher,
    pub base_l2_weight: f32,
}

struct CompactedPulseBatch {
    pulse_count: i32,
    pulse_lanes_in: MlxArray,
    frozen_rows: MlxArray,
    gather_indices: MlxArray,
    anchor_pack: Option<(MlxArray, MlxArray, MlxArray, MlxArray)>,
    follower_pack: Option<(MlxArray, MlxArray, MlxArray, MlxArray)>,
    quiet_pack: Option<(MlxArray, MlxArray, MlxArray)>,
}

type RolePack4 = (MlxArray, MlxArray, MlxArray, MlxArray);

fn retain_role_pack4(
    pack: &Option<RolePack4>,
) -> Result<Option<RolePack4>, Qwen4NgramCompilerError> {
    match pack {
        Some((p, t, d, s)) => Ok(Some((p.retain()?, t.retain()?, d.retain()?, s.retain()?))),
        None => Ok(None),
    }
}

impl CompactedPulseBatch {
    fn retain_clone(&self) -> Result<Self, Qwen4NgramCompilerError> {
        let quiet_pack = match &self.quiet_pack {
            Some((p, t, d)) => Some((p.retain()?, t.retain()?, d.retain()?)),
            None => None,
        };
        Ok(Self {
            pulse_count: self.pulse_count,
            pulse_lanes_in: self.pulse_lanes_in.retain()?,
            frozen_rows: self.frozen_rows.retain()?,
            gather_indices: self.gather_indices.retain()?,
            anchor_pack: retain_role_pack4(&self.anchor_pack)?,
            follower_pack: retain_role_pack4(&self.follower_pack)?,
            quiet_pack,
        })
    }
}

pub(crate) fn solve_secondary_ple_rows_locally(
    req: &Stage2SolveRequest<'_>,
) -> Result<Vec<CompiledRowPayload>, Qwen4NgramCompilerError> {
    if req.secondary_row_ids.is_empty() || req.secondary_specs.is_empty() {
        return Ok(Vec::new());
    }
    let ctx = runtime_integration::platform_bindings_context()?;
    let row_width = req.ngram_store.head_row_width();
    let row_count = req.secondary_row_ids.len();
    let secondary_set: BTreeSet<u64> = req.secondary_row_ids.iter().copied().collect();
    let (baseline_flat, slot_by_row) = assemble_row_matrix_and_slots(
        req.ngram_store,
        req.secondary_row_ids,
        req.baseline_unscaled_by_row,
    )?;
    let (initial_flat, _) = assemble_row_matrix_and_slots(
        req.ngram_store,
        req.secondary_row_ids,
        req.initial_unscaled_by_row,
    )?;
    let Some(compacted) = prepare_compacted_pulse_batch(&ctx, req, &slot_by_row, &secondary_set)?
    else {
        return Ok(pack_compiled_rows(
            req.secondary_row_ids,
            &initial_flat,
            row_width,
        ));
    };
    let reg_weights = build_reuse_regularization_weights(
        req.ngram_store,
        req.secondary_row_ids,
        req.base_l2_weight,
    )?;
    let baseline_arr = MlxArray::from_f32(&baseline_flat, &[row_count as i32, row_width as i32])?;
    let fp32_eval =
        build_stage2_grad_evaluator(req, &compacted, &baseline_arr, &reg_weights, false)?;
    let ste_eval = build_stage2_grad_evaluator(req, &compacted, &baseline_arr, &reg_weights, true)?;
    let solved_flat = run_stage2_local_ple_loop(
        &fp32_eval,
        &ste_eval,
        &baseline_flat,
        initial_flat,
        (row_count, row_width),
    )?;
    Ok(pack_compiled_rows(
        req.secondary_row_ids,
        &solved_flat,
        row_width,
    ))
}

enum PulseRole {
    Anchor(usize),
    Follower(usize),
    Quiet,
}

struct PulseAccumulator {
    lane_slices: Vec<MlxArray>,
    pulse_rows: Vec<u64>,
    roles: Vec<PulseRole>,
}

fn prepare_compacted_pulse_batch(
    ctx: &MlxBindingsContext,
    req: &Stage2SolveRequest<'_>,
    slot_by_row: &HashMap<u64, usize>,
    secondary_set: &BTreeSet<u64>,
) -> Result<Option<CompactedPulseBatch>, Qwen4NgramCompilerError> {
    let row_width = req.ngram_store.head_row_width();
    let mut acc = PulseAccumulator {
        lane_slices: Vec::new(),
        pulse_rows: Vec::new(),
        roles: Vec::new(),
    };
    for spec in req.secondary_specs {
        for (m_idx, plan) in [
            (0_usize, &spec.sequence),
            (1_usize, &spec.thinking_sequence),
            (2_usize, &spec.prior_context_thinking_sequence),
        ] {
            append_mode_pulse_tokens(
                ctx,
                req,
                (m_idx, plan),
                (slot_by_row, secondary_set),
                &mut acc,
            )?;
        }
    }
    if acc.lane_slices.is_empty() {
        return Ok(None);
    }
    let refs: Vec<&MlxArray> = acc.lane_slices.iter().collect();
    let pulse_lanes_in = ctx.concatenate_axis(&refs, 1)?;
    pulse_lanes_in.evaluate()?;
    let (frozen_rows, gather_indices) =
        crate::fact_compiler::row_bindings::build_frozen_and_gather_arrays(
            req.ngram_store,
            &acc.pulse_rows,
            slot_by_row,
            req.frozen_with_locked,
            row_width,
        )?;
    pack_compacted_targets(
        ctx,
        req,
        &pulse_lanes_in,
        &acc.pulse_rows,
        &acc.roles,
        (frozen_rows, gather_indices),
    )
}

fn append_mode_pulse_tokens(
    ctx: &MlxBindingsContext,
    req: &Stage2SolveRequest<'_>,
    (m_idx, plan): (usize, &crate::target_rows::TrainingSequencePlan),
    (slot_by_row, secondary_set): (&HashMap<u64, usize>, &BTreeSet<u64>),
    acc: &mut PulseAccumulator,
) -> Result<(), Qwen4NgramCompilerError> {
    let hash_tables = req.ngram_store.hash_tables();
    let head_count = hash_tables.head_count();
    let tokens = &plan.full_token_ids[..plan.answer_start_index];
    let p_rows = hash_tables.row_ids(&hash_tables.initial_context(), tokens);
    if !p_rows.iter().any(|id| slot_by_row.contains_key(id)) {
        return Ok(());
    }
    let (anchors, followers, quiets) = locate_prompt_pulse_positions(
        &p_rows,
        tokens.len(),
        head_count,
        req.all_candidate_set,
        secondary_set,
    );
    let Some(&a_pos) = anchors.first() else {
        return Ok(());
    };
    let lanes_all = forward_until_ple_layer_input(ctx, req.config, req.weights, tokens)?;
    if p_rows[a_pos * head_count..(a_pos + 1) * head_count]
        .iter()
        .any(|id| secondary_set.contains(id))
    {
        push_compacted_token(
            ctx,
            &lanes_all,
            &p_rows,
            (a_pos, head_count),
            PulseRole::Anchor(m_idx),
            acc,
        )?;
    }
    if let Some(f_pos) = followers.first().copied().filter(|&f| f > a_pos)
        && req.teacher.modes[m_idx].follower_target.is_some()
        && p_rows[f_pos * head_count..(f_pos + 1) * head_count]
            .iter()
            .any(|id| secondary_set.contains(id))
    {
        push_compacted_token(
            ctx,
            &lanes_all,
            &p_rows,
            (f_pos, head_count),
            PulseRole::Follower(m_idx),
            acc,
        )?;
    }
    for q_pos in quiets {
        push_compacted_token(
            ctx,
            &lanes_all,
            &p_rows,
            (q_pos, head_count),
            PulseRole::Quiet,
            acc,
        )?;
    }
    Ok(())
}

fn push_compacted_token(
    ctx: &MlxBindingsContext,
    lanes_all: &MlxArray,
    prompt_rows: &[u64],
    (pos, head_count): (usize, usize),
    role: PulseRole,
    acc: &mut PulseAccumulator,
) -> Result<(), Qwen4NgramCompilerError> {
    let idx = MlxArray::from_i32(&[pos as i32], &[1])?;
    acc.lane_slices.push(ctx.take_axis(lanes_all, &idx, 1)?);
    acc.pulse_rows
        .extend_from_slice(&prompt_rows[pos * head_count..(pos + 1) * head_count]);
    acc.roles.push(role);
    Ok(())
}

fn pack_compacted_targets(
    ctx: &MlxBindingsContext,
    req: &Stage2SolveRequest<'_>,
    pulse_lanes_in: &MlxArray,
    pulse_rows: &[u64],
    roles: &[PulseRole],
    (frozen_rows, gather_indices): (MlxArray, MlxArray),
) -> Result<Option<CompactedPulseBatch>, Qwen4NgramCompilerError> {
    let pulse_count = roles.len() as i32;
    let mut a_idx = Vec::new();
    let mut a_tgt = Vec::new();
    let mut a_den = Vec::new();
    let mut a_scr = Vec::new();
    let mut f_idx = Vec::new();
    let mut f_tgt = Vec::new();
    let mut f_den = Vec::new();
    let mut f_scr = Vec::new();
    let mut q_idx = Vec::new();
    for (p_idx, role) in roles.iter().enumerate() {
        match *role {
            PulseRole::Anchor(m_idx) => {
                let m = &req.teacher.modes[m_idx];
                a_idx.push(p_idx as i32);
                a_tgt.push(&m.target_flat_gated);
                a_den.push(&m.target_denom);
                a_scr.push(&m.target_alignment_scores);
            }
            PulseRole::Follower(m_idx) => {
                if let Some((fg, fd, fs)) = &req.teacher.modes[m_idx].follower_target {
                    f_idx.push(p_idx as i32);
                    f_tgt.push(fg);
                    f_den.push(fd);
                    f_scr.push(fs);
                }
            }
            PulseRole::Quiet => q_idx.push(p_idx as i32),
        }
    }
    if a_idx.is_empty() && f_idx.is_empty() && q_idx.is_empty() {
        return Ok(None);
    }
    let anchor_pack = if a_idx.is_empty() {
        None
    } else {
        Some(stack_role_pack(ctx, &a_idx, &a_tgt, &a_den, &a_scr)?)
    };
    let follower_pack = if f_idx.is_empty() {
        None
    } else {
        Some(stack_role_pack(ctx, &f_idx, &f_tgt, &f_den, &f_scr)?)
    };
    let quiet_pack = build_compacted_quiet_pack(ctx, req, pulse_lanes_in, pulse_rows, &q_idx)?;
    Ok(Some(CompactedPulseBatch {
        pulse_count,
        pulse_lanes_in: pulse_lanes_in.retain()?,
        frozen_rows,
        gather_indices,
        anchor_pack,
        follower_pack,
        quiet_pack,
    }))
}

fn stack_role_pack(
    ctx: &MlxBindingsContext,
    indices: &[i32],
    targets: &[&MlxArray],
    denoms: &[&MlxArray],
    scores: &[&MlxArray],
) -> Result<(MlxArray, MlxArray, MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let pos_arr = MlxArray::from_i32(indices, &[indices.len() as i32])?;
    let t_arr = ctx.concatenate_axis(targets, 0)?;
    let d_arr = ctx.concatenate_axis(denoms, 0)?;
    let s_arr = ctx.concatenate_axis(scores, 0)?;
    t_arr.evaluate()?;
    d_arr.evaluate()?;
    s_arr.evaluate()?;
    Ok((pos_arr, t_arr, d_arr, s_arr))
}

fn build_compacted_quiet_pack(
    ctx: &MlxBindingsContext,
    req: &Stage2SolveRequest<'_>,
    pulse_lanes_in: &MlxArray,
    pulse_rows: &[u64],
    quiet_indices: &[i32],
) -> Result<Option<(MlxArray, MlxArray, MlxArray)>, Qwen4NgramCompilerError> {
    if quiet_indices.is_empty() {
        return Ok(None);
    }
    let ple_weights = req.weights.layers[req.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights".to_owned(),
        })?;
    let pulse_count = pulse_lanes_in.shape()[1] as usize;
    let (base_2d, _) = evaluate_prompt_gated_2d(
        ctx,
        (req.config, ple_weights, req.ngram_store),
        pulse_lanes_in,
        (pulse_rows, pulse_count),
        req.baseline_unscaled_by_row,
    )?;
    let pos_arr = MlxArray::from_i32(quiet_indices, &[quiet_indices.len() as i32])?;
    let targets = ctx.take_axis(&base_2d, &pos_arr, 0)?;
    let denoms = ctx.add(
        &ctx.mean_axis(&ctx.square(&targets)?, -1, true)?,
        &ctx.full(&[], 1e-4_f32, MlxDtype::Float32)?,
    )?;
    targets.evaluate()?;
    denoms.evaluate()?;
    Ok(Some((pos_arr, targets, denoms)))
}

struct Stage2ClosureContext {
    config: Qwen4CheckpointConfig,
    ple_weights: PleLayerWeights,
    batch: CompactedPulseBatch,
    row_penalty: RowStePenaltyContext,
}

fn build_stage2_grad_evaluator(
    req: &Stage2SolveRequest<'_>,
    batch: &CompactedPulseBatch,
    baseline_arr: &MlxArray,
    reg_weights: &MlxArray,
    use_ste: bool,
) -> Result<mlx_bridge::MlxClosureValueAndGrad, Qwen4NgramCompilerError> {
    let ple_weights = req.weights.layers[req.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights".to_owned(),
        })?;
    let closure_ctx = Stage2ClosureContext {
        config: req.config.clone(),
        ple_weights: ple_weights.retain_clone()?,
        batch: batch.retain_clone()?,
        row_penalty: RowStePenaltyContext::from_store(
            req.ngram_store,
            baseline_arr,
            reg_weights,
            use_ste,
        )?,
    };
    build_single_input_value_and_grad("evaluate_stage2_ple_objective", move |ctx, rows| {
        Ok(vec![evaluate_stage2_ple_objective(
            ctx,
            &closure_ctx,
            rows,
        )?])
    })
}

fn evaluate_stage2_ple_objective(
    ctx: &MlxBindingsContext,
    s2: &Stage2ClosureContext,
    trainable_rows: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let active_rows = s2.row_penalty.quantize_if_ste(ctx, trainable_rows)?;
    let b = &s2.batch;
    let scaled = gather_differentiable_ngram_embeddings(
        ctx,
        &b.frozen_rows,
        &active_rows,
        &b.gather_indices,
        GatherEmbeddingSpec {
            batch_size: 1,
            token_count: b.pulse_count,
            embedding_width: s2.config.ngram_embedding_width as i32,
            weight_scale: s2.row_penalty.weight_scale,
        },
    )?;
    let emb_cast = ctx.astype(&scaled, b.pulse_lanes_in.dtype())?;
    let proj = compute_ple_gated_values(
        ctx,
        &s2.config,
        &s2.ple_weights,
        &b.pulse_lanes_in,
        &emb_cast,
    )?;
    let lanes = s2.config.residual_lane_count as i32;
    let gated_2d = ctx.reshape(
        &ctx.astype(&proj.flat_gated_values, MlxDtype::Float32)?,
        &[b.pulse_count, lanes * s2.config.hidden_size as i32],
    )?;
    let scores_2d = ctx.reshape(
        &ctx.astype(&proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[b.pulse_count, lanes],
    )?;
    let loss = accumulate_compacted_role_losses(ctx, b, (&gated_2d, &scores_2d))?;
    let reuse_reg = s2.row_penalty.reuse_penalty(ctx, trainable_rows)?;
    Ok(ctx.add(&loss, &reuse_reg)?)
}

fn accumulate_compacted_role_losses(
    ctx: &MlxBindingsContext,
    batch: &CompactedPulseBatch,
    (gated_2d, scores_2d): (&MlxArray, &MlxArray),
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let mut loss = ctx.full(&[], 0.0_f32, MlxDtype::Float32)?;
    if let Some((ap, at, ad, asc)) = &batch.anchor_pack {
        let a_loss = compute_pack_pulse_loss(ctx, (gated_2d, scores_2d), (ap, at, ad, asc))?;
        loss = ctx.add(&loss, &a_loss)?;
    }
    if let Some((fp, ft, fd, fs)) = &batch.follower_pack {
        let f_loss = compute_pack_pulse_loss(ctx, (gated_2d, scores_2d), (fp, ft, fd, fs))?;
        loss = ctx.add(&loss, &f_loss)?;
    }
    if let Some(quiet_pack) = &batch.quiet_pack {
        let q_loss = compute_quiet_pack_loss(ctx, gated_2d, quiet_pack)?;
        loss = ctx.add(&loss, &q_loss)?;
    }
    Ok(loss)
}

fn compute_quiet_pack_loss(
    ctx: &MlxBindingsContext,
    gated_2d: &MlxArray,
    (qp, qt, qd): &(MlxArray, MlxArray, MlxArray),
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let q_cur = ctx.take_axis(gated_2d, qp, 0)?;
    let q_err = ctx.mean(
        &ctx.divide(&ctx.square(&ctx.subtract(&q_cur, qt)?)?, qd)?,
        false,
    )?;
    Ok(ctx.multiply_scalar(&q_err, 0.18)?)
}

fn compute_pack_pulse_loss(
    ctx: &MlxBindingsContext,
    (gated_2d, scores_2d): (&MlxArray, &MlxArray),
    (pos, targets, denoms, target_scores): (&MlxArray, &MlxArray, &MlxArray, &MlxArray),
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let cur_out = ctx.take_axis(gated_2d, pos, 0)?;
    let match_err = ctx.mean(
        &ctx.divide(&ctx.square(&ctx.subtract(&cur_out, targets)?)?, denoms)?,
        false,
    )?;
    let cur_scores = ctx.take_axis(scores_2d, pos, 0)?;
    let gate_open = ctx.multiply_scalar(
        &softplus_all_lanes_deficit_mean(ctx, &cur_scores, STAGE2_TARGET_ALL_LANE_SCORE)?,
        0.10,
    )?;
    let score_err = ctx.multiply_scalar(
        &ctx.mean(
            &ctx.square(&ctx.subtract(&cur_scores, target_scores)?)?,
            false,
        )?,
        0.04,
    )?;
    Ok(ctx.add(&match_err, &ctx.add(&gate_open, &score_err)?)?)
}

fn run_stage2_local_ple_loop(
    fp32_eval: &mlx_bridge::MlxClosureValueAndGrad,
    ste_eval: &mlx_bridge::MlxClosureValueAndGrad,
    baseline_flat: &[f32],
    initial_flat: Vec<f32>,
    (row_count, row_width): (usize, usize),
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let mut current_rows = initial_flat.clone();
    let mut best_ste_rows = initial_flat;
    let mut best_ste_loss = f32::INFINITY;
    let mut moment1 = vec![0.0_f32; current_rows.len()];
    let mut moment2 = vec![0.0_f32; current_rows.len()];
    let ste_steps = STAGE2_TOTAL_MICRO_STEPS.saturating_sub(STAGE2_FP32_WARMUP_STEPS);
    for step in 1..=STAGE2_TOTAL_MICRO_STEPS {
        let in_ste = step > STAGE2_FP32_WARMUP_STEPS;
        let eval = if in_ste { ste_eval } else { fp32_eval };
        let arr = MlxArray::from_f32(&current_rows, &[row_count as i32, row_width as i32])?;
        let input_vec = MlxArrayVector::new(&[&arr])?;
        let (outputs, grads) = eval.apply(&input_vec)?;
        let loss = outputs.array_at(0, "stage2 loss")?.to_vec_f32()?[0];
        let grad_vec = grads.array_at(0, "stage2 grad")?.to_vec_f32()?;
        if in_ste && loss < best_ste_loss {
            best_ste_loss = loss;
            best_ste_rows.clone_from_slice(&current_rows);
        }
        let lr = if !in_ste {
            0.28
        } else {
            let prog = (step - STAGE2_FP32_WARMUP_STEPS) as f32 / ste_steps.max(1) as f32;
            0.10 - 0.07 * prog
        };
        apply_clipped_adam_step(
            &mut current_rows,
            &mut moment1,
            &mut moment2,
            &grad_vec,
            step,
            lr,
        );
        clamp_row_deltas_rms(
            &mut current_rows,
            baseline_flat,
            row_width,
            MAX_ROW_DELTA_RMS,
        );
    }
    let _ = mlx_bridge::clear_allocator_cache();
    Ok(best_ste_rows)
}
