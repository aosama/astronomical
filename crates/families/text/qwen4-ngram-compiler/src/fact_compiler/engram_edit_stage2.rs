//! `EngramEdit` (`arXiv:2610.10533`) decoupled two-stage fact compiler and Stage-2 local
//! Layer-1 PLE transfer solver with `4x` bigram reuse penalty (`eta_2 / eta_3 = 4.0`).

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::time::Instant;

use mlx_bridge::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxDtype};
use ngram_database_contract::FactCompilerSettings;
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::engram_edit_stage0::{
    RealizedPrimaryPleTarget, extract_realized_primary_ple_target,
    pre_open_primary_ple_gates_locally,
};
use crate::fact_compiler::optimizer::{
    CompiledRowPayload, FactCompileOutcome, SubsetCompileRequest,
    compile_sequence_subset_into_ngram_rows,
};
use crate::fact_compiler::row_bindings::{
    GatherEmbeddingSpec, apply_clipped_adam_step, assemble_row_matrix_and_slots,
    build_frozen_and_gather_arrays, build_reuse_regularization_weights,
    build_single_input_value_and_grad, gather_differentiable_ngram_embeddings,
    gather_scaled_embeddings_from_map, insert_quantized_primary_rows,
    locate_prompt_pulse_positions, normalized_mse_against_denom, pack_compiled_rows,
};
use crate::fact_compiler::ste_quantize::fake_quantize_affine_4bit_ste;
use crate::forward::forward_until_ple_layer_input;
use crate::forward::ple_ngram::compute_ple_gated_values;
use crate::target_rows::PhrasingTrainingSpec;
use crate::weights::{PleLayerWeights, Qwen4LanguageWeights};

const STAGE2_TOTAL_MICRO_STEPS: usize = 240;
const STAGE2_FP32_WARMUP_STEPS: usize = 150;

/// Inputs for `EngramEdit` Stage 0 + Stage 1 + Stage 2 fact compilation.
pub struct EngramEditCompileRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Rc<Qwen4LanguageWeights>,
    pub ngram_store: &'a NgramShardFileStore,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub specs: &'a [PhrasingTrainingSpec],
    pub trainable_row_ids: &'a [u64],
    pub settings: FactCompilerSettings,
    pub stage1_deadline: Option<Instant>,
}

struct LocalPlePhrasingBinding {
    prompt_token_count: i32,
    lanes_in: MlxArray,
    frozen_rows: MlxArray,
    gather_indices: MlxArray,
    anchor_positions: MlxArray,
    follower_positions: Option<MlxArray>,
    quiet_positions_and_base: Option<(MlxArray, MlxArray)>,
}

struct Stage2ClosureContext {
    config: Qwen4CheckpointConfig,
    ple_weights: PleLayerWeights,
    bindings: Vec<LocalPlePhrasingBinding>,
    baseline_rows: MlxArray,
    reg_weights: MlxArray,
    target_flat_gated: MlxArray,
    target_scores: MlxArray,
    follower_target: Option<(MlxArray, MlxArray)>,
    group_size: i32,
    weight_scale: f32,
    use_ste: bool,
}

/// Runs `EngramEdit` Stage 0 (gate pre-open) + Stage 1 (primary phrasing 4-bit STE solve) +
/// Stage 2 (local Layer-1 gated PLE multi-phrasing 4-bit STE row transfer with frozen primary rows).
pub fn compile_facts_via_engram_edit(
    request: EngramEditCompileRequest<'_>,
    mut on_progress: impl FnMut(&str),
) -> Result<FactCompileOutcome, Qwen4NgramCompilerError> {
    let started_at = Instant::now();
    let primary_spec =
        request
            .specs
            .first()
            .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
                reason: "EngramEdit requires at least one phrasing spec".to_owned(),
            })?;
    let primary_rows: Vec<u64> = if primary_spec.active_row_ids.is_empty() {
        request.trainable_row_ids.to_vec()
    } else {
        primary_spec.active_row_ids.clone()
    };
    let candidate_set: BTreeSet<u64> = request.trainable_row_ids.iter().copied().collect();
    let warm_primary_map = pre_open_primary_ple_gates_locally(
        request.config,
        request.weights,
        request.ngram_store,
        request.baseline_unscaled_by_row,
        primary_spec,
        &primary_rows,
        &candidate_set,
    )?;
    let mut primary_outcome = compile_sequence_subset_into_ngram_rows(
        SubsetCompileRequest {
            config: request.config,
            weights: request.weights,
            ngram_store: request.ngram_store,
            baseline_unscaled_by_row: request.baseline_unscaled_by_row,
            initial_unscaled_by_row: &warm_primary_map,
            sequences: std::slice::from_ref(&primary_spec.sequence),
            trainable_row_ids: &primary_rows,
            settings: request.settings,
            stage_deadline: request.stage1_deadline,
        },
        &mut on_progress,
    )?;
    let primary_row_set: BTreeSet<u64> = primary_rows.iter().copied().collect();
    let secondary_row_ids: Vec<u64> = request
        .trainable_row_ids
        .iter()
        .copied()
        .filter(|row_id| !primary_row_set.contains(row_id))
        .collect();
    if secondary_row_ids.is_empty() || request.specs.len() <= 1 {
        primary_outcome.elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
        return Ok(primary_outcome);
    }
    on_progress(&format!(
        "[engram-edit] Primary phrasing solved in {:.1}s (mean={:.1}%, min_tok={:.1}%); transferring Layer-1 PLE representation to {} paraphrases…",
        started_at.elapsed().as_secs_f32(),
        primary_outcome.final_mean_target_probability * 100.0,
        primary_outcome.final_worst_token_probability * 100.0,
        request.specs.len() - 1
    ));
    let mut frozen_with_primary = request.baseline_unscaled_by_row.clone();
    insert_quantized_primary_rows(
        request.ngram_store,
        &primary_outcome.compiled_rows,
        &mut frozen_with_primary,
    );
    let primary_target = extract_realized_primary_ple_target(
        request.config,
        request.weights,
        request.ngram_store,
        primary_spec,
        &candidate_set,
        &frozen_with_primary,
    )?;
    let secondary_rows = solve_secondary_ple_rows_locally(
        &request,
        &frozen_with_primary,
        &secondary_row_ids,
        &candidate_set,
        &primary_target,
    )?;
    primary_outcome.compiled_rows.extend(secondary_rows);
    primary_outcome.elapsed_ms = started_at.elapsed().as_secs_f64() * 1000.0;
    Ok(primary_outcome)
}

fn solve_secondary_ple_rows_locally(
    request: &EngramEditCompileRequest<'_>,
    frozen_with_primary: &HashMap<u64, Vec<f32>>,
    secondary_row_ids: &[u64],
    all_candidate_set: &BTreeSet<u64>,
    primary_target: &RealizedPrimaryPleTarget,
) -> Result<Vec<CompiledRowPayload>, Qwen4NgramCompilerError> {
    let ctx = runtime_integration::platform_bindings_context()?;
    let row_width = request.ngram_store.head_row_width();
    let row_count = secondary_row_ids.len();
    let secondary_set: BTreeSet<u64> = secondary_row_ids.iter().copied().collect();
    let (baseline_flat, slot_by_row) = assemble_row_matrix_and_slots(
        request.ngram_store,
        secondary_row_ids,
        request.baseline_unscaled_by_row,
    )?;
    let bindings = prepare_local_ple_bindings(
        &ctx,
        request,
        &slot_by_row,
        all_candidate_set,
        &secondary_set,
        frozen_with_primary,
    )?;
    if bindings.is_empty() {
        return Ok(pack_compiled_rows(
            secondary_row_ids,
            &baseline_flat,
            row_width,
        ));
    }
    let reg_weights = build_reuse_regularization_weights(
        request.ngram_store,
        secondary_row_ids,
        request.settings.l2_anchor_weight * 0.15,
    )?;
    let baseline_arr = MlxArray::from_f32(&baseline_flat, &[row_count as i32, row_width as i32])?;
    let ple_weights = request.weights.layers[request.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights".to_owned(),
        })?;
    let fp32_eval = build_stage2_ple_grad_evaluator(
        request.config,
        ple_weights,
        request.ngram_store,
        &bindings,
        (&baseline_arr, &reg_weights),
        primary_target,
        false,
    )?;
    let ste_eval = build_stage2_ple_grad_evaluator(
        request.config,
        ple_weights,
        request.ngram_store,
        &bindings,
        (&baseline_arr, &reg_weights),
        primary_target,
        true,
    )?;
    let solved_flat =
        run_stage2_local_ple_loop(&fp32_eval, &ste_eval, baseline_flat, row_count, row_width)?;
    Ok(pack_compiled_rows(
        secondary_row_ids,
        &solved_flat,
        row_width,
    ))
}

fn prepare_local_ple_bindings(
    ctx: &MlxBindingsContext,
    request: &EngramEditCompileRequest<'_>,
    slot_by_row: &HashMap<u64, usize>,
    all_candidate_set: &BTreeSet<u64>,
    secondary_set: &BTreeSet<u64>,
    frozen_with_primary: &HashMap<u64, Vec<f32>>,
) -> Result<Vec<LocalPlePhrasingBinding>, Qwen4NgramCompilerError> {
    let ple_weights = request.weights.layers[request.config.ngram_layer_index]
        .ple
        .as_ref()
        .ok_or_else(|| Qwen4NgramCompilerError::InvalidInput {
            reason: "missing PLE weights".to_owned(),
        })?;
    let hash_tables = request.ngram_store.hash_tables();
    let row_width = request.ngram_store.head_row_width();
    let mut bindings = Vec::with_capacity(request.specs.len());
    for spec in &request.specs[1..] {
        let prompt_tokens = &spec.sequence.full_token_ids[..spec.sequence.answer_start_index];
        let prompt_len = prompt_tokens.len();
        let prompt_row_ids = hash_tables.row_ids(&hash_tables.initial_context(), prompt_tokens);
        if !prompt_row_ids.iter().any(|id| slot_by_row.contains_key(id)) {
            continue;
        }
        let (anchors, followers, quiets) = locate_prompt_pulse_positions(
            &prompt_row_ids,
            prompt_len,
            hash_tables.head_count(),
            all_candidate_set,
            secondary_set,
        );
        if anchors.is_empty() {
            continue;
        }
        let lanes_in =
            forward_until_ple_layer_input(ctx, request.config, request.weights, prompt_tokens)?;
        let (frozen_rows, gather_indices) = build_frozen_and_gather_arrays(
            request.ngram_store,
            &prompt_row_ids,
            slot_by_row,
            frozen_with_primary,
            row_width,
        )?;
        let anchor_i32: Vec<i32> = anchors.iter().map(|&pos| pos as i32).collect();
        let anchor_positions = MlxArray::from_i32(&anchor_i32, &[anchor_i32.len() as i32])?;
        let follower_positions = if followers.is_empty() {
            None
        } else {
            let f_i32: Vec<i32> = followers.iter().map(|&pos| pos as i32).collect();
            Some(MlxArray::from_i32(&f_i32, &[f_i32.len() as i32])?)
        };
        let quiet_positions_and_base = build_quiet_baseline_projection(
            ctx,
            request,
            ple_weights,
            &lanes_in,
            &prompt_row_ids,
            &quiets,
            prompt_len,
        )?;
        bindings.push(LocalPlePhrasingBinding {
            prompt_token_count: prompt_len as i32,
            lanes_in,
            frozen_rows,
            gather_indices,
            anchor_positions,
            follower_positions,
            quiet_positions_and_base,
        });
    }
    Ok(bindings)
}

fn build_quiet_baseline_projection(
    ctx: &MlxBindingsContext,
    request: &EngramEditCompileRequest<'_>,
    ple_weights: &PleLayerWeights,
    lanes_in: &MlxArray,
    seq_row_ids: &[u64],
    quiet_positions: &[usize],
    tok_count: usize,
) -> Result<Option<(MlxArray, MlxArray)>, Qwen4NgramCompilerError> {
    if quiet_positions.is_empty() {
        return Ok(None);
    }
    let base_scaled = gather_scaled_embeddings_from_map(
        request.ngram_store,
        seq_row_ids,
        request.baseline_unscaled_by_row,
    )?;
    let base_emb = ctx.astype(
        &MlxArray::from_f32(
            &base_scaled,
            &[
                1,
                tok_count as i32,
                request.config.ngram_embedding_width as i32,
            ],
        )?,
        lanes_in.dtype(),
    )?;
    let base_proj =
        compute_ple_gated_values(ctx, request.config, ple_weights, lanes_in, &base_emb)?;
    let lane_width = (request.config.residual_lane_count * request.config.hidden_size) as i32;
    let base_2d = ctx.reshape(
        &ctx.astype(&base_proj.flat_gated_values, MlxDtype::Float32)?,
        &[tok_count as i32, lane_width],
    )?;
    let quiet_i32: Vec<i32> = quiet_positions.iter().map(|&pos| pos as i32).collect();
    let quiet_arr = MlxArray::from_i32(&quiet_i32, &[quiet_i32.len() as i32])?;
    let quiet_base = ctx.take_axis(&base_2d, &quiet_arr, 0)?;
    quiet_base.evaluate()?;
    Ok(Some((quiet_arr, quiet_base)))
}

fn build_stage2_ple_grad_evaluator(
    config: &Qwen4CheckpointConfig,
    ple_weights: &PleLayerWeights,
    ngram_store: &NgramShardFileStore,
    bindings: &[LocalPlePhrasingBinding],
    (baseline_arr, reg_weights): (&MlxArray, &MlxArray),
    primary_target: &RealizedPrimaryPleTarget,
    use_ste: bool,
) -> Result<mlx_bridge::MlxClosureValueAndGrad, Qwen4NgramCompilerError> {
    let follower_target = match &primary_target.follower_target {
        Some((fg, fs)) => Some((fg.retain()?, fs.retain()?)),
        None => None,
    };
    let stage2_ctx = Stage2ClosureContext {
        config: config.clone(),
        ple_weights: ple_weights.retain_clone()?,
        bindings: retain_local_bindings(bindings)?,
        baseline_rows: baseline_arr.retain()?,
        reg_weights: reg_weights.retain()?,
        target_flat_gated: primary_target.target_flat_gated.retain()?,
        target_scores: primary_target.target_alignment_scores.retain()?,
        follower_target,
        group_size: ngram_store.group_size() as i32,
        weight_scale: ngram_store.embedding_weight_scale().unwrap_or(1.0),
        use_ste,
    };
    build_single_input_value_and_grad("evaluate_stage2_ple_objective", move |ctx, rows| {
        Ok(vec![evaluate_stage2_ple_objective(ctx, &stage2_ctx, rows)?])
    })
}

fn evaluate_stage2_ple_objective(
    ctx: &MlxBindingsContext,
    stage2: &Stage2ClosureContext,
    trainable_rows: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let active_rows = if stage2.use_ste {
        fake_quantize_affine_4bit_ste(ctx, trainable_rows, stage2.group_size)?
    } else {
        trainable_rows.retain()?
    };
    let avg_match = average_stage2_binding_losses(ctx, stage2, &active_rows)?;
    let row_diff_sq = ctx.square(&ctx.subtract(trainable_rows, &stage2.baseline_rows)?)?;
    let reuse_reg = ctx.mean(&ctx.multiply(&row_diff_sq, &stage2.reg_weights)?, false)?;
    Ok(ctx.add(&avg_match, &reuse_reg)?)
}

fn average_stage2_binding_losses(
    ctx: &MlxBindingsContext,
    stage2: &Stage2ClosureContext,
    active_rows: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let denom = ctx.add(
        &ctx.mean(&ctx.square(&stage2.target_flat_gated)?, false)?,
        &ctx.full(&[], 1e-6_f32, MlxDtype::Float32)?,
    )?;
    let mut total_loss = ctx.full(&[], 0.0_f32, MlxDtype::Float32)?;
    for binding in &stage2.bindings {
        let seq_loss = evaluate_single_stage2_binding(ctx, stage2, binding, active_rows, &denom)?;
        total_loss = ctx.add(&total_loss, &seq_loss)?;
    }
    Ok(ctx.multiply_scalar(&total_loss, 1.0 / stage2.bindings.len().max(1) as f32)?)
}

fn evaluate_single_stage2_binding(
    ctx: &MlxBindingsContext,
    stage2: &Stage2ClosureContext,
    binding: &LocalPlePhrasingBinding,
    active_rows: &MlxArray,
    denom: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let (gated_2d, scores_2d) = project_stage2_binding_2d(ctx, stage2, binding, active_rows)?;
    let mut seq_loss = compute_pulse_match_and_score_loss(
        ctx,
        (&gated_2d, &scores_2d),
        &binding.anchor_positions,
        (&stage2.target_flat_gated, &stage2.target_scores),
        denom,
    )?;
    if let (Some(f_pos), Some((f_target_gated, f_target_scores))) =
        (&binding.follower_positions, stage2.follower_target.as_ref())
    {
        let f_loss = compute_follower_pulse_loss(
            ctx,
            &gated_2d,
            &scores_2d,
            f_pos,
            f_target_gated,
            f_target_scores,
        )?;
        seq_loss = ctx.add(&seq_loss, &f_loss)?;
    }
    if let Some((quiet_pos, quiet_base)) = &binding.quiet_positions_and_base {
        let quiet_gated = ctx.take_axis(&gated_2d, quiet_pos, 0)?;
        let quiet_err = normalized_mse_against_denom(ctx, &quiet_gated, quiet_base, denom)?;
        seq_loss = ctx.add(&seq_loss, &ctx.multiply_scalar(&quiet_err, 0.15)?)?;
    }
    Ok(seq_loss)
}

fn project_stage2_binding_2d(
    ctx: &MlxBindingsContext,
    stage2: &Stage2ClosureContext,
    binding: &LocalPlePhrasingBinding,
    active_rows: &MlxArray,
) -> Result<(MlxArray, MlxArray), Qwen4NgramCompilerError> {
    let lanes = stage2.config.residual_lane_count as i32;
    let spec = GatherEmbeddingSpec {
        token_count: binding.prompt_token_count,
        embedding_width: stage2.config.ngram_embedding_width as i32,
        weight_scale: stage2.weight_scale,
    };
    let emb_f32 = gather_differentiable_ngram_embeddings(
        ctx,
        &binding.frozen_rows,
        active_rows,
        &binding.gather_indices,
        spec,
    )?;
    let emb_cast = ctx.astype(&emb_f32, binding.lanes_in.dtype())?;
    let proj = compute_ple_gated_values(
        ctx,
        &stage2.config,
        &stage2.ple_weights,
        &binding.lanes_in,
        &emb_cast,
    )?;
    let gated_2d = ctx.reshape(
        &ctx.astype(&proj.flat_gated_values, MlxDtype::Float32)?,
        &[
            binding.prompt_token_count,
            lanes * stage2.config.hidden_size as i32,
        ],
    )?;
    let scores_2d = ctx.reshape(
        &ctx.astype(&proj.scaled_alignment_scores, MlxDtype::Float32)?,
        &[binding.prompt_token_count, lanes],
    )?;
    Ok((gated_2d, scores_2d))
}

fn compute_pulse_match_and_score_loss(
    ctx: &MlxBindingsContext,
    (gated_2d, scores_2d): (&MlxArray, &MlxArray),
    positions: &MlxArray,
    (target_gated, target_scores): (&MlxArray, &MlxArray),
    denom: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let selected_gated = ctx.take_axis(gated_2d, positions, 0)?;
    let match_err = normalized_mse_against_denom(ctx, &selected_gated, target_gated, denom)?;
    let selected_scores = ctx.take_axis(scores_2d, positions, 0)?;
    let score_diff_sq = ctx.square(&ctx.subtract(&selected_scores, target_scores)?)?;
    let score_err = ctx.multiply_scalar(&ctx.mean(&score_diff_sq, false)?, 0.03)?;
    Ok(ctx.add(&match_err, &score_err)?)
}

fn compute_follower_pulse_loss(
    ctx: &MlxBindingsContext,
    gated_2d: &MlxArray,
    scores_2d: &MlxArray,
    follower_positions: &MlxArray,
    target_follower_gated: &MlxArray,
    target_follower_scores: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let f_denom = ctx.add(
        &ctx.mean(&ctx.square(target_follower_gated)?, false)?,
        &ctx.full(&[], 1e-6_f32, MlxDtype::Float32)?,
    )?;
    compute_pulse_match_and_score_loss(
        ctx,
        (gated_2d, scores_2d),
        follower_positions,
        (target_follower_gated, target_follower_scores),
        &f_denom,
    )
}

fn run_stage2_local_ple_loop(
    fp32_eval: &mlx_bridge::MlxClosureValueAndGrad,
    ste_eval: &mlx_bridge::MlxClosureValueAndGrad,
    initial_flat: Vec<f32>,
    row_count: usize,
    row_width: usize,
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
            0.26
        } else {
            let prog = (step - STAGE2_FP32_WARMUP_STEPS) as f32 / ste_steps.max(1) as f32;
            0.09 - 0.065 * prog
        };
        apply_clipped_adam_step(
            &mut current_rows,
            &mut moment1,
            &mut moment2,
            &grad_vec,
            step,
            lr,
        );
    }
    let _ = mlx_bridge::clear_allocator_cache();
    Ok(best_ste_rows)
}

fn retain_local_bindings(
    source_bindings: &[LocalPlePhrasingBinding],
) -> Result<Vec<LocalPlePhrasingBinding>, Qwen4NgramCompilerError> {
    let mut retained_bindings = Vec::with_capacity(source_bindings.len());
    for binding in source_bindings {
        let quiet = match &binding.quiet_positions_and_base {
            Some((pos, base)) => Some((pos.retain()?, base.retain()?)),
            None => None,
        };
        let follower_positions = match &binding.follower_positions {
            Some(pos) => Some(pos.retain()?),
            None => None,
        };
        retained_bindings.push(LocalPlePhrasingBinding {
            prompt_token_count: binding.prompt_token_count,
            lanes_in: binding.lanes_in.retain()?,
            frozen_rows: binding.frozen_rows.retain()?,
            gather_indices: binding.gather_indices.retain()?,
            anchor_positions: binding.anchor_positions.retain()?,
            follower_positions,
            quiet_positions_and_base: quiet,
        });
    }
    Ok(retained_bindings)
}
