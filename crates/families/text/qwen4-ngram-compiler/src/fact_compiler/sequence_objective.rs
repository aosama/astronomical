//! Batched `[B, T_max, D]` differentiable 40-layer Qwen4 objective (`value_and_grad`).
//!
//! Right-padding every phrasing sequence to `T_max` evaluates all `B` phrasing sequences (`Off` and
//! `High`) in a single 40-layer forward/backward pass, reading the 35B language weights once per
//! step instead of `B` separate times while producing identical causal per-sequence gradients.

use std::collections::HashMap;
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxClosureValueAndGrad, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::kl_preservation::{
    KlAuxiliaryRequest, PrecomputedKlTarget, PreparedKlAuxiliaryRow,
    compute_kl_essence_preservation_loss, has_active_kl_positions,
    prepare_optional_kl_auxiliary_row,
};
use crate::fact_compiler::ple_gate_invariance::{
    ConsolidatedGateInvariance, build_consolidated_gate_invariance,
    collect_batched_trainable_positions, compute_consolidated_ple_consistency_loss,
    compute_ple_gate_opening_loss,
};
use crate::fact_compiler::row_bindings::{
    GatherEmbeddingSpec, RowStePenaltyContext, build_batched_frozen_and_gather_arrays,
    build_single_input_value_and_grad, gather_differentiable_ngram_embeddings,
};
use crate::forward::{
    CheckpointedPostPleStack, DifferentiableNgramOverride, forward_until_ple_layer_input,
};

// Caps each micro-batch at <= 104 padded tokens (`[2, <=52]` or `[1, <=104]`, `~29.6 GB` active
// memory) so uncheckpointed paired sweeps never cross `vm.global_user_wire_limit` or swap.
const MAX_MICROBATCH_PADDED_TOKENS: usize = 104;
use crate::target_rows::TrainingSequencePlan;
use crate::weights::Qwen4LanguageWeights;

// Balanced spotlight temperature (`1.3`) and weight (`0.30`) polish lagging transition tokens
// (`</think>` or post-`'The'` token 1) while letting full-sentence cross-entropy lock in rapidly.
const SOFT_MAX_NLL_TEMPERATURE: f32 = 1.3;
const SOFT_MAX_NLL_WEIGHT: f32 = 0.30;
// Dynamic per-sequence weight floor (`0.50`) and cap (`2.2`) balance paired `[Off, High]` sequences.
pub(crate) const MIN_SEQUENCE_GRADIENT_WEIGHT: f32 = 0.50;
pub(crate) const MAX_SEQUENCE_GRADIENT_WEIGHT: f32 = 2.2;

pub(crate) struct PreparedSequenceBatch {
    pub rewriting_sequence_count: usize,
    pub tensor_batch_size: usize,
    pub max_tokens: usize,
    pub total_answer_tokens: usize,
    pub descriptions: Vec<String>,
    pub answer_spans: Vec<(i32, i32)>,
    pub batched_lanes_before_ple: MlxArray,
    pub frozen_rows_array: MlxArray,
    pub gather_indices_array: MlxArray,
    pub trainable_token_positions_array: Option<MlxArray>,
    pub gate_invariance: Option<ConsolidatedGateInvariance>,
    pub kl_target: Option<PrecomputedKlTarget>,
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

struct BatchedLossStaticInputs {
    config: Qwen4CheckpointConfig,
    weights: Rc<Qwen4LanguageWeights>,
    post_ple_stack: Rc<CheckpointedPostPleStack>,
    tensor_batch_size: usize,
    max_tokens: usize,
    total_answer_tokens: usize,
    answer_spans: Vec<(i32, i32)>,
    lanes_before_ple: MlxArray,
    frozen_rows: MlxArray,
    gather_indices: MlxArray,
    trainable_positions: Option<MlxArray>,
    gate_invariance: Option<ConsolidatedGateInvariance>,
    kl_target: Option<PrecomputedKlTarget>,
    logit_positions: MlxArray,
    target_token_ids: MlxArray,
    row_penalty: RowStePenaltyContext,
}

pub(crate) struct MicrobatchPrepRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Qwen4LanguageWeights,
    pub post_ple_stack: &'a CheckpointedPostPleStack,
    pub ngram_store: &'a NgramShardFileStore,
    pub sequences: &'a [TrainingSequencePlan],
    pub preservation_prompt_tokens: Option<&'a [u32]>,
    pub trainable_slot_by_row: &'a HashMap<u64, usize>,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
    pub frozen_row_overrides: &'a HashMap<u64, Vec<f32>>,
}

pub(crate) struct BatchedEvaluatorBuildRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Rc<Qwen4LanguageWeights>,
    pub post_ple_stack: &'a Rc<CheckpointedPostPleStack>,
    pub ngram_store: &'a NgramShardFileStore,
    pub microbatches: &'a [PreparedSequenceBatch],
    pub baseline_arr: &'a MlxArray,
    pub reg_weights_arr: &'a MlxArray,
    pub use_ste: bool,
}

/// Partitions `sequences` by token length into right-padded micro-batches with
/// `B * T_max <= UNCHECKPOINTED_FAST_SEQUENCE_MAX_TOKENS` (`120`), running 100% uncheckpointed.
pub(crate) fn prepare_sequence_microbatches(
    req: MicrobatchPrepRequest<'_>,
) -> Result<Vec<PreparedSequenceBatch>, Qwen4NgramCompilerError> {
    let mut sorted_seqs = req.sequences.to_vec();
    sorted_seqs.sort_by_key(|seq| seq.full_token_ids.len());
    let active_kl_len = has_active_kl_positions(
        req.ngram_store,
        req.preservation_prompt_tokens,
        req.trainable_slot_by_row,
    );
    let groups = partition_sequences_into_uncheckpointed_slices(&sorted_seqs, active_kl_len);
    let mut microbatches = Vec::with_capacity(groups.len());
    for (group_index, group) in groups.into_iter().enumerate() {
        let group_kl = if group_index == 0 && active_kl_len.is_some() {
            req.preservation_prompt_tokens
        } else {
            None
        };
        microbatches.push(prepare_sequence_batch(&req, group, group_kl)?);
    }
    Ok(microbatches)
}

fn partition_sequences_into_uncheckpointed_slices(
    sorted_sequences: &[TrainingSequencePlan],
    first_slice_kl_len: Option<usize>,
) -> Vec<&[TrainingSequencePlan]> {
    let mut slices = Vec::new();
    let mut start = 0_usize;
    while start < sorted_sequences.len() {
        let extra_row = usize::from(start == 0 && first_slice_kl_len.is_some());
        let kl_tokens = if start == 0 {
            first_slice_kl_len.unwrap_or(0)
        } else {
            0
        };
        let mut end = start + 1;
        while end < sorted_sequences.len() {
            let candidate_count = (end - start + 1) + extra_row;
            let candidate_max_len = sorted_sequences[end].full_token_ids.len().max(kl_tokens);
            if candidate_count * candidate_max_len > MAX_MICROBATCH_PADDED_TOKENS {
                break;
            }
            end += 1;
        }
        slices.push(&sorted_sequences[start..end]);
        start = end;
    }
    slices
}

struct BatchedAnswerTargets {
    logit_positions_array: MlxArray,
    target_token_ids_array: MlxArray,
    answer_spans: Vec<(i32, i32)>,
    total_answer_tokens: usize,
}

fn prepare_sequence_batch(
    req: &MicrobatchPrepRequest<'_>,
    sequences: &[TrainingSequencePlan],
    group_preservation: Option<&[u32]>,
) -> Result<PreparedSequenceBatch, Qwen4NgramCompilerError> {
    let ctx = runtime_integration::platform_bindings_context()?;
    let head_count = req.ngram_store.hash_tables().head_count();
    let seq_max_tokens = sequences
        .iter()
        .map(|seq| seq.full_token_ids.len())
        .max()
        .unwrap_or(1);
    let kl_aux_opt = prepare_optional_kl_auxiliary_row(
        &ctx,
        KlAuxiliaryRequest {
            config: req.config,
            weights: req.weights,
            post_ple_stack: req.post_ple_stack,
            ngram_store: req.ngram_store,
            preservation_tokens: group_preservation,
            trainable_slot_by_row: req.trainable_slot_by_row,
            baseline_unscaled_by_row: req.baseline_unscaled_by_row,
        },
    )?;
    let max_tokens = match &kl_aux_opt {
        Some(kl_aux) => seq_max_tokens.max(kl_aux.row_ids.len() / head_count),
        None => seq_max_tokens,
    };
    let (mut per_seq_lanes, mut per_seq_row_ids) =
        forward_sequences_to_ple_inputs(&ctx, req, sequences)?;
    let trainable_token_positions_array = collect_batched_trainable_positions(
        sequences,
        &per_seq_row_ids,
        max_tokens,
        head_count,
        req.trainable_slot_by_row,
    )?;
    let gate_invariance = build_consolidated_gate_invariance(
        &ctx,
        req.config,
        req.weights,
        req.ngram_store,
        sequences,
        (&per_seq_lanes, &per_seq_row_ids),
        (max_tokens, req.trainable_slot_by_row),
    )?;
    let (kl_target, kl_flat_positions) = append_kl_auxiliary_row(
        kl_aux_opt,
        sequences.len(),
        max_tokens,
        &mut per_seq_lanes,
        &mut per_seq_row_ids,
    );
    let batched_lanes_before_ple = pad_and_stack_lanes(&ctx, &per_seq_lanes, max_tokens)?;
    let (frozen_rows_array, gather_indices_array) = build_batched_frozen_and_gather_arrays(
        req.ngram_store,
        &per_seq_row_ids,
        max_tokens,
        head_count,
        req.trainable_slot_by_row,
        req.frozen_row_overrides,
    )?;
    let targets = build_batched_answer_targets(sequences, max_tokens, &kl_flat_positions)?;
    Ok(PreparedSequenceBatch {
        rewriting_sequence_count: sequences.len(),
        tensor_batch_size: per_seq_lanes.len(),
        max_tokens,
        total_answer_tokens: targets.total_answer_tokens,
        descriptions: sequences
            .iter()
            .map(|seq| seq.description.clone())
            .collect(),
        answer_spans: targets.answer_spans,
        batched_lanes_before_ple,
        frozen_rows_array,
        gather_indices_array,
        trainable_token_positions_array,
        gate_invariance,
        kl_target,
        logit_positions_array: targets.logit_positions_array,
        target_token_ids_array: targets.target_token_ids_array,
    })
}

fn append_kl_auxiliary_row(
    kl_aux_opt: Option<PreparedKlAuxiliaryRow>,
    rewriting_count: usize,
    max_tokens: usize,
    per_seq_lanes: &mut Vec<MlxArray>,
    per_seq_row_ids: &mut Vec<Vec<u64>>,
) -> (Option<PrecomputedKlTarget>, Vec<i32>) {
    match kl_aux_opt {
        Some(kl_aux) => {
            per_seq_lanes.push(kl_aux.lanes_before_ple);
            per_seq_row_ids.push(kl_aux.row_ids);
            let row_base = rewriting_count * max_tokens;
            let flat_pos = kl_aux
                .local_kl_positions
                .into_iter()
                .map(|pos| (row_base + pos) as i32)
                .collect();
            (Some(kl_aux.target), flat_pos)
        }
        None => (None, Vec::new()),
    }
}

fn forward_sequences_to_ple_inputs(
    ctx: &MlxBindingsContext,
    req: &MicrobatchPrepRequest<'_>,
    sequences: &[TrainingSequencePlan],
) -> Result<(Vec<MlxArray>, Vec<Vec<u64>>), Qwen4NgramCompilerError> {
    let hash_tables = req.ngram_store.hash_tables();
    let mut per_seq_lanes = Vec::with_capacity(sequences.len());
    let mut per_seq_row_ids = Vec::with_capacity(sequences.len());
    for seq in sequences {
        per_seq_lanes.push(forward_until_ple_layer_input(
            ctx,
            req.config,
            req.weights,
            &seq.full_token_ids,
        )?);
        per_seq_row_ids
            .push(hash_tables.row_ids(&hash_tables.initial_context(), &seq.full_token_ids));
    }
    Ok((per_seq_lanes, per_seq_row_ids))
}

fn pad_and_stack_lanes(
    ctx: &MlxBindingsContext,
    per_seq_lanes: &[MlxArray],
    max_tokens: usize,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let mut padded = Vec::with_capacity(per_seq_lanes.len());
    for lanes in per_seq_lanes {
        let shape = lanes.shape();
        let pad_len = (max_tokens as i32) - shape[1];
        if pad_len > 0 {
            let zero_pad = ctx.zeros(&[1, pad_len, shape[2]], lanes.dtype())?;
            padded.push(ctx.concatenate_axis(&[lanes, &zero_pad], 1)?);
        } else {
            padded.push(lanes.retain()?);
        }
    }
    let refs: Vec<&MlxArray> = padded.iter().collect();
    let stacked = ctx.concatenate_axis(&refs, 0)?;
    stacked.evaluate()?;
    Ok(stacked)
}

fn build_batched_answer_targets(
    sequences: &[TrainingSequencePlan],
    max_tokens: usize,
    kl_flat_positions: &[i32],
) -> Result<BatchedAnswerTargets, Qwen4NgramCompilerError> {
    let mut flat_logit_positions = Vec::new();
    let mut flat_target_ids = Vec::new();
    let mut answer_spans = Vec::with_capacity(sequences.len());
    for (batch_index, seq) in sequences.iter().enumerate() {
        let token_count = seq.full_token_ids.len();
        let answer_len = token_count - seq.answer_start_index;
        let span_start = flat_logit_positions.len() as i32;
        let base_offset = batch_index * max_tokens;
        flat_logit_positions.extend(
            (seq.answer_start_index - 1..token_count - 1).map(|pos| (base_offset + pos) as i32),
        );
        flat_target_ids.extend(
            seq.full_token_ids[seq.answer_start_index..]
                .iter()
                .map(|&id| id as i32),
        );
        answer_spans.push((span_start, span_start + answer_len as i32));
    }
    let total_answer_tokens = flat_target_ids.len();
    flat_logit_positions.extend_from_slice(kl_flat_positions);
    Ok(BatchedAnswerTargets {
        logit_positions_array: MlxArray::from_i32(
            &flat_logit_positions,
            &[flat_logit_positions.len() as i32],
        )?,
        target_token_ids_array: MlxArray::from_i32(
            &flat_target_ids,
            &[total_answer_tokens as i32],
        )?,
        answer_spans,
        total_answer_tokens,
    })
}

pub(crate) fn build_microbatch_grad_evaluators(
    request: &BatchedEvaluatorBuildRequest<'_>,
) -> Result<Vec<(MlxClosureValueAndGrad, usize)>, Qwen4NgramCompilerError> {
    let mut evaluators = Vec::with_capacity(request.microbatches.len());
    for batch in request.microbatches {
        let eval = build_single_microbatch_evaluator(request, batch)?;
        evaluators.push((eval, batch.rewriting_sequence_count));
    }
    Ok(evaluators)
}

struct RetainedBatchAux {
    trainable_positions: Option<MlxArray>,
    gate_invariance: Option<ConsolidatedGateInvariance>,
    kl_target: Option<PrecomputedKlTarget>,
}

fn retain_optional_batch_aux(
    batch: &PreparedSequenceBatch,
) -> Result<RetainedBatchAux, Qwen4NgramCompilerError> {
    Ok(RetainedBatchAux {
        trainable_positions: batch
            .trainable_token_positions_array
            .as_ref()
            .map(MlxArray::retain)
            .transpose()?,
        gate_invariance: batch
            .gate_invariance
            .as_ref()
            .map(ConsolidatedGateInvariance::retain_clone)
            .transpose()?,
        kl_target: batch
            .kl_target
            .as_ref()
            .map(PrecomputedKlTarget::retain_clone)
            .transpose()?,
    })
}

fn build_single_microbatch_evaluator(
    request: &BatchedEvaluatorBuildRequest<'_>,
    batch: &PreparedSequenceBatch,
) -> Result<MlxClosureValueAndGrad, Qwen4NgramCompilerError> {
    let aux = retain_optional_batch_aux(batch)?;
    let static_inputs = BatchedLossStaticInputs {
        config: request.config.clone(),
        weights: Rc::clone(request.weights),
        post_ple_stack: Rc::clone(request.post_ple_stack),
        tensor_batch_size: batch.tensor_batch_size,
        max_tokens: batch.max_tokens,
        total_answer_tokens: batch.total_answer_tokens,
        answer_spans: batch.answer_spans.clone(),
        lanes_before_ple: batch.batched_lanes_before_ple.retain()?,
        frozen_rows: batch.frozen_rows_array.retain()?,
        gather_indices: batch.gather_indices_array.retain()?,
        trainable_positions: aux.trainable_positions,
        gate_invariance: aux.gate_invariance,
        kl_target: aux.kl_target,
        logit_positions: batch.logit_positions_array.retain()?,
        target_token_ids: batch.target_token_ids_array.retain()?,
        row_penalty: RowStePenaltyContext::from_store(
            request.ngram_store,
            request.baseline_arr,
            request.reg_weights_arr,
            request.use_ste,
        )?,
    };
    build_single_input_value_and_grad(
        "evaluate_batched_sequence_loss_and_metrics",
        move |ctx, rows| evaluate_batched_sequence_loss_and_metrics(ctx, &static_inputs, rows),
    )
}

pub(crate) fn run_microbatch_grad_evaluators(
    evaluators: &[(MlxClosureValueAndGrad, usize)],
    current_params: &[f32],
    row_count: usize,
    row_width: usize,
) -> Result<StepEvaluationMetrics, Qwen4NgramCompilerError> {
    let total_sequences: usize = evaluators
        .iter()
        .map(|(_, bsize)| *bsize)
        .sum::<usize>()
        .max(1);
    let param_arr = MlxArray::from_f32(current_params, &[row_count as i32, row_width as i32])?;
    let input_vec = MlxArrayVector::new(&[&param_arr])?;
    let mut weighted_ce_sum = 0.0_f32;
    let mut global_worst_nll = 0.0_f32;
    let mut per_sequence_worst_probability = Vec::with_capacity(total_sequences);
    let mut accumulated_grad = vec![0.0_f32; current_params.len()];
    for (evaluator, batch_size) in evaluators {
        let (outputs, grads) = evaluator.apply(&input_vec)?;
        let mb_mean_ce = outputs.array_at(1, "read batched mean NLL")?.to_vec_f32()?[0];
        let mb_worst_nll = outputs.array_at(2, "read batched max NLL")?.to_vec_f32()?[0];
        let mb_seq_max_nlls = outputs
            .array_at(3, "read per-sequence max NLLs")?
            .to_vec_f32()?;
        let mb_grad = grads.array_at(0, "read batched grad")?.to_vec_f32()?;
        let share = (*batch_size as f32) / (total_sequences as f32);
        weighted_ce_sum += mb_mean_ce * share;
        global_worst_nll = global_worst_nll.max(mb_worst_nll);
        for nll in mb_seq_max_nlls {
            per_sequence_worst_probability.push((-nll).exp().clamp(0.0, 1.0));
        }
        for (acc, &g) in accumulated_grad.iter_mut().zip(&mb_grad) {
            *acc += g * share;
        }
    }
    Ok(StepEvaluationMetrics {
        mean_ce_loss: weighted_ce_sum,
        mean_target_probability: (-weighted_ce_sum).exp().clamp(0.0, 1.0),
        global_worst_nll,
        worst_token_probability: (-global_worst_nll).exp().clamp(0.0, 1.0),
        per_sequence_worst_probability,
        gradient_flat: accumulated_grad,
    })
}

fn evaluate_batched_sequence_loss_and_metrics(
    ctx: &MlxBindingsContext,
    static_inputs: &BatchedLossStaticInputs,
    trainable_rows: &MlxArray,
) -> Result<Vec<MlxArray>, Qwen4NgramCompilerError> {
    let active_rows = static_inputs
        .row_penalty
        .quantize_if_ste(ctx, trainable_rows)?;
    let spec = GatherEmbeddingSpec {
        batch_size: static_inputs.tensor_batch_size as i32,
        token_count: static_inputs.max_tokens as i32,
        embedding_width: static_inputs.config.ngram_embedding_width as i32,
        weight_scale: static_inputs.row_penalty.weight_scale,
    };
    let scaled_emb = gather_differentiable_ngram_embeddings(
        ctx,
        &static_inputs.frozen_rows,
        &active_rows,
        &static_inputs.gather_indices,
        spec,
    )?;
    let forward_out = static_inputs.post_ple_stack.forward_answer_logits(
        ctx,
        &static_inputs.config,
        &static_inputs.weights,
        &static_inputs.lanes_before_ple,
        &static_inputs.logit_positions,
        DifferentiableNgramOverride {
            scaled_embeddings: &scaled_emb,
        },
    )?;
    let gate_loss = compute_ple_gate_opening_loss(
        ctx,
        &forward_out.ple_alignment_scores,
        static_inputs.trainable_positions.as_ref(),
        static_inputs.row_penalty.use_ste,
    )?;
    let mt_ple_loss = compute_consolidated_ple_consistency_loss(
        ctx,
        &static_inputs.config,
        &static_inputs.weights,
        static_inputs.gate_invariance.as_ref(),
        (static_inputs.tensor_batch_size, static_inputs.max_tokens),
        &scaled_emb,
    )?;
    let kl_loss = compute_kl_essence_preservation_loss(
        ctx,
        &forward_out.vocabulary_logits,
        static_inputs.total_answer_tokens,
        static_inputs.config.vocabulary_size,
        static_inputs.kl_target.as_ref(),
    )?;
    let reg_loss = ctx.add(&ctx.add(&gate_loss, &mt_ple_loss)?, &kl_loss)?;
    compute_batched_ce_objective(
        ctx,
        &forward_out.vocabulary_logits,
        static_inputs,
        trainable_rows,
        &reg_loss,
    )
}

fn compute_batched_ce_objective(
    ctx: &MlxBindingsContext,
    answer_logits_3d: &MlxArray,
    static_inputs: &BatchedLossStaticInputs,
    trainable_rows: &MlxArray,
    ple_reg_loss: &MlxArray,
) -> Result<Vec<MlxArray>, Qwen4NgramCompilerError> {
    let per_token_nll = extract_per_token_answer_nll(ctx, answer_logits_3d, static_inputs)?;
    let summary =
        accumulate_sequence_span_objectives(ctx, &per_token_nll, &static_inputs.answer_spans)?;
    let l2_term = static_inputs
        .row_penalty
        .reuse_penalty(ctx, trainable_rows)?;
    let total_loss = ctx.add(&summary.ce_objective, &ctx.add(&l2_term, ple_reg_loss)?)?;
    Ok(vec![
        total_loss,
        ctx.stop_gradient(&summary.mean_nll)?,
        ctx.stop_gradient(&summary.global_max_nll)?,
        ctx.stop_gradient(&summary.per_seq_max_vec)?,
    ])
}

fn accumulate_sequence_span_objectives(
    ctx: &MlxBindingsContext,
    per_token_nll: &MlxArray,
    answer_spans: &[(i32, i32)],
) -> Result<SpanObjectivesSummary, Qwen4NgramCompilerError> {
    let zero_s = ctx.full(&[], 0.0_f32, MlxDtype::Float32)?;
    let bounds = (
        ctx.full(&[], MIN_SEQUENCE_GRADIENT_WEIGHT, MlxDtype::Float32)?,
        ctx.full(&[], MAX_SEQUENCE_GRADIENT_WEIGHT, MlxDtype::Float32)?,
    );
    let mut weighted_obj_sum = zero_s.retain()?;
    let mut weight_sum = zero_s.retain()?;
    let mut mean_nll_sum = zero_s.retain()?;
    let mut global_max_nll = zero_s.retain()?;
    let mut per_seq_max_list = Vec::with_capacity(answer_spans.len());
    for &span in answer_spans {
        let ev = evaluate_single_answer_span(ctx, per_token_nll, span, &zero_s, &bounds)?;
        weighted_obj_sum = ctx.add(&weighted_obj_sum, &ev.weighted_seq)?;
        weight_sum = ctx.add(&weight_sum, &ev.w_b)?;
        mean_nll_sum = ctx.add(&mean_nll_sum, &ev.seq_mean)?;
        global_max_nll = ctx.maximum(&global_max_nll, &ev.seq_max)?;
        per_seq_max_list.push(ev.det_max_1d);
    }
    finalize_accumulated_span_losses(
        ctx,
        (
            &weighted_obj_sum,
            &weight_sum,
            &mean_nll_sum,
            &global_max_nll,
        ),
        &per_seq_max_list,
        answer_spans.len(),
    )
}

struct SpanObjectivesSummary {
    ce_objective: MlxArray,
    mean_nll: MlxArray,
    global_max_nll: MlxArray,
    per_seq_max_vec: MlxArray,
}

fn finalize_accumulated_span_losses(
    ctx: &MlxBindingsContext,
    (weighted_obj_sum, weight_sum, mean_nll_sum, global_max_nll): (
        &MlxArray,
        &MlxArray,
        &MlxArray,
        &MlxArray,
    ),
    per_seq_max_list: &[MlxArray],
    span_count: usize,
) -> Result<SpanObjectivesSummary, Qwen4NgramCompilerError> {
    let ce_objective = ctx.divide(weighted_obj_sum, weight_sum)?;
    let mean_nll = ctx.multiply_scalar(mean_nll_sum, 1.0 / span_count.max(1) as f32)?;
    let max_refs: Vec<&MlxArray> = per_seq_max_list.iter().collect();
    let per_seq_max_vec = ctx.concatenate_axis(&max_refs, 0)?;
    Ok(SpanObjectivesSummary {
        ce_objective,
        mean_nll,
        global_max_nll: global_max_nll.retain()?,
        per_seq_max_vec,
    })
}

struct SpanEvalArrays {
    w_b: MlxArray,
    weighted_seq: MlxArray,
    seq_mean: MlxArray,
    seq_max: MlxArray,
    det_max_1d: MlxArray,
}

fn evaluate_single_answer_span(
    ctx: &MlxBindingsContext,
    per_token_nll: &MlxArray,
    (span_start, span_end): (i32, i32),
    zero_s: &MlxArray,
    (min_weight_scalar, max_weight_scalar): &(MlxArray, MlxArray),
) -> Result<SpanEvalArrays, Qwen4NgramCompilerError> {
    let seq_nll = ctx.slice(per_token_nll, &[span_start], &[span_end], &[1])?;
    let seq_mean = ctx.mean(&seq_nll, false)?;
    let seq_max = ctx.max(&seq_nll, false)?;
    let scaled = ctx.multiply_scalar(&seq_nll, 1.0 / SOFT_MAX_NLL_TEMPERATURE)?;
    let soft_max = ctx.multiply_scalar(
        &ctx.logsumexp_axis(&scaled, -1, false)?,
        SOFT_MAX_NLL_TEMPERATURE * SOFT_MAX_NLL_WEIGHT,
    )?;
    let seq_obj = ctx.add(&seq_mean, &soft_max)?;
    let det_max = ctx.stop_gradient(&seq_max)?;
    let w_b = ctx.minimum(
        &ctx.add(min_weight_scalar, &ctx.maximum(&det_max, zero_s)?)?,
        max_weight_scalar,
    )?;
    let weighted_seq = ctx.multiply(&w_b, &seq_obj)?;
    let det_max_1d = ctx.reshape(&det_max, &[1])?;
    Ok(SpanEvalArrays {
        w_b,
        weighted_seq,
        seq_mean,
        seq_max,
        det_max_1d,
    })
}

fn extract_per_token_answer_nll(
    ctx: &MlxBindingsContext,
    all_logits_3d: &MlxArray,
    static_inputs: &BatchedLossStaticInputs,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let total_ans = static_inputs.total_answer_tokens as i32;
    let vocab_size = static_inputs.config.vocabulary_size as i32;
    let answer_slice = if static_inputs.kl_target.is_some() {
        ctx.slice(
            all_logits_3d,
            &[0, 0, 0],
            &[1, total_ans, vocab_size],
            &[1, 1, 1],
        )?
    } else {
        all_logits_3d.retain()?
    };
    let pred_logits = ctx.reshape(&answer_slice, &[total_ans, vocab_size])?;
    let log_z = ctx.logsumexp_axis(&pred_logits, -1, false)?;
    let chosen = ctx.reshape(
        &ctx.take_along_axis(
            &pred_logits,
            &ctx.expand_dims(&static_inputs.target_token_ids, -1)?,
            -1,
        )?,
        &[-1],
    )?;
    Ok(ctx.subtract(&log_z, &chosen)?)
}
