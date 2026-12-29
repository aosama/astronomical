//! Batched `[B, T_max, D]` differentiable 40-layer Qwen4 objective (`value_and_grad`).
//!
//! Right-padding every phrasing sequence to `T_max` evaluates all `B` phrasing sequences in a
//! single 40-layer forward/backward pass, reading the 35B language weights once per step instead
//! of `B` separate times while producing identical causal per-sequence gradients.

use std::collections::HashMap;
use std::rc::Rc;

use mlx_bridge::{MlxArray, MlxArrayVector, MlxBindingsContext, MlxClosureValueAndGrad};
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
use crate::fact_compiler::sequence_span_loss::compute_answer_span_nll_and_metrics;
use crate::forward::{
    CheckpointedPostPleStack, DifferentiableNgramOverride, forward_until_ple_layer_input,
};
use crate::target_rows::TrainingSequencePlan;
use crate::weights::Qwen4LanguageWeights;

// Caps each micro-batch at <= 104 padded tokens (`[2, <=52]` or `[1, <=104]`, `~29.6 GB` active
// memory) so uncheckpointed paired sweeps stay well below MLX's active memory ceiling.
const MAX_MICROBATCH_PADDED_TOKENS: usize = 104;

pub(crate) struct SharedBatchTensors {
    pub rewriting_sequence_count: usize,
    pub tensor_batch_size: usize,
    pub max_tokens: usize,
    pub total_answer_tokens: usize,
    pub descriptions: Vec<String>,
    pub answer_spans: Vec<(i32, i32)>,
    pub lanes_before_ple: MlxArray,
    pub trainable_positions: Option<MlxArray>,
    pub gate_invariance: Option<ConsolidatedGateInvariance>,
    pub kl_target: Option<PrecomputedKlTarget>,
    pub logit_positions: MlxArray,
    pub target_token_ids: MlxArray,
}

impl SharedBatchTensors {
    pub(crate) fn retain_clone(&self) -> Result<Self, Qwen4NgramCompilerError> {
        Ok(Self {
            rewriting_sequence_count: self.rewriting_sequence_count,
            tensor_batch_size: self.tensor_batch_size,
            max_tokens: self.max_tokens,
            total_answer_tokens: self.total_answer_tokens,
            descriptions: self.descriptions.clone(),
            answer_spans: self.answer_spans.clone(),
            lanes_before_ple: self.lanes_before_ple.retain()?,
            trainable_positions: self
                .trainable_positions
                .as_ref()
                .map(MlxArray::retain)
                .transpose()?,
            gate_invariance: self
                .gate_invariance
                .as_ref()
                .map(ConsolidatedGateInvariance::retain_clone)
                .transpose()?,
            kl_target: self
                .kl_target
                .as_ref()
                .map(PrecomputedKlTarget::retain_clone)
                .transpose()?,
            logit_positions: self.logit_positions.retain()?,
            target_token_ids: self.target_token_ids.retain()?,
        })
    }

    pub(crate) fn evaluate_post_ple(
        &self,
        ctx: &MlxBindingsContext,
        (config, weights, post_ple_stack): (
            &Qwen4CheckpointConfig,
            &Qwen4LanguageWeights,
            &CheckpointedPostPleStack,
        ),
        scaled_emb: &MlxArray,
        use_ste: bool,
        l2_penalty: &MlxArray,
    ) -> Result<Vec<MlxArray>, Qwen4NgramCompilerError> {
        let forward_out = post_ple_stack.forward_answer_logits(
            ctx,
            config,
            weights,
            &self.lanes_before_ple,
            &self.logit_positions,
            DifferentiableNgramOverride {
                scaled_embeddings: scaled_emb,
            },
        )?;
        let gate_loss = compute_ple_gate_opening_loss(
            ctx,
            &forward_out.ple_alignment_scores,
            self.trainable_positions.as_ref(),
            use_ste,
        )?;
        let invariance_loss = compute_consolidated_ple_consistency_loss(
            ctx,
            config,
            weights,
            self.gate_invariance.as_ref(),
            (self.tensor_batch_size, self.max_tokens),
            scaled_emb,
        )?;
        let kl_loss = compute_kl_essence_preservation_loss(
            ctx,
            &forward_out.vocabulary_logits,
            self.total_answer_tokens,
            config.vocabulary_size,
            self.kl_target.as_ref(),
        )?;
        let summary = compute_answer_span_nll_and_metrics(
            ctx,
            &forward_out.vocabulary_logits,
            self.total_answer_tokens,
            config.vocabulary_size,
            self.kl_target.is_some(),
            &self.target_token_ids,
            &self.answer_spans,
        )?;
        let aux_loss = ctx.add(
            &ctx.add(&gate_loss, &invariance_loss)?,
            &ctx.add(&kl_loss, l2_penalty)?,
        )?;
        let total_loss = ctx.add(&summary.ce_objective, &aux_loss)?;
        Ok(vec![
            total_loss,
            ctx.stop_gradient(&summary.mean_nll)?,
            ctx.stop_gradient(&summary.global_max_nll)?,
            ctx.stop_gradient(&summary.per_seq_max_vec)?,
        ])
    }
}

pub(crate) struct CommonBatchScaffold {
    pub tensors: SharedBatchTensors,
    pub per_seq_row_ids: Vec<Vec<u64>>,
}

pub(crate) struct CommonBatchPrepEnv<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Qwen4LanguageWeights,
    pub post_ple_stack: &'a CheckpointedPostPleStack,
    pub ngram_store: &'a NgramShardFileStore,
    pub trainable_slot_by_row: &'a HashMap<u64, usize>,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
}

pub(crate) struct PreparedSequenceBatch {
    pub tensors: SharedBatchTensors,
    pub frozen_rows_array: MlxArray,
    pub gather_indices_array: MlxArray,
}

impl PreparedSequenceBatch {
    pub(crate) fn descriptions(&self) -> &[String] {
        &self.tensors.descriptions
    }
}

pub(crate) struct StepEvaluationMetrics {
    pub mean_ce_loss: f32,
    pub mean_target_probability: f32,
    pub global_worst_nll: f32,
    pub worst_token_probability: f32,
    pub per_sequence_worst_probability: Vec<f32>,
    pub gradient_flat: Vec<f32>,
}

#[cfg(test)]
impl StepEvaluationMetrics {
    pub(crate) fn for_unit_test(mean_prob: f32, worst_prob: f32) -> Self {
        Self {
            mean_ce_loss: 0.1,
            mean_target_probability: mean_prob,
            global_worst_nll: 0.2,
            worst_token_probability: worst_prob,
            per_sequence_worst_probability: vec![worst_prob],
            gradient_flat: Vec::new(),
        }
    }
}

struct BatchedLossStaticInputs {
    config: Qwen4CheckpointConfig,
    weights: Rc<Qwen4LanguageWeights>,
    post_ple_stack: Rc<CheckpointedPostPleStack>,
    tensors: SharedBatchTensors,
    frozen_rows: MlxArray,
    gather_indices: MlxArray,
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

/// Partitions `sequences` by token length into right-padded micro-batches staying under
/// `MAX_MICROBATCH_PADDED_TOKENS` (`104`), running 100% uncheckpointed.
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

pub(crate) fn partition_sequences_into_uncheckpointed_slices(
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

/// Builds the common Layer-0 lanes, KL auxiliary row, gate-invariance chunks, and answer target
/// arrays shared between row-level micro-batches and Stage-1a shared-delta micro-batches.
pub(crate) fn prepare_common_batch_scaffold(
    env: CommonBatchPrepEnv<'_>,
    sequences: &[TrainingSequencePlan],
    group_preservation: Option<&[u32]>,
) -> Result<CommonBatchScaffold, Qwen4NgramCompilerError> {
    let ctx = runtime_integration::platform_bindings_context()?;
    let head_count = env.ngram_store.hash_tables().head_count();
    let kl_aux_opt = prepare_optional_kl_auxiliary_row(
        &ctx,
        KlAuxiliaryRequest {
            config: env.config,
            weights: env.weights,
            post_ple_stack: env.post_ple_stack,
            ngram_store: env.ngram_store,
            preservation_tokens: group_preservation,
            trainable_slot_by_row: env.trainable_slot_by_row,
            baseline_unscaled_by_row: env.baseline_unscaled_by_row,
        },
    )?;
    let seq_max_tokens = sequences
        .iter()
        .map(|seq| seq.full_token_ids.len())
        .max()
        .unwrap_or(1);
    let max_tokens = match &kl_aux_opt {
        Some(kl_aux) => seq_max_tokens.max(kl_aux.row_ids.len() / head_count),
        None => seq_max_tokens,
    };
    let (mut per_seq_lanes, mut per_seq_row_ids) =
        forward_sequences_to_ple_inputs(&ctx, &env, sequences)?;
    let trainable_positions = collect_batched_trainable_positions(
        sequences,
        &per_seq_row_ids,
        max_tokens,
        head_count,
        env.trainable_slot_by_row,
    )?;
    let gate_invariance = build_consolidated_gate_invariance(
        &ctx,
        env.config,
        env.weights,
        env.ngram_store,
        sequences,
        (&per_seq_lanes, &per_seq_row_ids),
        (max_tokens, env.trainable_slot_by_row),
    )?;
    let (kl_target, kl_flat_positions) = append_kl_auxiliary_row(
        kl_aux_opt,
        sequences.len(),
        max_tokens,
        &mut per_seq_lanes,
        &mut per_seq_row_ids,
    );
    let lanes_before_ple = pad_and_stack_lanes(&ctx, &per_seq_lanes, max_tokens)?;
    let targets = build_batched_answer_targets(sequences, max_tokens, &kl_flat_positions)?;
    Ok(CommonBatchScaffold {
        tensors: SharedBatchTensors {
            rewriting_sequence_count: sequences.len(),
            tensor_batch_size: per_seq_lanes.len(),
            max_tokens,
            total_answer_tokens: targets.total_answer_tokens,
            descriptions: sequences
                .iter()
                .map(|seq| seq.description.clone())
                .collect(),
            answer_spans: targets.answer_spans,
            lanes_before_ple,
            trainable_positions,
            gate_invariance,
            kl_target,
            logit_positions: targets.logit_positions_array,
            target_token_ids: targets.target_token_ids_array,
        },
        per_seq_row_ids,
    })
}

fn prepare_sequence_batch(
    req: &MicrobatchPrepRequest<'_>,
    sequences: &[TrainingSequencePlan],
    group_preservation: Option<&[u32]>,
) -> Result<PreparedSequenceBatch, Qwen4NgramCompilerError> {
    let head_count = req.ngram_store.hash_tables().head_count();
    let scaffold = prepare_common_batch_scaffold(
        CommonBatchPrepEnv {
            config: req.config,
            weights: req.weights,
            post_ple_stack: req.post_ple_stack,
            ngram_store: req.ngram_store,
            trainable_slot_by_row: req.trainable_slot_by_row,
            baseline_unscaled_by_row: req.baseline_unscaled_by_row,
        },
        sequences,
        group_preservation,
    )?;
    let (frozen_rows_array, gather_indices_array) = build_batched_frozen_and_gather_arrays(
        req.ngram_store,
        &scaffold.per_seq_row_ids,
        scaffold.tensors.max_tokens,
        head_count,
        req.trainable_slot_by_row,
        req.frozen_row_overrides,
    )?;
    Ok(PreparedSequenceBatch {
        tensors: scaffold.tensors,
        frozen_rows_array,
        gather_indices_array,
    })
}

struct BatchedAnswerTargets {
    logit_positions_array: MlxArray,
    target_token_ids_array: MlxArray,
    answer_spans: Vec<(i32, i32)>,
    total_answer_tokens: usize,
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
    env: &CommonBatchPrepEnv<'_>,
    sequences: &[TrainingSequencePlan],
) -> Result<(Vec<MlxArray>, Vec<Vec<u64>>), Qwen4NgramCompilerError> {
    let hash_tables = env.ngram_store.hash_tables();
    let mut per_seq_lanes = Vec::with_capacity(sequences.len() + 1);
    let mut per_seq_row_ids = Vec::with_capacity(sequences.len() + 1);
    for seq in sequences {
        per_seq_lanes.push(forward_until_ple_layer_input(
            ctx,
            env.config,
            env.weights,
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
        evaluators.push((eval, batch.tensors.rewriting_sequence_count));
    }
    Ok(evaluators)
}

fn build_single_microbatch_evaluator(
    request: &BatchedEvaluatorBuildRequest<'_>,
    batch: &PreparedSequenceBatch,
) -> Result<MlxClosureValueAndGrad, Qwen4NgramCompilerError> {
    let static_inputs = BatchedLossStaticInputs {
        config: request.config.clone(),
        weights: Rc::clone(request.weights),
        post_ple_stack: Rc::clone(request.post_ple_stack),
        tensors: batch.tensors.retain_clone()?,
        frozen_rows: batch.frozen_rows_array.retain()?,
        gather_indices: batch.gather_indices_array.retain()?,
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
        batch_size: static_inputs.tensors.tensor_batch_size as i32,
        token_count: static_inputs.tensors.max_tokens as i32,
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
    let l2_penalty = static_inputs
        .row_penalty
        .reuse_penalty(ctx, trainable_rows)?;
    static_inputs.tensors.evaluate_post_ple(
        ctx,
        (
            &static_inputs.config,
            &static_inputs.weights,
            &static_inputs.post_ple_stack,
        ),
        &scaled_emb,
        static_inputs.row_penalty.use_ste,
        &l2_penalty,
    )
}
