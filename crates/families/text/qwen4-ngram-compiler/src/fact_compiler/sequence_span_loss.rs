//! Per-sequence answer span cross-entropy with soft-max worst-token spotlighting and dynamic
//! per-sequence loss balancing for batched Qwen4 N-gram compilation.

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};

use crate::error::Qwen4NgramCompilerError;

// Balanced spotlight temperature (`1.3`) and weight (`0.30`) polish lagging transition tokens
// (`</think>` or post-`'The'` token 1) while letting full-sentence cross-entropy lock in rapidly.
const SOFT_MAX_NLL_TEMPERATURE: f32 = 1.3;
const SOFT_MAX_NLL_WEIGHT: f32 = 0.30;
// Dynamic per-sequence weight floor (`0.50`) and cap (`2.2`) balance paired `[Off, High]` sequences.
const MIN_SEQUENCE_GRADIENT_WEIGHT: f32 = 0.50;
const MAX_SEQUENCE_GRADIENT_WEIGHT: f32 = 2.2;

pub(crate) struct SpanObjectivesSummary {
    pub ce_objective: MlxArray,
    pub mean_nll: MlxArray,
    pub global_max_nll: MlxArray,
    pub per_seq_max_vec: MlxArray,
}

struct SpanEvalArrays {
    w_b: MlxArray,
    weighted_seq: MlxArray,
    seq_mean: MlxArray,
    seq_max: MlxArray,
    det_max_1d: MlxArray,
}

/// Computes answer cross-entropy with soft-max worst-token spotlighting and per-sequence metrics.
pub(crate) fn compute_answer_span_nll_and_metrics(
    ctx: &MlxBindingsContext,
    all_logits_3d: &MlxArray,
    total_answer_tokens: usize,
    vocabulary_size: u32,
    has_kl_tail: bool,
    target_token_ids: &MlxArray,
    answer_spans: &[(i32, i32)],
) -> Result<SpanObjectivesSummary, Qwen4NgramCompilerError> {
    let per_token_nll = extract_per_token_answer_nll(
        ctx,
        all_logits_3d,
        total_answer_tokens,
        vocabulary_size,
        has_kl_tail,
        target_token_ids,
    )?;
    accumulate_sequence_span_objectives(ctx, &per_token_nll, answer_spans)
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
    total_answer_tokens: usize,
    vocabulary_size: u32,
    has_kl_tail: bool,
    target_token_ids: &MlxArray,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let total_ans = total_answer_tokens as i32;
    let vocab_size = vocabulary_size as i32;
    let answer_slice = if has_kl_tail {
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
        &ctx.take_along_axis(&pred_logits, &ctx.expand_dims(target_token_ids, -1)?, -1)?,
        &[-1],
    )?;
    Ok(ctx.subtract(&log_z, &chosen)?)
}
