//! `EngramEdit` (`arXiv:2610.10533` Eq. 21 & Appendix B.4.2) KL subject-essence preservation regularizer.
//!
//! Constrains intrinsic subject N-gram updates on `"<|im_start|>user\n{subject} is a"`
//! ($\lambda_{\mathrm{KL}} = 0.0625$) without penalizing phrasing-specific relation 3-grams,
//! preventing Layer-1 residual updates from erasing the subject's lexical identity during
//! Chain-of-Thought (`<think>`) reasoning.

use std::collections::HashMap;

use mlx_bridge::{MlxArray, MlxBindingsContext, MlxDtype};
use qwen4_ngram_store::config::Qwen4CheckpointConfig;
use qwen4_ngram_store::ngram_shard_io::NgramShardFileStore;

use crate::error::Qwen4NgramCompilerError;
use crate::fact_compiler::row_bindings::gather_scaled_embeddings_from_map;
use crate::forward::{
    CheckpointedPostPleStack, DifferentiableNgramOverride, forward_until_ple_layer_input,
};
use crate::weights::Qwen4LanguageWeights;

/// Exact KL weight $\lambda_{\mathrm{KL}} = 0.0625$ from `EngramEdit` (`arXiv:2610.10533` App. B.4.2).
pub(crate) const KL_ESSENCE_PRESERVATION_WEIGHT: f32 = 0.0625;

pub(crate) struct PrecomputedKlTarget {
    pub baseline_probs: MlxArray,
    pub baseline_neg_entropy: MlxArray,
    pub kl_position_count: usize,
}

impl PrecomputedKlTarget {
    pub(crate) fn retain_clone(&self) -> Result<Self, Qwen4NgramCompilerError> {
        Ok(Self {
            baseline_probs: self.baseline_probs.retain()?,
            baseline_neg_entropy: self.baseline_neg_entropy.retain()?,
            kl_position_count: self.kl_position_count,
        })
    }
}

/// Prepared auxiliary KL preservation row to append onto micro-batch 0's Layer-1 PLE inputs.
pub(crate) struct PreparedKlAuxiliaryRow {
    pub lanes_before_ple: MlxArray,
    pub row_ids: Vec<u64>,
    pub local_kl_positions: Vec<usize>,
    pub target: PrecomputedKlTarget,
}

/// Inputs for building an optional KL subject-essence preservation auxiliary row.
pub(crate) struct KlAuxiliaryRequest<'a> {
    pub config: &'a Qwen4CheckpointConfig,
    pub weights: &'a Qwen4LanguageWeights,
    pub post_ple_stack: &'a CheckpointedPostPleStack,
    pub ngram_store: &'a NgramShardFileStore,
    pub preservation_tokens: Option<&'a [u32]>,
    pub trainable_slot_by_row: &'a HashMap<u64, usize>,
    pub baseline_unscaled_by_row: &'a HashMap<u64, Vec<f32>>,
}

/// Checks whether `preservation_tokens` activates at least one row in `trainable_slot_by_row`.
#[must_use]
pub(crate) fn has_active_kl_positions(
    ngram_store: &NgramShardFileStore,
    preservation_tokens: Option<&[u32]>,
    trainable_slot_by_row: &HashMap<u64, usize>,
) -> Option<usize> {
    let tokens = preservation_tokens.filter(|slice| !slice.is_empty())?;
    let hash_tables = ngram_store.hash_tables();
    let row_ids = hash_tables.row_ids(&hash_tables.initial_context(), tokens);
    let positions = select_preservation_kl_positions(
        &row_ids,
        tokens.len(),
        hash_tables.head_count(),
        trainable_slot_by_row,
    );
    (!positions.is_empty()).then_some(tokens.len())
}

#[must_use]
fn select_preservation_kl_positions(
    preservation_row_ids: &[u64],
    token_count: usize,
    head_count: usize,
    trainable_slot_by_row: &HashMap<u64, usize>,
) -> Vec<usize> {
    if token_count == 0 {
        return Vec::new();
    }
    let last_trainable_pos = (0..token_count).rev().find(|&pos| {
        preservation_row_ids[pos * head_count..(pos + 1) * head_count]
            .iter()
            .any(|row_id| trainable_slot_by_row.contains_key(row_id))
    });
    let Some(subject_pos) = last_trainable_pos else {
        return Vec::new();
    };
    let final_pos = token_count - 1;
    if subject_pos == final_pos {
        vec![subject_pos]
    } else {
        vec![subject_pos, final_pos]
    }
}

/// Builds an auxiliary KL preservation row when `preservation_tokens` touches `trainable_slot_by_row`.
pub(crate) fn prepare_optional_kl_auxiliary_row(
    ctx: &MlxBindingsContext,
    req: KlAuxiliaryRequest<'_>,
) -> Result<Option<PreparedKlAuxiliaryRow>, Qwen4NgramCompilerError> {
    let Some(tokens) = req.preservation_tokens.filter(|slice| !slice.is_empty()) else {
        return Ok(None);
    };
    let hash_tables = req.ngram_store.hash_tables();
    let row_ids = hash_tables.row_ids(&hash_tables.initial_context(), tokens);
    let local_kl_positions = select_preservation_kl_positions(
        &row_ids,
        tokens.len(),
        hash_tables.head_count(),
        req.trainable_slot_by_row,
    );
    if local_kl_positions.is_empty() {
        return Ok(None);
    }
    let lanes_before_ple = forward_until_ple_layer_input(ctx, req.config, req.weights, tokens)?;
    let target = precompute_baseline_kl_target(
        ctx,
        req.config,
        req.weights,
        req.post_ple_stack,
        req.ngram_store,
        (tokens, &row_ids, &local_kl_positions),
        req.baseline_unscaled_by_row,
    )?;
    Ok(Some(PreparedKlAuxiliaryRow {
        lanes_before_ple,
        row_ids,
        local_kl_positions,
        target,
    }))
}

fn precompute_baseline_kl_target(
    ctx: &MlxBindingsContext,
    config: &Qwen4CheckpointConfig,
    weights: &Qwen4LanguageWeights,
    post_ple_stack: &CheckpointedPostPleStack,
    ngram_store: &NgramShardFileStore,
    (preservation_tokens, preservation_row_ids, local_kl_positions): (&[u32], &[u64], &[usize]),
    baseline_unscaled_by_row: &HashMap<u64, Vec<f32>>,
) -> Result<PrecomputedKlTarget, Qwen4NgramCompilerError> {
    let lanes_in = forward_until_ple_layer_input(ctx, config, weights, preservation_tokens)?;
    let scaled_host = gather_scaled_embeddings_from_map(
        ngram_store,
        preservation_row_ids,
        baseline_unscaled_by_row,
    )?;
    let scaled_arr = MlxArray::from_f32(
        &scaled_host,
        &[
            1,
            preservation_tokens.len() as i32,
            config.ngram_embedding_width as i32,
        ],
    )?;
    let pos_i32: Vec<i32> = local_kl_positions.iter().map(|&pos| pos as i32).collect();
    let pos_arr = MlxArray::from_i32(&pos_i32, &[pos_i32.len() as i32])?;
    let forward_out = post_ple_stack.forward_answer_logits(
        ctx,
        config,
        weights,
        &lanes_in,
        &pos_arr,
        DifferentiableNgramOverride {
            scaled_embeddings: &scaled_arr,
        },
    )?;
    let kl_count = local_kl_positions.len();
    let vocab_size = config.vocabulary_size as i32;
    let logits_2d = ctx.reshape(
        &forward_out.vocabulary_logits,
        &[kl_count as i32, vocab_size],
    )?;
    detach_kl_probs_and_neg_entropy(ctx, &logits_2d, kl_count)
}

fn detach_kl_probs_and_neg_entropy(
    ctx: &MlxBindingsContext,
    logits_2d: &MlxArray,
    kl_count: usize,
) -> Result<PrecomputedKlTarget, Qwen4NgramCompilerError> {
    let log_z = ctx.logsumexp_axis(logits_2d, -1, true)?;
    let base_log_probs = ctx.subtract(logits_2d, &log_z)?;
    let base_probs = ctx.exp(&base_log_probs)?;
    let base_neg_entropy = ctx.sum_axis(&ctx.multiply(&base_probs, &base_log_probs)?, -1, false)?;
    let detached_probs = ctx.stop_gradient(&base_probs)?;
    let detached_neg_entropy = ctx.stop_gradient(&base_neg_entropy)?;
    detached_probs.evaluate()?;
    detached_neg_entropy.evaluate()?;
    Ok(PrecomputedKlTarget {
        baseline_probs: detached_probs,
        baseline_neg_entropy: detached_neg_entropy,
        kl_position_count: kl_count,
    })
}

/// Evaluates $\lambda_{\mathrm{KL}} \cdot \mathbb{E}_t\bigl[D_{\mathrm{KL}}(p_0^{(t)} \,\|\, p_\theta^{(t)})\bigr]$
/// on the trailing `kl_target.kl_position_count` slices of `all_logits_3d`.
pub(crate) fn compute_kl_essence_preservation_loss(
    ctx: &MlxBindingsContext,
    all_logits_3d: &MlxArray,
    answer_token_count: usize,
    vocab_size: u32,
    kl_target: Option<&PrecomputedKlTarget>,
) -> Result<MlxArray, Qwen4NgramCompilerError> {
    let Some(target) = kl_target else {
        return Ok(ctx.full(&[], 0.0_f32, MlxDtype::Float32)?);
    };
    let start = answer_token_count as i32;
    let end = (answer_token_count + target.kl_position_count) as i32;
    let vocab_i32 = vocab_size as i32;
    let kl_slice_3d = ctx.slice(
        all_logits_3d,
        &[0, start, 0],
        &[1, end, vocab_i32],
        &[1, 1, 1],
    )?;
    let kl_logits_2d = ctx.reshape(&kl_slice_3d, &[target.kl_position_count as i32, vocab_i32])?;
    let log_z = ctx.logsumexp_axis(&kl_logits_2d, -1, true)?;
    let current_log_probs = ctx.subtract(&kl_logits_2d, &log_z)?;
    let cross_entropy = ctx.multiply_scalar(
        &ctx.sum_axis(
            &ctx.multiply(&target.baseline_probs, &current_log_probs)?,
            -1,
            false,
        )?,
        -1.0,
    )?;
    let per_pos_kl = ctx.add(&target.baseline_neg_entropy, &cross_entropy)?;
    let mean_kl = ctx.mean(&per_pos_kl, false)?;
    Ok(ctx.multiply_scalar(&mean_kl, KL_ESSENCE_PRESERVATION_WEIGHT)?)
}
