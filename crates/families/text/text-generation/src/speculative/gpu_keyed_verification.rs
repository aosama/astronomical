//! Device-side GPU token selection for speculative draft-tree verification.
//!
//! Folds target-token selection (`[1, rows]` uint32 argmax or keyed Gumbel-max
//! with optional ancestor-aware repetition penalty) into the verify pass's
//! single GPU evaluation so verified rounds read back 64 bytes of token IDs
//! instead of copying megabytes of `[1, rows, vocabulary]` float32 logits.

use mlx_bridge::{MlxArray, MlxDtype};
use model_primitives::gpu_token_sampling::{
    AncestorRepetitionPenalty, KeyedTopKSampleRequest, MAXIMUM_TOP_K, TokenSamplingError,
    build_seen_token_bitset, compute_row_ancestor_masks, sampling_distribution_rows,
    vocabulary_top_k_keyed_sample,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::draft_round_target::{EvaluatedTargetTokenChoices, RoundTree};
use super::speculation_session_admission::VerificationTokenChoice;
use crate::execution_error::TextExecutionError;

/// Appends the evaluation roots of `choices` into `roots`.
pub fn append_target_token_choice_evaluation_arrays<'a>(
    choices: &'a EvaluatedTargetTokenChoices,
    roots: &mut Vec<&'a MlxArray>,
) {
    match choices {
        EvaluatedTargetTokenChoices::HighestLogit { argmax_token_ids } => {
            roots.push(argmax_token_ids);
        }
        EvaluatedTargetTokenChoices::PickedTokens { picked_token_ids } => {
            roots.push(picked_token_ids);
        }
        EvaluatedTargetTokenChoices::RawLogits { per_row_logits } => {
            roots.push(per_row_logits);
        }
        EvaluatedTargetTokenChoices::TopKTopP {
            distribution_token_ids,
            distribution_probabilities,
        } => {
            roots.extend([distribution_token_ids, distribution_probabilities]);
        }
    }
}

/// Builds lazy target-token-choice arrays on top of `per_row_logits` for
/// evaluation inside the draft-tree verify pass.
pub fn build_target_token_choice_arrays(
    runtime: &MlxRuntime,
    per_row_logits: &MlxArray,
    tree: &RoundTree<'_>,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    build_target_token_choice_arrays_with_policy(runtime, per_row_logits, tree, true)
}

/// Policy-gated variant of [`build_target_token_choice_arrays`]: when
/// `allow_gpu_keyed_sample` is `false`, falls back cleanly to `TopKTopP`
/// distribution rows (or `HighestLogit`) rather than returning `RawLogits`
/// without active sequential constraints.
pub fn build_target_token_choice_arrays_with_policy(
    runtime: &MlxRuntime,
    per_row_logits: &MlxArray,
    tree: &RoundTree<'_>,
    allow_gpu_keyed_sample: bool,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    if tree.retain_raw_logits_for_constraints {
        return cast_raw_logits_f32(runtime, per_row_logits);
    }
    let penalty_enabled = tree
        .gpu_repetition_penalty
        .is_some_and(|p| p.repetition_penalty_thousandths != 1_000);
    if !penalty_enabled
        && matches!(
            tree.target_token_choice,
            VerificationTokenChoice::HighestLogit
        )
    {
        return select_argmax_u32(runtime, per_row_logits);
    }
    if allow_gpu_keyed_sample
        && let Some(picked_token_ids) = try_keyed_device_sample(runtime, per_row_logits, tree)?
    {
        return Ok(EvaluatedTargetTokenChoices::PickedTokens { picked_token_ids });
    }
    if penalty_enabled {
        return cast_raw_logits_f32(runtime, per_row_logits);
    }
    match tree.target_token_choice {
        VerificationTokenChoice::HighestLogit => select_argmax_u32(runtime, per_row_logits),
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths: t,
            top_k: k,
            top_p_thousandths: p,
        } => {
            let (distribution_token_ids, distribution_probabilities) =
                sampling_distribution_rows(runtime, per_row_logits, t, p, k)
                    .map_err(into_sampling_exec_error)?;
            Ok(EvaluatedTargetTokenChoices::TopKTopP {
                distribution_token_ids,
                distribution_probabilities,
            })
        }
    }
}

fn select_argmax_u32(
    runtime: &MlxRuntime,
    logits: &MlxArray,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    let raw_idx = runtime.argmax_axis(logits, -1)?;
    Ok(EvaluatedTargetTokenChoices::HighestLogit {
        argmax_token_ids: runtime.astype(&raw_idx, MlxDtype::UInt32)?,
    })
}

fn cast_raw_logits_f32(
    runtime: &MlxRuntime,
    logits: &MlxArray,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    let float_logits = if logits.dtype() == MlxDtype::Float32 {
        logits.retain()?
    } else {
        runtime.astype(logits, MlxDtype::Float32)?
    };
    Ok(EvaluatedTargetTokenChoices::RawLogits {
        per_row_logits: float_logits,
    })
}

fn into_sampling_exec_error(err: TokenSamplingError) -> TextExecutionError {
    TextExecutionError::Runtime(MlxRuntimeError::RuntimeOperation {
        operation: "select draft-tree verification token choices",
        description: err.to_string(),
    })
}

fn try_keyed_device_sample(
    runtime: &MlxRuntime,
    per_row_logits: &MlxArray,
    tree: &RoundTree<'_>,
) -> Result<Option<MlxArray>, TextExecutionError> {
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return Ok(None);
    }
    let (kept_count, temperature_thousandths, top_p_thousandths) = match tree.target_token_choice {
        VerificationTokenChoice::HighestLogit => (1_i32, 0_u16, 1_000_u16),
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths: temp,
            top_k,
            top_p_thousandths: top_p,
        } if top_k > 0 && i32::from(top_k) <= MAXIMUM_TOP_K => (i32::from(top_k), temp, top_p),
        VerificationTokenChoice::TopKTopP { .. } => return Ok(None),
    };
    let anchor_i32 =
        i32::try_from(tree.anchor_position).map_err(|_| TextExecutionError::InvalidInput {
            description: "draft-tree anchor position exceeds int32",
        })?;
    let row_next_positions: Vec<u32> = tree
        .tree_rows
        .positions(anchor_i32)
        .into_iter()
        .map(|pos| (pos + 1) as u32)
        .collect();
    let penalty_tensors = build_optional_penalty_tensors(runtime, per_row_logits, tree)?;
    if tree
        .gpu_repetition_penalty
        .is_some_and(|p| p.repetition_penalty_thousandths != 1_000)
        && penalty_tensors.is_none()
    {
        return Ok(None);
    }
    let penalty_ref = penalty_tensors
        .as_ref()
        .map(|(bitset, ids, masks, factor)| AncestorRepetitionPenalty {
            seen_bitset: bitset,
            tree_token_ids: ids,
            row_ancestor_masks: masks,
            repetition_penalty_thousandths: *factor,
        });
    let picked = vocabulary_top_k_keyed_sample(
        runtime,
        per_row_logits,
        &KeyedTopKSampleRequest {
            kept_count,
            temperature_thousandths,
            top_p_thousandths,
            keyed_seed: tree.keyed_seed,
            row_next_positions: &row_next_positions,
            repetition_penalty: penalty_ref.as_ref(),
        },
    )
    .map_err(into_sampling_exec_error)?;
    Ok(Some(picked))
}

fn build_optional_penalty_tensors(
    runtime: &MlxRuntime,
    per_row_logits: &MlxArray,
    tree: &RoundTree<'_>,
) -> Result<Option<(MlxArray, MlxArray, MlxArray, u16)>, TextExecutionError> {
    let Some(active) = tree
        .gpu_repetition_penalty
        .filter(|p| p.repetition_penalty_thousandths != 1_000)
    else {
        return Ok(None);
    };
    let Some(masks) = compute_row_ancestor_masks(&tree.tree_rows.parent_rows) else {
        return Ok(None);
    };
    let vocab_width = per_row_logits
        .shape()
        .get(2)
        .copied()
        .and_then(|w| usize::try_from(w).ok())
        .unwrap_or(0);
    let bitset = build_seen_token_bitset(runtime, vocab_width, active.penalized_token_ids)
        .map_err(into_sampling_exec_error)?;
    let row_count = i32::try_from(tree.tree_rows.row_count()).map_err(|_| {
        TextExecutionError::InvalidInput {
            description: "draft-tree row count exceeds int32",
        }
    })?;
    let ids = runtime.array_from_u32(&tree.tree_rows.token_ids, &[row_count])?;
    let mask_arr = runtime.array_from_u32(&masks, &[row_count])?;
    Ok(Some((
        bitset,
        ids,
        mask_arr,
        active.repetition_penalty_thousandths,
    )))
}

#[cfg(all(test, feature = "direct-mlx"))]
#[path = "gpu_keyed_verification_tests.rs"]
mod gpu_keyed_verification_tests;
