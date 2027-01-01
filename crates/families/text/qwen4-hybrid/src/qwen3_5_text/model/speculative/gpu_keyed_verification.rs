//! Target-token-choice array construction, device-side keyed Gumbel-max
//! verification sampling, and optional ancestor-aware repetition penalty setup
//! for speculative draft-tree verification (`#3645`).

use engine_core::speculative_decoding::tree_rows::TreeRows;
use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_core::draft_tree_decode::draft_round_target::{
    EvaluatedTargetTokenChoices, GpuRepetitionPenalty, RoundTree,
};
use crate::qwen3_5_core::draft_tree_decode::speculation_session_admission::VerificationTokenChoice;

/// Builds the verify pass's target-token-choice arrays inside the single GPU
/// evaluation, preferring fused GPU keyed Gumbel-max + optional ancestor
/// repetition penalty (`#3645`) whenever no host grammar constraint requires
/// raw logits.
pub(in crate::qwen3_5_text::model) fn build_target_token_choice_arrays(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
    round_tree: &RoundTree<'_>,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    if round_tree.retain_raw_logits_for_constraints {
        return Ok(EvaluatedTargetTokenChoices::RawLogits {
            per_row_logits: as_float32_logits(runtime, per_row_logits)?,
        });
    }
    let has_active_penalty = round_tree
        .gpu_repetition_penalty
        .is_some_and(|penalty| penalty.repetition_penalty_thousandths != 1_000);
    if !has_active_penalty
        && matches!(
            round_tree.target_token_choice,
            VerificationTokenChoice::HighestLogit
        )
    {
        return argmax_token_choice(runtime, per_row_logits);
    }
    if let Some(picked_token_ids) =
        try_build_gpu_keyed_picked_tokens(runtime, per_row_logits, round_tree)?
    {
        return Ok(EvaluatedTargetTokenChoices::PickedTokens { picked_token_ids });
    }
    fallback_target_token_choice_arrays(runtime, per_row_logits, round_tree, has_active_penalty)
}

fn fallback_target_token_choice_arrays(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
    round_tree: &RoundTree<'_>,
    has_active_penalty: bool,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    if has_active_penalty {
        // Never silently drop an active repetition penalty when Metal or the
        // GPU kernel constraints are unavailable; let the host sequential path
        // apply the exact penalty instead.
        return Ok(EvaluatedTargetTokenChoices::RawLogits {
            per_row_logits: as_float32_logits(runtime, per_row_logits)?,
        });
    }
    match round_tree.target_token_choice {
        VerificationTokenChoice::HighestLogit => argmax_token_choice(runtime, per_row_logits),
        VerificationTokenChoice::TopKTopP {
            temperature_thousandths,
            top_k,
            top_p_thousandths,
        } => {
            let (distribution_token_ids, distribution_probabilities) =
                crate::qwen3_5_text::gpu_token_sampling::sampling_distribution_rows(
                    runtime,
                    per_row_logits,
                    temperature_thousandths,
                    top_p_thousandths,
                    top_k,
                )
                .map_err(crate::qwen3_5_text::InferenceEngineError::from)
                .map_err(sampling_failure)?;
            Ok(EvaluatedTargetTokenChoices::TopKTopP {
                distribution_token_ids,
                distribution_probabilities,
            })
        }
    }
}

fn argmax_token_choice(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
) -> Result<EvaluatedTargetTokenChoices, TextExecutionError> {
    let argmax_token_ids =
        runtime.astype(&runtime.argmax_axis(per_row_logits, -1)?, MlxDtype::UInt32)?;
    Ok(EvaluatedTargetTokenChoices::HighestLogit { argmax_token_ids })
}

fn as_float32_logits(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
) -> Result<MlxArray, TextExecutionError> {
    if per_row_logits.dtype() == MlxDtype::Float32 {
        Ok(per_row_logits.retain()?)
    } else {
        Ok(runtime.astype(per_row_logits, MlxDtype::Float32)?)
    }
}

fn sampling_failure(
    sampling_error: crate::qwen3_5_text::InferenceEngineError,
) -> TextExecutionError {
    TextExecutionError::Runtime(runtime_integration::MlxRuntimeError::RuntimeOperation {
        operation: "select verified draft-tree token choices",
        description: sampling_error.to_string(),
    })
}

struct OwnedGpuAncestorPenalty {
    seen_bitset: MlxArray,
    tree_token_ids: MlxArray,
    row_ancestor_masks: MlxArray,
    repetition_penalty_thousandths: u16,
}

impl OwnedGpuAncestorPenalty {
    fn as_kernel_input(
        &self,
    ) -> crate::qwen3_5_text::gpu_token_sampling::AncestorRepetitionPenalty<'_> {
        crate::qwen3_5_text::gpu_token_sampling::AncestorRepetitionPenalty {
            seen_bitset: &self.seen_bitset,
            tree_token_ids: &self.tree_token_ids,
            row_ancestor_masks: &self.row_ancestor_masks,
            repetition_penalty_thousandths: self.repetition_penalty_thousandths,
        }
    }
}

fn build_owned_gpu_ancestor_penalty(
    runtime: &runtime_integration::MlxRuntime,
    tree_rows: &TreeRows,
    vocab_size: usize,
    penalty: GpuRepetitionPenalty<'_>,
) -> Result<Option<OwnedGpuAncestorPenalty>, TextExecutionError> {
    let Some(ancestor_masks_vec) =
        crate::qwen3_5_text::gpu_token_sampling::compute_row_ancestor_masks(&tree_rows.parent_rows)
    else {
        return Ok(None);
    };
    let seen_bitset = crate::qwen3_5_text::gpu_token_sampling::build_seen_token_bitset(
        runtime,
        vocab_size,
        penalty.penalized_token_ids,
    )
    .map_err(crate::qwen3_5_text::InferenceEngineError::from)
    .map_err(sampling_failure)?;
    let row_len = tree_rows.row_count() as i32;
    let tree_token_ids = runtime.array_from_u32(&tree_rows.token_ids, &[row_len])?;
    let row_ancestor_masks = runtime.array_from_u32(&ancestor_masks_vec, &[row_len])?;
    Ok(Some(OwnedGpuAncestorPenalty {
        seen_bitset,
        tree_token_ids,
        row_ancestor_masks,
        repetition_penalty_thousandths: penalty.repetition_penalty_thousandths,
    }))
}

fn try_build_gpu_keyed_picked_tokens(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
    round_tree: &RoundTree<'_>,
) -> Result<Option<MlxArray>, TextExecutionError> {
    if !mlx_bridge::metal_is_available().unwrap_or(false) {
        return Ok(None);
    }
    let (kept_count, temperature_thousandths, top_p_thousandths) =
        match round_tree.target_token_choice {
            VerificationTokenChoice::HighestLogit => (1_i32, 0_u16, 1_000_u16),
            VerificationTokenChoice::TopKTopP {
                temperature_thousandths,
                top_k,
                top_p_thousandths,
            } => {
                if i32::from(top_k) > crate::qwen3_5_text::gpu_token_sampling::MAXIMUM_TOP_K
                    || top_k == 0
                {
                    return Ok(None);
                }
                (i32::from(top_k), temperature_thousandths, top_p_thousandths)
            }
        };
    let anchor_i32 = i32::try_from(round_tree.anchor_position).map_err(|_| {
        TextExecutionError::InvalidInput {
            description: "anchor position exceeds MLX int32 range",
        }
    })?;
    let row_next_positions: Vec<u32> = round_tree
        .tree_rows
        .positions(anchor_i32)
        .into_iter()
        .map(|pos| (pos + 1) as u32)
        .collect();
    let vocab_size = per_row_logits
        .shape()
        .get(2)
        .copied()
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    let penalty_storage = match round_tree
        .gpu_repetition_penalty
        .filter(|penalty| penalty.repetition_penalty_thousandths != 1_000)
    {
        Some(penalty) => {
            let Some(owned) = build_owned_gpu_ancestor_penalty(
                runtime,
                round_tree.tree_rows,
                vocab_size,
                penalty,
            )?
            else {
                return Ok(None);
            };
            Some(owned)
        }
        None => None,
    };
    let penalty_ref = penalty_storage
        .as_ref()
        .map(OwnedGpuAncestorPenalty::as_kernel_input);
    let picked = crate::qwen3_5_text::gpu_token_sampling::vocabulary_top_k_keyed_sample(
        runtime,
        per_row_logits,
        &crate::qwen3_5_text::gpu_token_sampling::KeyedTopKSampleRequest {
            kept_count,
            temperature_thousandths,
            top_p_thousandths,
            keyed_seed: round_tree.keyed_seed,
            row_next_positions: &row_next_positions,
            repetition_penalty: penalty_ref.as_ref(),
        },
    )
    .map_err(crate::qwen3_5_text::InferenceEngineError::from)
    .map_err(sampling_failure)?;
    Ok(Some(picked))
}
