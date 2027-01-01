//! GPU-side token-choice arrays for MTP draft and target verification rows.

use engine_core::speculative_decoding::keyed_sampling::keyed_sample;
use engine_core::speculative_decoding::verification_decision::TargetDistribution;
use mlx_bridge::{MlxArray, MlxDtype};
use text_generation::execution_error::TextExecutionError;

use crate::qwen3_5_text::gpu_token_sampling::sampling_distribution_rows;

use crate::qwen3_5_text::model::mtp_drafting::TargetTokenChoice;

/// GPU-side token-choice arrays built from `[1, rows, columns]` logits so
/// verification and async MTP head pipelining can evaluate them alongside
/// decoder state in a single pass.
pub(in crate::qwen3_5_text::model) enum PendingTokenPicks {
    HighestScoring {
        token_ids: MlxArray,
    },
    Sampled {
        kept_token_ids: MlxArray,
        kept_probabilities: MlxArray,
        row_count: usize,
    },
}

impl PendingTokenPicks {
    pub(in crate::qwen3_5_text::model) fn append_evaluation_arrays<'picks>(
        &'picks self,
        arrays: &mut Vec<&'picks MlxArray>,
    ) {
        match self {
            Self::HighestScoring { token_ids } => arrays.push(token_ids),
            Self::Sampled {
                kept_token_ids,
                kept_probabilities,
                ..
            } => {
                arrays.push(kept_token_ids);
                arrays.push(kept_probabilities);
            }
        }
    }

    /// Reads already-evaluated GPU pick arrays on the host without triggering
    /// a second blocking GPU evaluation.
    pub(in crate::qwen3_5_text::model) fn resolve_evaluated(
        &self,
        first_row_position: u32,
        target_token_choice: TargetTokenChoice,
        column_token_ids: Option<&[u32]>,
    ) -> Result<Vec<u32>, TextExecutionError> {
        match self {
            Self::HighestScoring { token_ids } => Ok(token_ids_of_columns(
                token_ids.to_vec_u32()?,
                column_token_ids,
            )),
            Self::Sampled {
                kept_token_ids,
                kept_probabilities,
                row_count,
            } => {
                // `sampling_distribution_rows` already produces Float32
                // probabilities, so `.to_vec_f32()` reads the evaluated host
                // buffer directly without a second astype/eval sync.
                let kept_token_ids =
                    token_ids_of_columns(kept_token_ids.to_vec_u32()?, column_token_ids);
                let kept_probabilities = kept_probabilities.to_vec_f32()?;
                sample_rows_from_host_distributions(
                    &kept_token_ids,
                    &kept_probabilities,
                    *row_count,
                    first_row_position,
                    target_token_choice.keyed_seed,
                )
            }
        }
    }
}

pub(in crate::qwen3_5_text::model) fn build_pending_token_picks(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
    target_token_choice: TargetTokenChoice,
) -> Result<PendingTokenPicks, TextExecutionError> {
    build_pending_token_picks_with_candidates(runtime, per_row_logits, None, target_token_choice)
}

pub(in crate::qwen3_5_text::model) fn build_pending_token_picks_with_candidates(
    runtime: &runtime_integration::MlxRuntime,
    per_row_logits: &MlxArray,
    candidate_token_ids: Option<&MlxArray>,
    target_token_choice: TargetTokenChoice,
) -> Result<PendingTokenPicks, TextExecutionError> {
    let Some(sampling) = target_token_choice.sampling else {
        let local_ids =
            runtime.astype(&runtime.argmax_axis(per_row_logits, -1)?, MlxDtype::UInt32)?;
        let token_ids = map_candidate_ids_on_gpu(runtime, &local_ids, candidate_token_ids)?;
        return Ok(PendingTokenPicks::HighestScoring { token_ids });
    };
    let (local_kept_ids, kept_probabilities) = sampling_distribution_rows(
        runtime,
        per_row_logits,
        sampling.temperature_thousandths,
        sampling.top_p_thousandths,
        sampling.top_k,
    )
    .map_err(|sampling_error| {
        TextExecutionError::from(runtime_integration::MlxRuntimeError::RuntimeOperation {
            operation: "read the target's sampling distribution for drafted rows",
            description: sampling_error.reason,
        })
    })?;
    let kept_token_ids = map_candidate_ids_on_gpu(runtime, &local_kept_ids, candidate_token_ids)?;
    let row_count = per_row_logits.shape()[1] as usize;
    Ok(PendingTokenPicks::Sampled {
        kept_token_ids,
        kept_probabilities,
        row_count,
    })
}

fn map_candidate_ids_on_gpu(
    runtime: &runtime_integration::MlxRuntime,
    local_column_ids: &MlxArray,
    candidate_token_ids: Option<&MlxArray>,
) -> Result<MlxArray, TextExecutionError> {
    let Some(candidate_token_ids) = candidate_token_ids else {
        return Ok(local_column_ids.retain()?);
    };
    let expanded = if local_column_ids.shape().len() < candidate_token_ids.shape().len() {
        let gathered = runtime.take_along_axis(
            candidate_token_ids,
            &runtime.expand_dims(local_column_ids, -1)?,
            -1,
        )?;
        runtime.squeeze_axis(&gathered, -1)?
    } else {
        runtime.take_along_axis(candidate_token_ids, local_column_ids, -1)?
    };
    Ok(expanded)
}

fn sample_rows_from_host_distributions(
    kept_token_ids: &[u32],
    kept_probabilities: &[f32],
    row_count: usize,
    first_row_position: u32,
    keyed_seed: u64,
) -> Result<Vec<u32>, TextExecutionError> {
    let kept_per_row = kept_token_ids.len() / row_count.max(1);
    let mut picks = Vec::with_capacity(row_count);
    for row_index in 0..row_count {
        let row_range = row_index * kept_per_row..(row_index + 1) * kept_per_row;
        let row_distribution = TargetDistribution {
            token_ids: &kept_token_ids[row_range.clone()],
            probabilities: &kept_probabilities[row_range],
        };
        let sampled_position = u64::from(first_row_position) + row_index as u64 + 1;
        picks.push(
            keyed_sample(keyed_seed, sampled_position, &row_distribution).ok_or(
                TextExecutionError::InvalidInput {
                    description: "a verified row's sampling distribution kept no token",
                },
            )?,
        );
    }
    Ok(picks)
}

fn token_ids_of_columns(columns: Vec<u32>, column_token_ids: Option<&[u32]>) -> Vec<u32> {
    match column_token_ids {
        None => columns,
        Some(column_token_ids) => columns
            .into_iter()
            .map(|column| column_token_ids[column as usize])
            .collect(),
    }
}
