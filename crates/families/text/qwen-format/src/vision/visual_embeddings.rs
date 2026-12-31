//! Pure planning for image-aware astro SSD prompt cache restore and visual row suffixes.

use thiserror::Error;

#[cfg(test)]
mod tests;

/// One source image whose persisted or computed visual rows are still needed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen3_5VisualEmbeddingRequiredImage {
    image_index: usize,
    image_visual_embedding_row_count: usize,
    suffix_start_row: usize,
    suffix_row_count: usize,
}

impl Qwen3_5VisualEmbeddingRequiredImage {
    /// Builds a required-image row range in original request image order.
    #[must_use]
    pub const fn new(
        image_index: usize,
        image_visual_embedding_row_count: usize,
        suffix_start_row: usize,
        suffix_row_count: usize,
    ) -> Self {
        Self {
            image_index,
            image_visual_embedding_row_count,
            suffix_start_row,
            suffix_row_count,
        }
    }

    /// Returns the image ordinal from the original request.
    #[must_use]
    pub const fn image_index(&self) -> usize {
        self.image_index
    }

    /// Returns the complete row count for this image before suffix slicing.
    #[must_use]
    pub const fn image_visual_embedding_row_count(&self) -> usize {
        self.image_visual_embedding_row_count
    }

    /// Returns the first row still needed from this image.
    #[must_use]
    pub const fn suffix_start_row(&self) -> usize {
        self.suffix_start_row
    }

    /// Returns how many rows remain needed from this image.
    #[must_use]
    pub const fn suffix_row_count(&self) -> usize {
        self.suffix_row_count
    }
}

/// Visual rows required after an optional astro SSD prompt cache restore.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen3_5VisualEmbeddingSuffixPlan {
    restored_visual_embedding_row_count: usize,
    remaining_visual_embedding_row_count: usize,
    required_images: Vec<Qwen3_5VisualEmbeddingRequiredImage>,
}

impl Qwen3_5VisualEmbeddingSuffixPlan {
    /// Returns how many image-pad rows are already represented by restored decoder state.
    #[must_use]
    pub const fn restored_visual_embedding_row_count(&self) -> usize {
        self.restored_visual_embedding_row_count
    }

    /// Returns how many visual rows remain for suffix prefill.
    #[must_use]
    pub const fn remaining_visual_embedding_row_count(&self) -> usize {
        self.remaining_visual_embedding_row_count
    }

    /// Returns required images in original request order, preserving duplicates.
    #[must_use]
    pub fn required_images(&self) -> &[Qwen3_5VisualEmbeddingRequiredImage] {
        &self.required_images
    }
}

/// Absolute prompt token offsets enclosing one required image's remaining
/// `image_pad` tokens after `prefill_cursor` (issue #3689).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen3_5VisualEmbeddingTokenSpan {
    first_pad_token_offset: usize,
    after_last_pad_token_offset: usize,
}

impl Qwen3_5VisualEmbeddingTokenSpan {
    /// Constructs a required image's half-open prompt token span.
    #[must_use]
    pub const fn new(first_pad_token_offset: usize, after_last_pad_token_offset: usize) -> Self {
        Self {
            first_pad_token_offset,
            after_last_pad_token_offset,
        }
    }

    /// Absolute prompt token index of this image's first remaining pad token.
    /// GPU prompt prefill must stop at or before this offset until this image's
    /// visual embeddings are available.
    #[must_use]
    pub const fn first_pad_token_offset(&self) -> usize {
        self.first_pad_token_offset
    }

    /// Exclusive absolute prompt token index immediately after this image's
    /// final remaining pad token.
    #[must_use]
    pub const fn after_last_pad_token_offset(&self) -> usize {
        self.after_last_pad_token_offset
    }
}

/// Maps each image in `suffix_plan.required_images()` to the half-open prompt
/// token range `[first_pad_token_offset, after_last_pad_token_offset)` holding
/// its remaining `image_pad_token_id` entries in `prompt_token_ids[prefill_cursor..]`.
pub fn plan_qwen3_5_visual_embedding_token_spans(
    prompt_token_ids: &[u32],
    prefill_cursor: usize,
    suffix_plan: &Qwen3_5VisualEmbeddingSuffixPlan,
    image_pad_token_id: u32,
) -> Result<Vec<Qwen3_5VisualEmbeddingTokenSpan>, Qwen3_5VisualEmbeddingSuffixPlanError> {
    if prefill_cursor > prompt_token_ids.len() {
        return Err(
            Qwen3_5VisualEmbeddingSuffixPlanError::RestoredTokenCountExceedsPrompt {
                restored_token_count: prefill_cursor,
                prompt_token_count: prompt_token_ids.len(),
            },
        );
    }
    let mut pad_offsets = prompt_token_ids[prefill_cursor..]
        .iter()
        .enumerate()
        .filter_map(|(relative_offset, token_id)| {
            (*token_id == image_pad_token_id).then_some(prefill_cursor + relative_offset)
        });
    let expected_pad_count = suffix_plan.remaining_visual_embedding_row_count();
    let mut token_spans = Vec::with_capacity(suffix_plan.required_images().len());
    let mut matched_pad_count = 0_usize;
    for required_image in suffix_plan.required_images() {
        let needed_rows = required_image.suffix_row_count();
        if needed_rows == 0 {
            return Err(Qwen3_5VisualEmbeddingSuffixPlanError::ZeroImageRows {
                image_index: required_image.image_index(),
            });
        }
        let first_pad_token_offset = pad_offsets
            .next()
            .ok_or_else(|| pad_count_mismatch(matched_pad_count, expected_pad_count))?;
        let mut last_pad_token_offset = first_pad_token_offset;
        matched_pad_count += 1;
        for _remaining_row in 1..needed_rows {
            last_pad_token_offset = pad_offsets
                .next()
                .ok_or_else(|| pad_count_mismatch(matched_pad_count, expected_pad_count))?;
            matched_pad_count += 1;
        }
        token_spans.push(Qwen3_5VisualEmbeddingTokenSpan::new(
            first_pad_token_offset,
            last_pad_token_offset + 1,
        ));
    }
    let extra_pad_count = pad_offsets.count();
    if extra_pad_count > 0 {
        return Err(pad_count_mismatch(
            matched_pad_count + extra_pad_count,
            expected_pad_count,
        ));
    }
    Ok(token_spans)
}

const fn pad_count_mismatch(
    prompt_image_pad_token_count: usize,
    total_visual_embedding_row_count: usize,
) -> Qwen3_5VisualEmbeddingSuffixPlanError {
    Qwen3_5VisualEmbeddingSuffixPlanError::ImagePadCountMismatch {
        prompt_image_pad_token_count,
        total_visual_embedding_row_count,
    }
}

/// Plans visual embedding rows needed after restoring a prompt prefix.
pub fn plan_qwen3_5_visual_embedding_suffix(
    prompt_token_ids: &[u32],
    restored_token_count: usize,
    ordered_image_visual_embedding_row_counts: &[usize],
    image_pad_token_id: u32,
) -> Result<Qwen3_5VisualEmbeddingSuffixPlan, Qwen3_5VisualEmbeddingSuffixPlanError> {
    if restored_token_count > prompt_token_ids.len() {
        return Err(
            Qwen3_5VisualEmbeddingSuffixPlanError::RestoredTokenCountExceedsPrompt {
                restored_token_count,
                prompt_token_count: prompt_token_ids.len(),
            },
        );
    }
    if let Some((image_index, _)) = ordered_image_visual_embedding_row_counts
        .iter()
        .enumerate()
        .find(|(_, image_visual_embedding_row_count)| **image_visual_embedding_row_count == 0)
    {
        return Err(Qwen3_5VisualEmbeddingSuffixPlanError::ZeroImageRows { image_index });
    }
    let prompt_image_pad_token_count = prompt_token_ids
        .iter()
        .filter(|token_id| **token_id == image_pad_token_id)
        .count();
    let total_visual_embedding_row_count = ordered_image_visual_embedding_row_counts
        .iter()
        .try_fold(
            0_usize,
            |total_visual_embedding_row_count, image_row_count| {
                total_visual_embedding_row_count.checked_add(*image_row_count)
            },
        )
        .ok_or(Qwen3_5VisualEmbeddingSuffixPlanError::ImageRowCountOverflow)?;
    if prompt_image_pad_token_count != total_visual_embedding_row_count {
        return Err(
            Qwen3_5VisualEmbeddingSuffixPlanError::ImagePadCountMismatch {
                prompt_image_pad_token_count,
                total_visual_embedding_row_count,
            },
        );
    }

    let restored_visual_embedding_row_count = prompt_token_ids[..restored_token_count]
        .iter()
        .filter(|token_id| **token_id == image_pad_token_id)
        .count();
    let remaining_visual_embedding_row_count =
        total_visual_embedding_row_count.saturating_sub(restored_visual_embedding_row_count);
    let mut remaining_restored_visual_embedding_row_count = restored_visual_embedding_row_count;
    let mut required_images = Vec::with_capacity(ordered_image_visual_embedding_row_counts.len());
    for (image_index, image_visual_embedding_row_count) in ordered_image_visual_embedding_row_counts
        .iter()
        .copied()
        .enumerate()
    {
        if remaining_restored_visual_embedding_row_count >= image_visual_embedding_row_count {
            remaining_restored_visual_embedding_row_count -= image_visual_embedding_row_count;
            continue;
        }
        let suffix_start_row = remaining_restored_visual_embedding_row_count;
        let suffix_row_count = image_visual_embedding_row_count - suffix_start_row;
        required_images.push(Qwen3_5VisualEmbeddingRequiredImage::new(
            image_index,
            image_visual_embedding_row_count,
            suffix_start_row,
            suffix_row_count,
        ));
        remaining_restored_visual_embedding_row_count = 0;
    }
    Ok(Qwen3_5VisualEmbeddingSuffixPlan {
        restored_visual_embedding_row_count,
        remaining_visual_embedding_row_count,
        required_images,
    })
}

/// One invalid visual suffix-planning input.
#[derive(Debug, Error, Eq, PartialEq)]
pub enum Qwen3_5VisualEmbeddingSuffixPlanError {
    #[error(
        "restored token count {restored_token_count} exceeds prompt length {prompt_token_count}"
    )]
    RestoredTokenCountExceedsPrompt {
        restored_token_count: usize,
        prompt_token_count: usize,
    },
    #[error("image {image_index} has zero visual rows")]
    ZeroImageRows { image_index: usize },
    #[error("total image visual row count overflowed")]
    ImageRowCountOverflow,
    #[error(
        "prompt has {prompt_image_pad_token_count} image-pad tokens but images provide {total_visual_embedding_row_count} visual rows"
    )]
    ImagePadCountMismatch {
        prompt_image_pad_token_count: usize,
        total_visual_embedding_row_count: usize,
    },
}
