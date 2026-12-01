//! How much memory serving a pack takes, and what is said when a limit is
//! too small.
//!
//! Every weight is kept in memory today, so nothing can be evicted to make
//! room. A limit that cannot hold the weights and one prompt chunk is
//! refused at load, and a request whose context would not fit under the
//! limit is refused when it starts, each with the size that would work.
//! Failing inside the prompt would tell the person nothing.
//!
//! Beside the weights a request needs:
//!
//! - **Stored memory**, which grows with the context: every whole-context
//!   slot keeps keys and values for every token; every sliding slot keeps
//!   one window of them. Computed from the pack.
//! - **Pictures**, when a request has them: the tower's weights and its
//!   working memory while it reads the largest picture (it runs before the
//!   prompt, and its weights are let go after), then the rows the pictures
//!   become, held while the prompt is read.
//! - **Working memory** while a prompt chunk is read, which does not grow
//!   with the context: attention scores the chunk's queries in blocks of
//!   bounded size. Measured on the first published pack, reading
//!   1,024-token chunks out to a context of 32,768 tokens with the
//!   `mlx_buffer_cache` cleared before each: the peak stayed between 1.54
//!   and 1.78 GB at every context length.

use std::fmt;

use text_generation::ProcessedImage;

use crate::pack::{AttentionSpan, PackDescription};
use crate::plan::ForwardPlan;

const BYTES_PER_GIGABYTE: u64 = 1_073_741_824;
/// Working memory per token of a prompt chunk: 2 GB for 1,024 tokens,
/// above the measured 1.78 GB. Projections and expert rows are per token,
/// so a larger configured chunk is taken to need proportionally more.
const WORKING_BYTES_PER_CHUNK_TOKEN: u64 = 2 * BYTES_PER_GIGABYTE / 1_024;

/// Working memory while the vision tower reads one picture: a fixed part
/// and a part per sub-patch. Measured on the first published pack with its
/// weights in memory and the `mlx_buffer_cache` cleared before each picture:
/// 0.62 GB for 400 sub-patches, 1.26 GB for 2,400, 1.00 GB for 7,600 and
/// 2.85 GB for 42,436 (a 4096 by 4096 picture, the pixel budget's largest
/// square). The growth is not linear: around 2,400 sub-patches attention
/// takes a path that holds more. 1.5 GB and 64 KiB a sub-patch is above
/// every measurement.
const TOWER_WORKING_BYTES_FIXED: u64 = 3 * BYTES_PER_GIGABYTE / 2;
const TOWER_WORKING_BYTES_PER_SUB_PATCH: u64 = 64 * 1_024;

/// What a request's pictures add to its memory: while the tower runs, its
/// weights and its working memory for the largest picture; after it, the
/// rows the prompt reads in place of image tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PictureMemoryCost {
    tower_weight_bytes: u64,
    sub_patches_per_region: u64,
    /// One row of the language model's width, in its activation type.
    bytes_per_picture_row: u64,
}

impl PictureMemoryCost {
    pub(super) fn of(description: &PackDescription, tower_weight_bytes: u64) -> Option<Self> {
        let vision = description.vision?;
        Some(Self {
            tower_weight_bytes,
            sub_patches_per_region: u64::try_from(vision.sub_patches_per_region()).unwrap_or(0),
            bytes_per_picture_row: u64::try_from(description.hidden_size)
                .unwrap_or(0)
                .saturating_mul(description.activation_element_bytes),
        })
    }

    /// The tower's weights and working memory while the largest picture runs.
    fn tower_bytes(self, processed_images: &[ProcessedImage]) -> u64 {
        let mut largest_region_count = 0_u64;
        for processed_image in processed_images {
            largest_region_count = largest_region_count
                .max(processed_image.image_token_count_after_spatial_merge as u64);
        }
        let largest_sub_patch_count =
            largest_region_count.saturating_mul(self.sub_patches_per_region);
        self.tower_weight_bytes
            .saturating_add(TOWER_WORKING_BYTES_FIXED)
            .saturating_add(
                TOWER_WORKING_BYTES_PER_SUB_PATCH.saturating_mul(largest_sub_patch_count),
            )
    }

    /// The rows every picture becomes, which the request keeps while its
    /// prompt is read.
    fn row_bytes(self, processed_images: &[ProcessedImage]) -> u64 {
        let mut region_count = 0_u64;
        for processed_image in processed_images {
            region_count += processed_image.image_token_count_after_spatial_merge as u64;
        }
        region_count.saturating_mul(self.bytes_per_picture_row)
    }
}

/// A memory limit that cannot hold what is asked of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemoryRefusal {
    /// The limit cannot hold the weights and one prompt chunk.
    LimitBelowFloor { floor_bytes: u64, limit_bytes: u64 },
    /// The limit holds the model but not this request's context.
    ContextBeyondLimit { needed_bytes: u64, limit_bytes: u64 },
}

impl fmt::Display for MemoryRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitBelowFloor {
                floor_bytes,
                limit_bytes,
            } => write!(
                formatter,
                "this model keeps all of its weights in memory and needs a memory limit of at least {:.1} GB; the limit is {:.1} GB",
                gigabytes(*floor_bytes),
                gigabytes(*limit_bytes),
            ),
            Self::ContextBeyondLimit {
                needed_bytes,
                limit_bytes,
            } => write!(
                formatter,
                "this conversation needs about {:.1} GB of memory and the limit is {:.1} GB; shorten the conversation or raise the memory limit",
                gigabytes(*needed_bytes),
                gigabytes(*limit_bytes),
            ),
        }
    }
}

fn gigabytes(byte_count: u64) -> f64 {
    byte_count as f64 / BYTES_PER_GIGABYTE as f64
}

/// What a request stores beside the weights, in the pack's own terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RequestMemoryCost {
    /// Keys and values every whole-context slot stores per context token.
    pub(super) stored_bytes_per_context_token: u64,
    /// What the sliding slots store once their windows are full.
    sliding_window_stored_bytes: u64,
}

impl RequestMemoryCost {
    pub(super) fn of(description: &PackDescription, plan: &ForwardPlan) -> Self {
        let mut whole_context_slot_count = 0_u64;
        let mut sliding_slot_count = 0_u64;
        for attention_span in plan.memory_slots() {
            match attention_span {
                AttentionSpan::WholeContext => whole_context_slot_count += 1,
                AttentionSpan::SlidingWindow => sliding_slot_count += 1,
            }
        }
        let attention = &description.attention;
        // Keys and values, each one key-value width per token.
        let stored_bytes_per_token_and_slot = 2_u64
            .saturating_mul(u64::try_from(attention.key_value_width()).unwrap_or(0))
            .saturating_mul(description.activation_element_bytes);
        Self {
            stored_bytes_per_context_token: whole_context_slot_count
                .saturating_mul(stored_bytes_per_token_and_slot),
            sliding_window_stored_bytes: sliding_slot_count
                .saturating_mul(stored_bytes_per_token_and_slot)
                .saturating_mul(u64::try_from(attention.sliding_window_tokens).unwrap_or(0)),
        }
    }

    /// What a request has stored once its context holds `context_tokens`.
    fn stored_bytes(self, context_tokens: u64) -> u64 {
        self.stored_bytes_per_context_token
            .saturating_mul(context_tokens)
            .saturating_add(self.sliding_window_stored_bytes)
    }
}

/// The memory one loaded pack holds and what requests add to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ResidentMemoryBudget {
    /// The routed experts.
    pub(super) expert_bytes: u64,
    /// Every other weight.
    pub(super) other_weight_bytes: u64,
    pub(super) request_cost: RequestMemoryCost,
    /// The largest chunk a prompt is read in.
    pub(super) prompt_chunk_tokens: u64,
    /// What pictures cost, when the pack has a vision tower.
    pub(super) picture_cost: Option<PictureMemoryCost>,
}

impl ResidentMemoryBudget {
    pub(super) fn weight_bytes(self) -> u64 {
        self.expert_bytes.saturating_add(self.other_weight_bytes)
    }

    /// What holding a context of `context_tokens` needs while a prompt
    /// chunk is read, weights included.
    fn request_bytes(self, context_tokens: u64) -> u64 {
        self.weight_bytes()
            .saturating_add(self.request_cost.stored_bytes(context_tokens))
            .saturating_add(WORKING_BYTES_PER_CHUNK_TOKEN.saturating_mul(self.prompt_chunk_tokens))
    }

    /// The smallest MLX limit the pack serves under: the weights and a
    /// prompt of one full chunk.
    pub(super) fn floor_bytes(self) -> u64 {
        self.request_bytes(self.prompt_chunk_tokens)
    }

    /// Whether the pack serves at all under `limit_bytes`.
    pub(super) fn admit_limit(self, limit_bytes: u64) -> Result<(), MemoryRefusal> {
        let floor_bytes = self.floor_bytes();
        if limit_bytes >= floor_bytes {
            Ok(())
        } else {
            Err(MemoryRefusal::LimitBelowFloor {
                floor_bytes,
                limit_bytes,
            })
        }
    }

    /// Whether a request with `prompt_tokens` to read, room for
    /// `output_tokens` of reply and `processed_images` fits under
    /// `limit_bytes`. A prompt is counted as at least one full chunk, which
    /// the floor already holds. The tower runs before the prompt is read,
    /// when the request has stored nothing, so the larger of the two
    /// phases is what must fit, with the pictures' rows held through both.
    pub(super) fn admit_request(
        self,
        prompt_tokens: u64,
        output_tokens: u64,
        processed_images: &[ProcessedImage],
        limit_bytes: u64,
    ) -> Result<(), MemoryRefusal> {
        let context_tokens = prompt_tokens.saturating_add(output_tokens);
        let prompt_phase_bytes = self.request_bytes(context_tokens.max(self.prompt_chunk_tokens));
        let needed_bytes = match (self.picture_cost, processed_images.is_empty()) {
            (Some(picture_cost), false) => {
                let tower_phase_bytes = self
                    .weight_bytes()
                    .saturating_add(picture_cost.tower_bytes(processed_images));
                prompt_phase_bytes
                    .max(tower_phase_bytes)
                    .saturating_add(picture_cost.row_bytes(processed_images))
            }
            _ => prompt_phase_bytes,
        };
        if limit_bytes >= needed_bytes {
            Ok(())
        } else {
            Err(MemoryRefusal::ContextBeyondLimit {
                needed_bytes,
                limit_bytes,
            })
        }
    }
}

#[cfg(test)]
#[path = "memory_budget_tests.rs"]
mod memory_budget_tests;
