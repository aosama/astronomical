//! Image preparation for chat requests (user and tool messages).
//!
//! Extracts one token-count vector per message in rendered prompt order and
//! the decoded visual images the engine consumes in that exact same order,
//! keeping vision tower inputs strictly aligned with rendered `<|image_pad|>`
//! placeholders (issue #2320).

use ipc_protocol::ChatMessage;

use super::tokenizer_error::Qwen3_5TokenizerError;
use crate::vision::{ProcessedImage, Qwen3_5ImageProcessor};

/// Per-message `<|image_pad|>` token counts aligned 1-to-1 with the rendered
/// message sequence alongside the decoded visual images in exact prompt order.
pub(super) struct PreparedChatImages {
    pub(super) image_token_counts_per_message: Vec<Vec<usize>>,
    pub(super) processed_visual_images: Vec<ProcessedImage>,
}

pub(super) fn prepare_chat_images<'message>(
    ordered_messages: impl IntoIterator<Item = &'message ChatMessage>,
    image_processor: Option<&Qwen3_5ImageProcessor>,
) -> Result<PreparedChatImages, Qwen3_5TokenizerError> {
    let mut image_token_counts_per_message = Vec::new();
    let mut processed_visual_images = Vec::new();
    for message in ordered_messages {
        let images = message.images();
        let mut per_image_token_counts = Vec::with_capacity(images.len());
        for image_input in images {
            let image_processor =
                image_processor.ok_or(Qwen3_5TokenizerError::ImageInputUnsupported)?;
            let processed_image = image_processor
                .process_image_bytes(&image_input.decoded_bytes)
                .map_err(Qwen3_5TokenizerError::ImageProcessing)?;
            per_image_token_counts.push(processed_image.image_token_count_after_spatial_merge);
            processed_visual_images.push(processed_image);
        }
        image_token_counts_per_message.push(per_image_token_counts);
    }
    Ok(PreparedChatImages {
        image_token_counts_per_message,
        processed_visual_images,
    })
}
