//! Moves decoded request images from the REST validation layer into the
//! worker IPC representation without copying image buffers.
//!
//! All three REST endpoints (OpenAI Chat Completions, OpenAI Responses, and
//! Anthropic Messages) attach tool-result images directly to their owning
//! `ChatMessage::Tool` so vision prompts render them inside `<tool_response>`
//! (issue #2320).

use ipc_protocol::ChatImageInput;
use rest_contract::DecodedImageInput;

/// The worker's form of one decoded request image.
///
/// The decoded bytes move. Copying them would duplicate up to the per-image
/// budget on every request that carries a picture.
pub(crate) fn chat_image_input(image: DecodedImageInput) -> ChatImageInput {
    let (mime_type, decoded_bytes) = image.into_owned_parts();
    ChatImageInput {
        mime_type,
        decoded_bytes,
    }
}

/// Moves a sequence of decoded request images into worker IPC inputs.
pub(crate) fn chat_image_inputs(
    images: impl IntoIterator<Item = DecodedImageInput>,
) -> Vec<ChatImageInput> {
    images.into_iter().map(chat_image_input).collect()
}

#[cfg(test)]
#[path = "tool_result_images_tests.rs"]
mod tool_result_images_tests;
