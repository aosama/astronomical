//! The pictures of one request: read on the CPU, and the prompt's image
//! placeholders expanded to one image token per region they become.
//!
//! The template writes one placeholder per picture part of a message; the
//! tower gives one row per region of the picture. The placeholder is
//! therefore repeated once per region before the prompt is tokenized, as
//! the reference's processor does, and the pictures are read in the order
//! the conversation holds them, which is the order of the placeholders.

use ipc_protocol::{ChatGenerationCommand, ChatMessage};
use text_generation::ProcessedImage;

use super::chat_format::IMAGE_PLACEHOLDER;
use crate::vision::{Inkling2ImageProcessor, Inkling2PictureRefusal, PictureTiling};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub(crate) enum PicturePromptRefusal {
    #[error("{0}")]
    Picture(#[from] Inkling2PictureRefusal),
    #[error("the prompt has {placeholder_count} image placeholders for {picture_count} pictures")]
    PlaceholderCount {
        placeholder_count: usize,
        picture_count: usize,
    },
}

/// A request's pictures, ready for the tower, and its prompt with the
/// placeholders expanded.
pub(crate) struct PreparedPictures {
    pub(crate) expanded_prompt: String,
    pub(crate) processed_images: Vec<ProcessedImage>,
}

/// What one pack with a vision tower needs to read a request's pictures.
pub(crate) struct PicturePrompt {
    image_processor: Inkling2ImageProcessor,
    pub(crate) image_token_id: u32,
}

impl PicturePrompt {
    pub(crate) fn new(tiling: PictureTiling, image_token_id: u32) -> Self {
        Self {
            image_processor: Inkling2ImageProcessor::new(tiling),
            image_token_id,
        }
    }

    pub(crate) fn prepared(
        &self,
        chat_generation_command: &ChatGenerationCommand,
        rendered_prompt: &str,
    ) -> Result<PreparedPictures, PicturePromptRefusal> {
        let mut processed_images = Vec::new();
        for chat_message in &chat_generation_command.messages {
            if let ChatMessage::User { images, .. } = chat_message {
                for image in images {
                    processed_images.push(
                        self.image_processor
                            .process_image_bytes(&image.decoded_bytes)?,
                    );
                }
            }
        }
        let expanded_prompt = expanded(rendered_prompt, &processed_images)?;
        Ok(PreparedPictures {
            expanded_prompt,
            processed_images,
        })
    }
}

/// Each placeholder repeated once per region of its picture.
fn expanded(
    rendered_prompt: &str,
    processed_images: &[ProcessedImage],
) -> Result<String, PicturePromptRefusal> {
    let placeholder_count = rendered_prompt.matches(IMAGE_PLACEHOLDER).count();
    if placeholder_count != processed_images.len() {
        return Err(PicturePromptRefusal::PlaceholderCount {
            placeholder_count,
            picture_count: processed_images.len(),
        });
    }
    let mut expanded_prompt = String::with_capacity(rendered_prompt.len());
    let mut prompt_parts = rendered_prompt.split(IMAGE_PLACEHOLDER);
    if let Some(leading_part) = prompt_parts.next() {
        expanded_prompt.push_str(leading_part);
    }
    for (processed_image, following_part) in processed_images.iter().zip(prompt_parts) {
        expanded_prompt.push_str(
            &IMAGE_PLACEHOLDER.repeat(processed_image.image_token_count_after_spatial_merge),
        );
        expanded_prompt.push_str(following_part);
    }
    Ok(expanded_prompt)
}

#[cfg(test)]
#[path = "picture_prompt_tests.rs"]
mod picture_prompt_tests;
