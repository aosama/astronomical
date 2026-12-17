//! Prepares a chat request for Inkling 2 and translates its reply.

use engine_core::model_generation_processor::{
    ModelGeneratedTokenTranslation, ModelGenerationOutputError, ModelGenerationProcessor,
    PreparedModelGeneration,
};
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationOutput, ChatMessage,
    ChatModelCapabilities, WorkerEvent,
};
use model_primitives::PerformanceAttribution;
use text_generation::{ProcessedImage, TextInferenceRequest};

use inkling2_discovery::INKLING2_CAPABILITIES;

use super::chat_format::{Inkling2ChatFormat, Inkling2ChatFormatError};
use super::conversation::TemplateConversation;
use super::picture_prompt::PicturePrompt;
use super::reply_reader::Inkling2ReplyReader;
use crate::vision::PictureTiling;

/// The sampling this family is published with, used when a request names
/// neither: temperature 1 and no nucleus cut.
const DEFAULT_TEMPERATURE_THOUSANDTHS: u16 = 1_000;
const DEFAULT_TOP_P_THOUSANDTHS: u16 = 1_000;
const NEUTRAL_REPETITION_PENALTY_THOUSANDTHS: u16 = 1_000;

/// A request ready for the engine with the state its reply is read into,
/// or why the request was refused.
type PreparedInkling2Generation = Result<
    PreparedModelGeneration<TextInferenceRequest, Inkling2ReplyReader>,
    ChatGenerationFailureReason,
>;

/// What one reply token adds to the reply, or why the reply cannot go on.
type TranslatedReplyToken = Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError>;

/// What the loaded pack allows a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inkling2RequestLimits {
    pub context_window: u32,
    pub max_output_tokens: u32,
}

pub struct Inkling2GenerationProcessor {
    chat_format: Inkling2ChatFormat,
    model_id: String,
    request_limits: Inkling2RequestLimits,
    performance_attribution_enabled: bool,
    /// How a request's pictures are read, when the pack has a vision tower.
    /// `None` refuses pictures.
    picture_prompt: Option<PicturePrompt>,
}

/// A prompt as token ids, with the pictures its image tokens stand for.
struct PreparedPrompt {
    token_ids: Vec<u32>,
    processed_images: Vec<ProcessedImage>,
}

impl Inkling2GenerationProcessor {
    /// Reads the chat format from the pack's folder.
    pub fn for_pack(
        model_directory: &std::path::Path,
        model_id: &str,
        request_limits: Inkling2RequestLimits,
        performance_attribution_enabled: bool,
    ) -> Result<Self, Inkling2ChatFormatError> {
        Ok(Self::with_chat_format(
            Inkling2ChatFormat::read(model_directory)?,
            model_id,
            request_limits,
            performance_attribution_enabled,
        ))
    }

    pub(crate) fn with_chat_format(
        chat_format: Inkling2ChatFormat,
        model_id: &str,
        request_limits: Inkling2RequestLimits,
        performance_attribution_enabled: bool,
    ) -> Self {
        Self {
            chat_format,
            model_id: model_id.to_owned(),
            request_limits,
            performance_attribution_enabled,
            picture_prompt: None,
        }
    }

    /// Reads pictures for a pack with a vision tower cut by `tiling`. The
    /// image token is the tokenizer's placeholder, which a pack that names
    /// an image token id must agree with.
    ///
    /// # Errors
    ///
    /// Fails when the tokenizer has no image placeholder, or has it at
    /// another id than the pack names.
    pub fn with_pictures(
        mut self,
        tiling: PictureTiling,
        stated_image_token_id: Option<u32>,
    ) -> Result<Self, Inkling2ChatFormatError> {
        let image_token_id = self.chat_format.image_token_id(stated_image_token_id)?;
        self.picture_prompt = Some(PicturePrompt::new(tiling, image_token_id));
        Ok(self)
    }

    /// The tokens that end a reply.
    #[must_use]
    pub fn end_of_sequence_token_ids(&self) -> [u32; 2] {
        let control_token_ids = self.chat_format.control_token_ids();
        [
            control_token_ids.end_of_sampling,
            control_token_ids.end_of_text,
        ]
    }

    /// The token that closes a reasoning message.
    #[must_use]
    pub fn end_of_message_token_id(&self) -> u32 {
        self.chat_format.control_token_ids().end_of_message
    }

    /// Each request gets its own record when the worker was started with
    /// performance attribution, and an inert one otherwise.
    fn request_performance_attribution(&self) -> PerformanceAttribution {
        match self.performance_attribution_enabled {
            true => PerformanceAttribution::enabled(),
            false => PerformanceAttribution::disabled(),
        }
    }

    fn check_request_shape(
        &self,
        chat_generation_command: &ChatGenerationCommand,
    ) -> Result<(), ChatGenerationFailureReason> {
        let requested_output_tokens = u32::from(chat_generation_command.settings.max_output_tokens);
        if requested_output_tokens > self.request_limits.max_output_tokens {
            return Err(ChatGenerationFailureReason::invalid_request(format!(
                "requested output limit exceeds the loaded model maximum of {} tokens",
                self.request_limits.max_output_tokens
            )));
        }
        if chat_generation_command.structured_generation.is_some() {
            return Err(ChatGenerationFailureReason::invalid_request(
                "this model does not support structured generation yet",
            ));
        }
        Ok(())
    }

    fn prepared_prompt(
        &self,
        chat_generation_command: &ChatGenerationCommand,
    ) -> Result<PreparedPrompt, ChatGenerationFailureReason> {
        let conversation = TemplateConversation::of(chat_generation_command)
            .map_err(|refusal| ChatGenerationFailureReason::invalid_request(refusal.to_string()))?;
        let rendered_prompt = self
            .chat_format
            .rendered_prompt(&conversation.messages, conversation.variables)
            .map_err(|failure| ChatGenerationFailureReason::invalid_request(failure.to_string()))?;
        let (expanded_prompt, processed_images) =
            self.with_pictures_read(chat_generation_command, rendered_prompt)?;
        let token_ids = self
            .chat_format
            .prompt_token_ids(&expanded_prompt)
            .map_err(|failure| ChatGenerationFailureReason::invalid_request(failure.to_string()))?;
        self.check_context_window(token_ids.len(), chat_generation_command)?;
        Ok(PreparedPrompt {
            token_ids,
            processed_images,
        })
    }

    /// The prompt with its image placeholders expanded and its pictures
    /// read, or the prompt as it is when the request has no pictures.
    fn with_pictures_read(
        &self,
        chat_generation_command: &ChatGenerationCommand,
        rendered_prompt: String,
    ) -> Result<(String, Vec<ProcessedImage>), ChatGenerationFailureReason> {
        if !has_pictures(chat_generation_command) {
            return Ok((rendered_prompt, Vec::new()));
        }
        let picture_prompt = self.picture_prompt.as_ref().ok_or_else(|| {
            ChatGenerationFailureReason::invalid_request("this model does not accept images")
        })?;
        let prepared = picture_prompt
            .prepared(chat_generation_command, &rendered_prompt)
            .map_err(|refusal| ChatGenerationFailureReason::invalid_request(refusal.to_string()))?;
        Ok((prepared.expanded_prompt, prepared.processed_images))
    }

    fn check_context_window(
        &self,
        prompt_token_count: usize,
        chat_generation_command: &ChatGenerationCommand,
    ) -> Result<(), ChatGenerationFailureReason> {
        let total_context_tokens = prompt_token_count.saturating_add(usize::from(
            chat_generation_command.settings.max_output_tokens,
        ));
        if total_context_tokens > self.request_limits.context_window as usize {
            return Err(ChatGenerationFailureReason::ContextLengthExceeded {
                actual_total_context_tokens: u32::try_from(total_context_tokens)
                    .unwrap_or(u32::MAX),
                maximum_context_tokens: self.request_limits.context_window,
            });
        }
        Ok(())
    }

    /// The request with its pictures and the id their tokens have.
    fn with_pictures_attached(
        &self,
        inference_request: TextInferenceRequest,
        processed_images: Vec<ProcessedImage>,
    ) -> TextInferenceRequest {
        match &self.picture_prompt {
            Some(picture_prompt) if !processed_images.is_empty() => inference_request
                .with_processed_visual_images(processed_images)
                .with_image_pad_token_id(picture_prompt.image_token_id),
            _ => inference_request,
        }
    }
}

fn has_pictures(chat_generation_command: &ChatGenerationCommand) -> bool {
    for chat_message in &chat_generation_command.messages {
        if let ChatMessage::User { images, .. } = chat_message
            && !images.is_empty()
        {
            return true;
        }
    }
    false
}

impl ModelGenerationProcessor for Inkling2GenerationProcessor {
    type InferenceRequest = TextInferenceRequest;
    type RequestOutput = Inkling2ReplyReader;

    fn ready_event(&self) -> WorkerEvent {
        WorkerEvent::Ready {
            model_id: self.model_id.clone(),
            capabilities: ChatModelCapabilities {
                supports_reasoning: INKLING2_CAPABILITIES.reasoning,
                supports_tool_calls: INKLING2_CAPABILITIES.tool_calls,
                has_vision: INKLING2_CAPABILITIES.images && self.picture_prompt.is_some(),
                max_input_tokens: self.request_limits.context_window.saturating_sub(1),
                max_output_tokens: self.request_limits.max_output_tokens,
                context_window: self.request_limits.context_window,
                reasoning_efforts: Vec::new(),
                default_reasoning_effort: None,
            }
            .into(),
        }
    }

    fn prepare_chat_generation(
        &self,
        chat_generation_command: &ChatGenerationCommand,
    ) -> PreparedInkling2Generation {
        self.check_request_shape(chat_generation_command)?;
        let prepared_prompt = self.prepared_prompt(chat_generation_command)?;
        let settings = &chat_generation_command.settings;
        // The model opens and closes its own reasoning message, so the reply
        // does not start inside one and the loop enforces no thinking
        // budget; the prompt's effort level is what a budget of zero changes.
        let inference_request = TextInferenceRequest::new_sampling(
            chat_generation_command.request_id,
            prepared_prompt.token_ids,
            settings.max_output_tokens,
            settings
                .temperature_thousandths
                .unwrap_or(DEFAULT_TEMPERATURE_THOUSANDTHS),
            settings
                .top_p_thousandths
                .unwrap_or(DEFAULT_TOP_P_THOUSANDTHS),
            settings.seed,
        )
        .with_thinking_configuration(false, None, Vec::new(), Vec::new())
        .with_repetition_penalty_thousandths(
            settings
                .repetition_penalty_thousandths
                .unwrap_or(NEUTRAL_REPETITION_PENALTY_THOUSANDTHS),
        )
        .with_performance_attribution(self.request_performance_attribution());
        let inference_request =
            self.with_pictures_attached(inference_request, prepared_prompt.processed_images);
        Ok(PreparedModelGeneration::new(
            inference_request,
            Inkling2ReplyReader::default(),
        ))
    }

    fn is_end_of_sequence_token(&self, generated_token_id: u32) -> bool {
        self.end_of_sequence_token_ids()
            .contains(&generated_token_id)
    }

    fn translate_generated_token(
        &self,
        request_output: &mut Self::RequestOutput,
        generated_token_id: u32,
    ) -> TranslatedReplyToken {
        request_output
            .push_token(&self.chat_format, generated_token_id)
            .map(ModelGeneratedTokenTranslation::from_outputs)
            .map_err(undecodable_reply)
    }

    fn finish_request_output(
        &self,
        request_output: &mut Self::RequestOutput,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        request_output
            .finish(&self.chat_format)
            .map_err(undecodable_reply)
    }
}

/// A token the tokenizer cannot decode means the engine produced an id
/// outside the vocabulary, which no later request can be trusted after.
fn undecodable_reply(tokenizer_failure: Inkling2ChatFormatError) -> ModelGenerationOutputError {
    ModelGenerationOutputError::Fatal {
        reason: tokenizer_failure.to_string(),
    }
}

#[cfg(test)]
#[path = "processor_tests.rs"]
mod processor_tests;
