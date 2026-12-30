//! Prompt rendering and streaming reply decoding (reasoning, text, and Qwen3.5
//! tool calls) for pure-ANE Ternary-Bonsai-2-2B.

use std::path::Path;

use chat_protocol::ChatTemplate;
use chat_protocol::{
    ChatRequestLimits, DeclaredToolSchemas, PinnedBreakpointInputs, TagDelimitedReplyReader,
    TemplateChatMessage, build_template_assistant_tool_calls, build_template_tools,
    expand_image_pad_tokens, read_eos_token_ids, ready_chat_worker_event,
    resolve_effective_output_token_budget, resolve_pinned_prefix_token_offsets,
    validate_unstructured_chat_request_limits,
};
use engine_core::model_generation_processor::{
    self, ModelGeneratedTokenTranslation, ModelGenerationOutputError, ModelGenerationProcessor,
};
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationOutput, ChatMessage,
    WorkerEvent,
};
use minijinja::Value;
use model_discovery::families::bonsai_ane::BonsaiAneVisionManifest;
use text_generation::{ProcessedImage, TextInferenceRequest};
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::vision::BonsaiAneImagePreprocessor;

const DEFAULT_TEMPERATURE_THOUSANDTHS: u16 = 700;
const DEFAULT_TOP_P_THOUSANDTHS: u16 = 950;
const DEFAULT_TOP_K: u16 = 20;
const FALLBACK_EOS_SPECIAL_TOKENS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// Request limits derived from the loaded bundle manifest and worker config.
pub type BonsaiAneRequestLimits = ChatRequestLimits;

/// Why the bundle's chat tokenizer or template could not be loaded or applied.
#[derive(Debug, Error)]
pub enum BonsaiAneChatError {
    #[error("failed to read tokenizer from bundle: {0}")]
    TokenizerLoad(String),
    #[error("bundle does not contain a usable chat template")]
    MissingChatTemplate,
    #[error("failed to render chat template: {0}")]
    TemplateRender(String),
    #[error("failed to encode prompt tokens: {0}")]
    Encode(String),
    #[error("failed to decode generated token stream: {0}")]
    Decode(String),
}

struct EncodedChatPrompt {
    token_ids: Vec<u32>,
    processed_images: Vec<ProcessedImage>,
    pinned_prefix_token_offsets: Vec<usize>,
}

struct ConvertedChatMessages {
    template_messages: Vec<TemplateChatMessage>,
    processed_images: Vec<ProcessedImage>,
    image_counts_per_message: Vec<usize>,
}

struct VisionProcessorConfig {
    preprocessor: BonsaiAneImagePreprocessor,
    image_pad_token_id: u32,
}

/// Prepares chat requests and translates streamed reply tokens for Bonsai ANE.
pub struct BonsaiAneGenerationProcessor {
    tokenizer: Tokenizer,
    chat_template: ChatTemplate,
    eos_token_ids: Vec<u32>,
    model_id: String,
    request_limits: BonsaiAneRequestLimits,
    vision: Option<VisionProcessorConfig>,
}

impl BonsaiAneGenerationProcessor {
    /// Loads `tokenizer.json`, `chat_template.jinja`, and EOS token IDs from
    /// `bundle_directory`.
    pub fn for_bundle(
        bundle_directory: &Path,
        model_id: &str,
        request_limits: BonsaiAneRequestLimits,
        vision_manifest: Option<&BonsaiAneVisionManifest>,
    ) -> Result<Self, BonsaiAneChatError> {
        let tokenizer = Tokenizer::from_file(bundle_directory.join("tokenizer.json"))
            .map_err(|failure| BonsaiAneChatError::TokenizerLoad(failure.to_string()))?;
        let chat_template = ChatTemplate::from_model_directory(bundle_directory)
            .ok_or(BonsaiAneChatError::MissingChatTemplate)?;
        let eos_token_ids =
            read_eos_token_ids(bundle_directory, &tokenizer, &FALLBACK_EOS_SPECIAL_TOKENS);
        let vision = vision_manifest.map(|config| VisionProcessorConfig {
            preprocessor: BonsaiAneImagePreprocessor::from_manifest(config),
            image_pad_token_id: config.image_pad_token_id,
        });
        Ok(Self {
            tokenizer,
            chat_template,
            eos_token_ids,
            model_id: model_id.to_owned(),
            request_limits,
            vision,
        })
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    fn render_and_encode(
        &self,
        command: &ChatGenerationCommand,
        enable_thinking: bool,
    ) -> Result<EncodedChatPrompt, ChatGenerationFailureReason> {
        let converted = convert_messages(&command.messages, self.vision.as_ref())?;
        let template_tools = build_template_tools(&command.tools, &command.tool_choice)?;
        let mut variables = vec![
            ("add_generation_prompt".to_owned(), Value::from(true)),
            ("enable_thinking".to_owned(), Value::from(enable_thinking)),
        ];
        if !template_tools.is_empty() {
            variables.push((
                "tools".to_owned(),
                Value::from(minijinja::value::Serde(&template_tools)),
            ));
        }
        let prompt_text = self
            .chat_template
            .render_with_variables(&converted.template_messages, variables)
            .map_err(|failure| {
                ChatGenerationFailureReason::invalid_request(
                    BonsaiAneChatError::TemplateRender(failure).to_string(),
                )
            })?;
        let encoding = self
            .tokenizer
            .encode(prompt_text.as_str(), false)
            .map_err(|failure| {
                ChatGenerationFailureReason::invalid_request(
                    BonsaiAneChatError::Encode(failure.to_string()).to_string(),
                )
            })?;
        let image_pad_token_id = self.vision.as_ref().map(|cfg| cfg.image_pad_token_id);
        let image_token_counts: Vec<usize> = converted
            .processed_images
            .iter()
            .map(|processed_image| processed_image.image_token_count_after_spatial_merge)
            .collect();
        let token_ids =
            expand_image_pad_tokens(encoding.get_ids(), &image_token_counts, image_pad_token_id)?;
        let pinned_prefix_token_offsets = resolve_pinned_prefix_token_offsets(
            &PinnedBreakpointInputs {
                chat_template: &self.chat_template,
                tokenizer: &self.tokenizer,
                messages: &converted.template_messages,
                image_counts_per_message: &converted.image_counts_per_message,
                image_token_counts: &image_token_counts,
                image_pad_token_id,
                template_tools: &template_tools,
                full_prompt_text: &prompt_text,
                full_token_ids: &token_ids,
            },
            &command.settings.pinned_prefix_breakpoints,
        );
        Ok(EncodedChatPrompt {
            token_ids,
            processed_images: converted.processed_images,
            pinned_prefix_token_offsets,
        })
    }

    fn validate_request(
        &self,
        command: &ChatGenerationCommand,
        prompt_token_count: usize,
    ) -> Result<u16, ChatGenerationFailureReason> {
        validate_unstructured_chat_request_limits(
            self.request_limits,
            command,
            "Neural Engine model",
        )?;
        resolve_effective_output_token_budget(
            self.request_limits,
            prompt_token_count,
            command.settings.max_output_tokens,
        )
    }
}

impl ModelGenerationProcessor for BonsaiAneGenerationProcessor {
    type InferenceRequest = TextInferenceRequest;
    type RequestOutput = TagDelimitedReplyReader;

    fn ready_event(&self) -> WorkerEvent {
        ready_chat_worker_event(
            &self.model_id,
            self.request_limits,
            true,
            true,
            self.vision.is_some(),
        )
    }

    fn prepare_chat_generation(
        &self,
        command: &ChatGenerationCommand,
    ) -> Result<
        model_generation_processor::PreparedModelGeneration<
            TextInferenceRequest,
            TagDelimitedReplyReader,
        >,
        ChatGenerationFailureReason,
    > {
        let enable_thinking = command.settings.thinking_budget != Some(0);
        let declared_tools = DeclaredToolSchemas::from_definitions(&command.tools)?;
        let EncodedChatPrompt {
            token_ids: prompt_tokens,
            processed_images,
            pinned_prefix_token_offsets,
        } = self.render_and_encode(command, enable_thinking)?;
        let effective_max_output_tokens = self.validate_request(command, prompt_tokens.len())?;
        let settings = &command.settings;
        let mut inference_request = TextInferenceRequest::new_sampling_with_top_k(
            command.request_id,
            prompt_tokens,
            effective_max_output_tokens,
            settings
                .temperature_thousandths
                .unwrap_or(DEFAULT_TEMPERATURE_THOUSANDTHS),
            DEFAULT_TOP_K,
            settings
                .top_p_thousandths
                .unwrap_or(DEFAULT_TOP_P_THOUSANDTHS),
            settings.seed,
        );
        if !pinned_prefix_token_offsets.is_empty() {
            inference_request =
                inference_request.with_pinned_prefix_token_offsets(pinned_prefix_token_offsets);
        }
        if !processed_images.is_empty()
            && let Some(vision) = &self.vision
        {
            inference_request = inference_request
                .with_processed_visual_images(processed_images)
                .with_image_pad_token_id(vision.image_pad_token_id);
        }
        // When thinking is enabled, `chat_template.jinja` appends `<think>\n`
        // to the prompt itself, so generated tokens begin inside Reasoning.
        let reply_reader = TagDelimitedReplyReader::new(enable_thinking, declared_tools);
        Ok(model_generation_processor::PreparedModelGeneration::new(
            inference_request,
            reply_reader,
        ))
    }

    fn is_end_of_sequence_token(&self, generated_token_id: u32) -> bool {
        self.eos_token_ids.contains(&generated_token_id)
    }

    fn translate_generated_token(
        &self,
        request_output: &mut TagDelimitedReplyReader,
        generated_token_id: u32,
    ) -> Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError> {
        if self.is_end_of_sequence_token(generated_token_id) {
            return Ok(ModelGeneratedTokenTranslation::from_outputs(Vec::new()));
        }
        let outputs = request_output
            .push_token(&self.tokenizer, generated_token_id)
            .map_err(|failure| ModelGenerationOutputError::Fatal {
                reason: BonsaiAneChatError::Decode(failure).to_string(),
            })?;
        Ok(ModelGeneratedTokenTranslation::from_outputs(outputs))
    }

    fn finish_request_output(
        &self,
        request_output: &mut TagDelimitedReplyReader,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        request_output
            .finish_with_tokenizer(&self.tokenizer)
            .map_err(|failure| ModelGenerationOutputError::Fatal {
                reason: BonsaiAneChatError::Decode(failure).to_string(),
            })
    }
}

fn convert_messages(
    messages: &[ChatMessage],
    vision: Option<&VisionProcessorConfig>,
) -> Result<ConvertedChatMessages, ChatGenerationFailureReason> {
    let mut template_messages = Vec::with_capacity(messages.len());
    let mut processed_images = Vec::new();
    let mut image_counts_per_message = Vec::with_capacity(messages.len());
    for message in messages {
        let images_before = processed_images.len();
        match message {
            ChatMessage::System { content } => template_messages.push(TemplateChatMessage {
                role: "system",
                content: serde_json::Value::String(content.clone()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            }),
            ChatMessage::User { content, images } => {
                let template_content =
                    build_multimodal_content(content, images, vision, &mut processed_images)?;
                template_messages.push(TemplateChatMessage {
                    role: "user",
                    content: template_content,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                });
            }
            ChatMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => template_messages.push(TemplateChatMessage {
                role: "assistant",
                content: serde_json::Value::String(content.clone().unwrap_or_default()),
                reasoning_content: reasoning_content.clone(),
                tool_calls: build_template_assistant_tool_calls(tool_calls)?,
            }),
            ChatMessage::Tool {
                content, images, ..
            } => {
                let template_content =
                    build_multimodal_content(content, images, vision, &mut processed_images)?;
                template_messages.push(TemplateChatMessage {
                    role: "tool",
                    content: template_content,
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                });
            }
        }
        image_counts_per_message.push(processed_images.len() - images_before);
    }
    Ok(ConvertedChatMessages {
        template_messages,
        processed_images,
        image_counts_per_message,
    })
}

fn build_multimodal_content(
    content: &str,
    images: &[ipc_protocol::ChatImageInput],
    vision: Option<&VisionProcessorConfig>,
    processed_images: &mut Vec<ProcessedImage>,
) -> Result<serde_json::Value, ChatGenerationFailureReason> {
    if images.is_empty() {
        return Ok(serde_json::Value::String(content.to_owned()));
    }
    let Some(vision_config) = vision else {
        return Err(ChatGenerationFailureReason::invalid_request(
            "this pure Neural Engine bundle does not include a vision tower",
        ));
    };
    let mut parts = Vec::with_capacity(images.len() + 1);
    for image_input in images {
        let processed = vision_config
            .preprocessor
            .preprocess_bytes(&image_input.decoded_bytes)
            .map_err(|failure| {
                ChatGenerationFailureReason::invalid_request(format!(
                    "failed to preprocess attached image: {failure}"
                ))
            })?;
        processed_images.push(processed);
        parts.push(serde_json::json!({ "type": "image" }));
    }
    if !content.is_empty() {
        parts.push(serde_json::json!({ "type": "text", "text": content }));
    }
    Ok(serde_json::Value::Array(parts))
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
