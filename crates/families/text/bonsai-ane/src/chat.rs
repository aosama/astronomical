//! Prompt rendering and streaming reply decoding (reasoning, text, and Qwen3.5
//! tool calls) for pure-ANE Ternary-Bonsai-2-2B.

use std::fs;
use std::path::Path;

use bonsai_ane_discovery::BonsaiAneVisionManifest;
use chat_template::ChatTemplate;
use engine_core::model_generation_processor::{
    self, ModelGeneratedTokenTranslation, ModelGenerationOutputError, ModelGenerationProcessor,
};
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationFailureReason, ChatGenerationOutput, ChatMessage,
    ChatModelCapabilities, WorkerEvent,
};
use minijinja::Value;
use serde::Serialize;
use text_generation::{ProcessedImage, TextInferenceRequest};
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::pinned_breakpoints::{PinnedBreakpointInputs, resolve_pinned_prefix_token_offsets};
use crate::reply_reader::BonsaiAneReplyReader;
use crate::tool_calls::{
    DeclaredToolSchemas, build_template_assistant_tool_calls, build_template_tools,
};
use crate::vision::BonsaiAneImagePreprocessor;

const DEFAULT_TEMPERATURE_THOUSANDTHS: u16 = 700;
const DEFAULT_TOP_P_THOUSANDTHS: u16 = 950;
const DEFAULT_TOP_K: u16 = 20;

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

/// Request limits derived from the loaded bundle manifest and worker config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BonsaiAneRequestLimits {
    pub context_window: u32,
    pub max_output_tokens: u32,
}

#[derive(Clone, Serialize)]
pub(crate) struct TemplateMessage {
    pub role: &'static str,
    pub content: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<serde_json::Value>,
}

struct EncodedChatPrompt {
    token_ids: Vec<u32>,
    processed_images: Vec<ProcessedImage>,
    pinned_prefix_token_offsets: Vec<usize>,
}

struct ConvertedChatMessages {
    template_messages: Vec<TemplateMessage>,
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
        let eos_token_ids = read_eos_token_ids(bundle_directory, &tokenizer);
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
        let token_ids = expand_image_pad_tokens(
            encoding.get_ids(),
            &converted.processed_images,
            image_pad_token_id,
        )?;
        let pinned_prefix_token_offsets = resolve_pinned_prefix_token_offsets(
            &PinnedBreakpointInputs {
                chat_template: &self.chat_template,
                tokenizer: &self.tokenizer,
                messages: &converted.template_messages,
                image_counts_per_message: &converted.image_counts_per_message,
                processed_images: &converted.processed_images,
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
    ) -> Result<(), ChatGenerationFailureReason> {
        if command.structured_generation.is_some() {
            return Err(ChatGenerationFailureReason::invalid_request(
                "this Neural Engine model does not support structured generation yet",
            ));
        }
        let requested_output = u32::from(command.settings.max_output_tokens);
        let maximum_output = self.request_limits.max_output_tokens;
        if requested_output > maximum_output {
            return Err(ChatGenerationFailureReason::invalid_request(format!(
                "requested output limit ({requested_output}) exceeds the loaded Neural Engine maximum of {maximum_output} tokens",
            )));
        }
        let total_tokens = prompt_token_count.saturating_add(requested_output as usize);
        if total_tokens > self.request_limits.context_window as usize {
            return Err(ChatGenerationFailureReason::ContextLengthExceeded {
                actual_total_context_tokens: u32::try_from(total_tokens).unwrap_or(u32::MAX),
                maximum_context_tokens: self.request_limits.context_window,
            });
        }
        Ok(())
    }
}

impl ModelGenerationProcessor for BonsaiAneGenerationProcessor {
    type InferenceRequest = TextInferenceRequest;
    type RequestOutput = BonsaiAneReplyReader;

    fn ready_event(&self) -> WorkerEvent {
        let context_window = self.request_limits.context_window;
        let capabilities = ChatModelCapabilities {
            supports_reasoning: true,
            supports_tool_calls: true,
            has_vision: self.vision.is_some(),
            max_input_tokens: context_window.saturating_sub(1),
            max_output_tokens: self.request_limits.max_output_tokens,
            context_window,
            reasoning_efforts: Vec::new(),
            default_reasoning_effort: None,
        };
        WorkerEvent::Ready {
            model_id: self.model_id.clone(),
            capabilities: capabilities.into(),
        }
    }

    fn prepare_chat_generation(
        &self,
        command: &ChatGenerationCommand,
    ) -> Result<
        model_generation_processor::PreparedModelGeneration<
            TextInferenceRequest,
            BonsaiAneReplyReader,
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
        self.validate_request(command, prompt_tokens.len())?;
        let settings = &command.settings;
        let mut inference_request = TextInferenceRequest::new_sampling_with_top_k(
            command.request_id,
            prompt_tokens,
            settings.max_output_tokens,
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
        let reply_reader = BonsaiAneReplyReader::new(enable_thinking, declared_tools);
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
        request_output: &mut BonsaiAneReplyReader,
        generated_token_id: u32,
    ) -> Result<ModelGeneratedTokenTranslation, ModelGenerationOutputError> {
        if self.is_end_of_sequence_token(generated_token_id) {
            return Ok(ModelGeneratedTokenTranslation::from_outputs(Vec::new()));
        }
        let outputs = request_output
            .push_token(&self.tokenizer, generated_token_id)
            .map_err(|failure| ModelGenerationOutputError::Fatal {
                reason: failure.to_string(),
            })?;
        Ok(ModelGeneratedTokenTranslation::from_outputs(outputs))
    }

    fn finish_request_output(
        &self,
        request_output: &mut BonsaiAneReplyReader,
    ) -> Result<Vec<ChatGenerationOutput>, ModelGenerationOutputError> {
        request_output
            .finish_with_tokenizer(&self.tokenizer)
            .map_err(|failure| ModelGenerationOutputError::Fatal {
                reason: failure.to_string(),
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
            ChatMessage::System { content } => template_messages.push(TemplateMessage {
                role: "system",
                content: serde_json::Value::String(content.clone()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            }),
            ChatMessage::User { content, images } => {
                let template_content =
                    build_user_content(content, images, vision, &mut processed_images)?;
                template_messages.push(TemplateMessage {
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
            } => template_messages.push(TemplateMessage {
                role: "assistant",
                content: serde_json::Value::String(content.clone().unwrap_or_default()),
                reasoning_content: reasoning_content.clone(),
                tool_calls: build_template_assistant_tool_calls(tool_calls)?,
            }),
            ChatMessage::Tool { content, .. } => template_messages.push(TemplateMessage {
                role: "tool",
                content: serde_json::Value::String(content.clone()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            }),
        }
        image_counts_per_message.push(processed_images.len() - images_before);
    }
    Ok(ConvertedChatMessages {
        template_messages,
        processed_images,
        image_counts_per_message,
    })
}

fn build_user_content(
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

pub(crate) fn expand_image_pad_tokens(
    encoded_tokens: &[u32],
    processed_images: &[ProcessedImage],
    image_pad_token_id: Option<u32>,
) -> Result<Vec<u32>, ChatGenerationFailureReason> {
    if processed_images.is_empty() {
        return Ok(encoded_tokens.to_vec());
    }
    let Some(pad_token_id) = image_pad_token_id else {
        return Err(ChatGenerationFailureReason::invalid_request(
            "vision image pad token id is missing",
        ));
    };
    let mut expanded = Vec::with_capacity(encoded_tokens.len() + processed_images.len() * 256);
    let mut image_index = 0_usize;
    for &token_id in encoded_tokens {
        if token_id == pad_token_id {
            let Some(image) = processed_images.get(image_index) else {
                return Err(ChatGenerationFailureReason::invalid_request(
                    "prompt emitted more image placeholders than attached images",
                ));
            };
            let count = image.image_token_count_after_spatial_merge;
            expanded.extend(std::iter::repeat_n(pad_token_id, count));
            image_index += 1;
        } else {
            expanded.push(token_id);
        }
    }
    if image_index != processed_images.len() {
        return Err(ChatGenerationFailureReason::invalid_request(
            "chat template did not emit placeholders for every attached image",
        ));
    }
    Ok(expanded)
}

fn read_eos_token_ids(bundle_directory: &Path, tokenizer: &Tokenizer) -> Vec<u32> {
    let mut eos_ids = Vec::new();
    if let Ok(text) = fs::read_to_string(bundle_directory.join("generation_config.json"))
        && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&text)
    {
        collect_json_token_ids(&parsed["eos_token_id"], &mut eos_ids);
    }
    for special in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(token_id) = tokenizer.token_to_id(special)
            && !eos_ids.contains(&token_id)
        {
            eos_ids.push(token_id);
        }
    }
    eos_ids
}

fn collect_json_token_ids(value: &serde_json::Value, destination: &mut Vec<u32>) {
    if let Some(single) = value.as_u64().and_then(|id| u32::try_from(id).ok()) {
        if !destination.contains(&single) {
            destination.push(single);
        }
    } else if let Some(array) = value.as_array() {
        for element in array {
            if let Some(token_id) = element.as_u64().and_then(|id| u32::try_from(id).ok())
                && !destination.contains(&token_id)
            {
                destination.push(token_id);
            }
        }
    }
}

#[cfg(test)]
#[path = "chat_tests.rs"]
mod tests;
