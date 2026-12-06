//! Prompt rendering and streaming reply decoding for pure-ANE Ternary-Bonsai.

use std::fs;
use std::path::Path;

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
use text_generation::TextInferenceRequest;
use thiserror::Error;
use tokenizers::Tokenizer;

const DEFAULT_TEMPERATURE_THOUSANDTHS: u16 = 700;
const DEFAULT_TOP_P_THOUSANDTHS: u16 = 950;
const DEFAULT_TOP_K: u16 = 20;
const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";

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

#[derive(Serialize)]
struct TemplateMessage {
    role: &'static str,
    content: String,
}

/// Prepares chat requests and translates streamed reply tokens for Bonsai ANE.
pub struct BonsaiAneGenerationProcessor {
    tokenizer: Tokenizer,
    chat_template: ChatTemplate,
    eos_token_ids: Vec<u32>,
    model_id: String,
    request_limits: BonsaiAneRequestLimits,
}

/// Incremental UTF-8 safe decoder that separates optional `<think>...</think>`
/// reasoning spans from visible assistant text.
#[derive(Default)]
pub struct BonsaiAneReplyReader {
    generated_token_ids: Vec<u32>,
    emitted_byte_offset: usize,
    inside_reasoning: bool,
    pending_tag_buffer: String,
}

impl BonsaiAneGenerationProcessor {
    /// Loads `tokenizer.json`, `chat_template.jinja`, and EOS token IDs from
    /// `bundle_directory`.
    pub fn for_bundle(
        bundle_directory: &Path,
        model_id: &str,
        request_limits: BonsaiAneRequestLimits,
    ) -> Result<Self, BonsaiAneChatError> {
        let tokenizer = Tokenizer::from_file(bundle_directory.join("tokenizer.json"))
            .map_err(|failure| BonsaiAneChatError::TokenizerLoad(failure.to_string()))?;
        let chat_template = ChatTemplate::from_model_directory(bundle_directory)
            .ok_or(BonsaiAneChatError::MissingChatTemplate)?;
        let eos_token_ids = read_eos_token_ids(bundle_directory, &tokenizer);
        Ok(Self {
            tokenizer,
            chat_template,
            eos_token_ids,
            model_id: model_id.to_owned(),
            request_limits,
        })
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    fn render_and_encode(
        &self,
        command: &ChatGenerationCommand,
    ) -> Result<Vec<u32>, ChatGenerationFailureReason> {
        let messages = convert_messages(&command.messages)?;
        let enable_thinking = command.settings.thinking_budget != Some(0);
        let variables = vec![
            ("add_generation_prompt".to_owned(), Value::from(true)),
            ("enable_thinking".to_owned(), Value::from(enable_thinking)),
        ];
        let prompt_text = self
            .chat_template
            .render_with_variables(&messages, variables)
            .map_err(|failure| {
                ChatGenerationFailureReason::invalid_request(
                    BonsaiAneChatError::TemplateRender(failure).to_string(),
                )
            })?;
        let encoding = self
            .tokenizer
            .encode(prompt_text, false)
            .map_err(|failure| {
                ChatGenerationFailureReason::invalid_request(
                    BonsaiAneChatError::Encode(failure.to_string()).to_string(),
                )
            })?;
        Ok(encoding.get_ids().to_vec())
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
            supports_tool_calls: false,
            has_vision: false,
            max_input_tokens: context_window.saturating_sub(1),
            max_output_tokens: self.request_limits.max_output_tokens,
            context_window,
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
        let prompt_tokens = self.render_and_encode(command)?;
        self.validate_request(command, prompt_tokens.len())?;
        let settings = &command.settings;
        let inference_request = TextInferenceRequest::new_sampling_with_top_k(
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
        Ok(model_generation_processor::PreparedModelGeneration::new(
            inference_request,
            BonsaiAneReplyReader::default(),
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
        Ok(request_output.finish())
    }
}

impl BonsaiAneReplyReader {
    fn push_token(
        &mut self,
        tokenizer: &Tokenizer,
        token_id: u32,
    ) -> Result<Vec<ChatGenerationOutput>, BonsaiAneChatError> {
        self.generated_token_ids.push(token_id);
        let decoded = tokenizer
            .decode(&self.generated_token_ids, false)
            .map_err(|failure| BonsaiAneChatError::Decode(failure.to_string()))?;
        if decoded.len() <= self.emitted_byte_offset || decoded.ends_with('\u{FFFD}') {
            return Ok(Vec::new());
        }
        let delta = &decoded[self.emitted_byte_offset..];
        self.emitted_byte_offset = decoded.len();
        self.pending_tag_buffer.push_str(delta);
        Ok(self.drain_complete_outputs(false))
    }

    fn finish(&mut self) -> Vec<ChatGenerationOutput> {
        self.drain_complete_outputs(true)
    }

    fn drain_complete_outputs(&mut self, flush_all: bool) -> Vec<ChatGenerationOutput> {
        let mut outputs = Vec::new();
        loop {
            let active_tag = if self.inside_reasoning {
                THINK_CLOSE_TAG
            } else {
                THINK_OPEN_TAG
            };
            if let Some(tag_offset) = self.pending_tag_buffer.find(active_tag) {
                let prefix = self.pending_tag_buffer[..tag_offset].to_owned();
                self.pending_tag_buffer
                    .drain(..tag_offset + active_tag.len());
                push_segment(&mut outputs, self.inside_reasoning, prefix);
                self.inside_reasoning = !self.inside_reasoning;
                continue;
            }
            let keep_tail = if flush_all {
                0
            } else {
                longest_tag_prefix_suffix(&self.pending_tag_buffer, active_tag)
            };
            let emit_length = self.pending_tag_buffer.len() - keep_tail;
            if emit_length > 0 {
                let text = self.pending_tag_buffer[..emit_length].to_owned();
                self.pending_tag_buffer.drain(..emit_length);
                push_segment(&mut outputs, self.inside_reasoning, text);
            }
            break;
        }
        outputs
    }
}

fn push_segment(outputs: &mut Vec<ChatGenerationOutput>, is_reasoning: bool, text: String) {
    if text.is_empty() {
        return;
    }
    if is_reasoning {
        outputs.push(ChatGenerationOutput::Reasoning { text });
    } else {
        outputs.push(ChatGenerationOutput::Text { text });
    }
}

fn longest_tag_prefix_suffix(buffer: &str, tag: &str) -> usize {
    let max_check = buffer.len().min(tag.len().saturating_sub(1));
    for suffix_len in (1..=max_check).rev() {
        if buffer.is_char_boundary(buffer.len() - suffix_len)
            && buffer.ends_with(&tag[..suffix_len])
        {
            return suffix_len;
        }
    }
    0
}

fn convert_messages(
    messages: &[ChatMessage],
) -> Result<Vec<TemplateMessage>, ChatGenerationFailureReason> {
    let mut converted = Vec::with_capacity(messages.len());
    for message in messages {
        match message {
            ChatMessage::System { content } => converted.push(TemplateMessage {
                role: "system",
                content: content.clone(),
            }),
            ChatMessage::User { content, images } => {
                if !images.is_empty() {
                    return Err(ChatGenerationFailureReason::invalid_request(
                        "this pure Neural Engine model does not accept images",
                    ));
                }
                converted.push(TemplateMessage {
                    role: "user",
                    content: content.clone(),
                });
            }
            ChatMessage::Assistant { content, .. } => converted.push(TemplateMessage {
                role: "assistant",
                content: content.clone().unwrap_or_default(),
            }),
            ChatMessage::Tool { .. } => {
                return Err(ChatGenerationFailureReason::invalid_request(
                    "this pure Neural Engine model does not support tool messages yet",
                ));
            }
        }
    }
    Ok(converted)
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
