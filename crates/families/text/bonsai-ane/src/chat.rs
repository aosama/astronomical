//! Prompt rendering and streaming reply decoding (reasoning, text, and Qwen3.5
//! tool calls) for pure-ANE Ternary-Bonsai-2-2B.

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

use crate::tool_calls::{
    DeclaredToolSchemas, build_template_assistant_tool_calls, build_template_tools,
    parse_tool_call_body,
};

const DEFAULT_TEMPERATURE_THOUSANDTHS: u16 = 700;
const DEFAULT_TOP_P_THOUSANDTHS: u16 = 950;
const DEFAULT_TOP_K: u16 = 20;
const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
const TOOL_CALL_OPEN_TAG: &str = "<tool_call>";
const TOOL_CALL_CLOSE_TAG: &str = "</tool_call>";
const BARE_FUNCTION_OPEN_TAG: &str = "<function=";
const BARE_FUNCTION_CLOSE_TAG: &str = "</function>";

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
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<serde_json::Value>,
}

/// Prepares chat requests and translates streamed reply tokens for Bonsai ANE.
pub struct BonsaiAneGenerationProcessor {
    tokenizer: Tokenizer,
    chat_template: ChatTemplate,
    eos_token_ids: Vec<u32>,
    model_id: String,
    request_limits: BonsaiAneRequestLimits,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ReplyChannel {
    #[default]
    Text,
    Reasoning,
    ToolCall {
        end_marker: &'static str,
        include_open_prefix: bool,
    },
}

/// Incremental UTF-8 safe decoder that separates `<think>...</think>` reasoning
/// spans, `<tool_call>...</tool_call>` function calls, and visible assistant text.
#[derive(Default)]
pub struct BonsaiAneReplyReader {
    generated_token_ids: Vec<u32>,
    emitted_byte_offset: usize,
    channel: ReplyChannel,
    pending_tag_buffer: String,
    declared_tools: DeclaredToolSchemas,
    next_tool_call_index: u16,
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
        enable_thinking: bool,
    ) -> Result<Vec<u32>, ChatGenerationFailureReason> {
        let messages = convert_messages(&command.messages)?;
        let template_tools = build_template_tools(&command.tools, &command.tool_choice)?;
        let mut variables = vec![
            ("add_generation_prompt".to_owned(), Value::from(true)),
            ("enable_thinking".to_owned(), Value::from(enable_thinking)),
        ];
        if !template_tools.is_empty() {
            variables.push((
                "tools".to_owned(),
                Value::from(minijinja::value::Serde(template_tools)),
            ));
        }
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
            supports_tool_calls: true,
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
        let enable_thinking = command.settings.thinking_budget != Some(0);
        let declared_tools = DeclaredToolSchemas::from_definitions(&command.tools)?;
        let prompt_tokens = self.render_and_encode(command, enable_thinking)?;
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
        Ok(request_output.finish())
    }
}

impl BonsaiAneReplyReader {
    pub(crate) fn new(starts_in_reasoning: bool, declared_tools: DeclaredToolSchemas) -> Self {
        Self {
            channel: if starts_in_reasoning {
                ReplyChannel::Reasoning
            } else {
                ReplyChannel::Text
            },
            declared_tools,
            ..Self::default()
        }
    }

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
        while self.step_channel(flush_all, &mut outputs) {}
        outputs
    }

    fn step_channel(&mut self, flush_all: bool, outputs: &mut Vec<ChatGenerationOutput>) -> bool {
        match self.channel {
            ReplyChannel::Text => self.step_text_channel(flush_all, outputs),
            ReplyChannel::Reasoning => self.step_reasoning_channel(flush_all, outputs),
            ReplyChannel::ToolCall {
                end_marker,
                include_open_prefix,
            } => self.step_tool_call_channel(end_marker, include_open_prefix, flush_all, outputs),
        }
    }

    fn step_text_channel(
        &mut self,
        flush_all: bool,
        outputs: &mut Vec<ChatGenerationOutput>,
    ) -> bool {
        let markers: &[&str] = if self.declared_tools.is_empty() {
            &[THINK_OPEN_TAG]
        } else {
            &[THINK_OPEN_TAG, TOOL_CALL_OPEN_TAG, BARE_FUNCTION_OPEN_TAG]
        };
        if let Some((offset, marker)) = earliest_marker(&self.pending_tag_buffer, markers) {
            let prefix = self.pending_tag_buffer[..offset].to_owned();
            let drain_end = if marker == BARE_FUNCTION_OPEN_TAG {
                offset
            } else {
                offset + marker.len()
            };
            self.pending_tag_buffer.drain(..drain_end);
            push_segment(outputs, false, prefix);
            self.channel = channel_for_open_marker(marker);
            return true;
        }
        self.emit_safe_prefix(markers, false, flush_all, outputs);
        false
    }

    fn step_reasoning_channel(
        &mut self,
        flush_all: bool,
        outputs: &mut Vec<ChatGenerationOutput>,
    ) -> bool {
        let markers: &[&str] = if self.declared_tools.is_empty() {
            &[THINK_CLOSE_TAG]
        } else {
            &[THINK_CLOSE_TAG, TOOL_CALL_OPEN_TAG, BARE_FUNCTION_OPEN_TAG]
        };
        if let Some((offset, marker)) = earliest_marker(&self.pending_tag_buffer, markers) {
            let prefix = self.pending_tag_buffer[..offset].to_owned();
            let drain_end = if marker == BARE_FUNCTION_OPEN_TAG {
                offset
            } else {
                offset + marker.len()
            };
            self.pending_tag_buffer.drain(..drain_end);
            push_segment(outputs, true, prefix);
            self.channel = if marker == THINK_CLOSE_TAG {
                ReplyChannel::Text
            } else {
                channel_for_open_marker(marker)
            };
            return true;
        }
        self.emit_safe_prefix(markers, true, flush_all, outputs);
        false
    }

    fn step_tool_call_channel(
        &mut self,
        end_marker: &'static str,
        include_open_prefix: bool,
        flush_all: bool,
        outputs: &mut Vec<ChatGenerationOutput>,
    ) -> bool {
        if let Some(close_offset) = self.pending_tag_buffer.find(end_marker) {
            let body_end = if include_open_prefix {
                close_offset + end_marker.len()
            } else {
                close_offset
            };
            let raw_body = self.pending_tag_buffer[..body_end].to_owned();
            self.pending_tag_buffer
                .drain(..close_offset + end_marker.len());
            self.emit_parsed_or_fallback(&raw_body, outputs);
            self.channel = ReplyChannel::Text;
            return true;
        }
        if flush_all && !self.pending_tag_buffer.is_empty() {
            let leftover = std::mem::take(&mut self.pending_tag_buffer);
            self.emit_parsed_or_fallback(&leftover, outputs);
            self.channel = ReplyChannel::Text;
        }
        false
    }

    fn emit_parsed_or_fallback(&mut self, raw_body: &str, outputs: &mut Vec<ChatGenerationOutput>) {
        if let Some(tool_call) =
            parse_tool_call_body(raw_body, self.next_tool_call_index, &self.declared_tools)
        {
            self.next_tool_call_index = self.next_tool_call_index.saturating_add(1);
            outputs.push(tool_call);
        } else {
            push_segment(outputs, false, raw_body.to_owned());
        }
    }

    fn emit_safe_prefix(
        &mut self,
        markers: &[&str],
        is_reasoning: bool,
        flush_all: bool,
        outputs: &mut Vec<ChatGenerationOutput>,
    ) {
        let keep_tail = if flush_all {
            0
        } else {
            longest_partial_marker_suffix(&self.pending_tag_buffer, markers)
        };
        let emit_length = self.pending_tag_buffer.len() - keep_tail;
        if emit_length > 0 {
            let text = self.pending_tag_buffer[..emit_length].to_owned();
            self.pending_tag_buffer.drain(..emit_length);
            push_segment(outputs, is_reasoning, text);
        }
    }
}

fn channel_for_open_marker(marker: &str) -> ReplyChannel {
    match marker {
        THINK_OPEN_TAG => ReplyChannel::Reasoning,
        TOOL_CALL_OPEN_TAG => ReplyChannel::ToolCall {
            end_marker: TOOL_CALL_CLOSE_TAG,
            include_open_prefix: false,
        },
        _ => ReplyChannel::ToolCall {
            end_marker: BARE_FUNCTION_CLOSE_TAG,
            include_open_prefix: true,
        },
    }
}

fn earliest_marker<'a>(buffer: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &marker in markers {
        if let Some(offset) = buffer.find(marker)
            && best.is_none_or(|(best_offset, _)| offset < best_offset)
        {
            best = Some((offset, marker));
        }
    }
    best
}

fn longest_partial_marker_suffix(buffer: &str, markers: &[&str]) -> usize {
    let mut longest = 0_usize;
    for &marker in markers {
        let candidate = longest_tag_prefix_suffix(buffer, marker);
        if candidate > longest {
            longest = candidate;
        }
    }
    longest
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
                reasoning_content: None,
                tool_calls: Vec::new(),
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
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                });
            }
            ChatMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => converted.push(TemplateMessage {
                role: "assistant",
                content: content.clone().unwrap_or_default(),
                reasoning_content: reasoning_content.clone(),
                tool_calls: build_template_assistant_tool_calls(tool_calls)?,
            }),
            ChatMessage::Tool { content, .. } => converted.push(TemplateMessage {
                role: "tool",
                content: content.clone(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            }),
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
