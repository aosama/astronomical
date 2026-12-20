//! Incremental UTF-8 safe decoder that separates `<think>...</think>` reasoning
//! spans, `<tool_call>...</tool_call>` Qwen3.5 function calls, and visible
//! assistant text as generated token IDs stream off the Apple Neural Engine.

use ipc_protocol::ChatGenerationOutput;
use tokenizers::Tokenizer;

use crate::chat::BonsaiAneChatError;
use crate::tool_calls::{DeclaredToolSchemas, parse_tool_call_body};

const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
const TOOL_CALL_OPEN_TAG: &str = "<tool_call>";
const TOOL_CALL_CLOSE_TAG: &str = "</tool_call>";
const BARE_FUNCTION_OPEN_TAG: &str = "<function=";
const BARE_FUNCTION_CLOSE_TAG: &str = "</function>";
/// Maximum incomplete byte-fallback tokens buffered before falling back to a
/// full-history decode. Four tokens cover every valid 4-byte UTF-8 scalar
/// value without deferring invalid byte sequences indefinitely.
const MAX_PENDING_UTF8_TOKENS: usize = 4;
const REPLACEMENT_CHARACTER: char = '\u{FFFD}';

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
///
/// Decodes only the small `pending_token_ids` window on the fast path so
/// streaming stays linear in reply length, and falls back to full-prefix decode
/// with char-boundary-safe diffing only when multi-byte UTF-8 spans tokens or
/// terminates incomplete.
#[derive(Default)]
pub struct BonsaiAneReplyReader {
    generated_token_ids: Vec<u32>,
    pending_token_ids: Vec<u32>,
    emitted_text: String,
    channel: ReplyChannel,
    pub(crate) pending_tag_buffer: String,
    declared_tools: DeclaredToolSchemas,
    next_tool_call_index: u16,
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

    pub(crate) fn push_token(
        &mut self,
        tokenizer: &Tokenizer,
        token_id: u32,
    ) -> Result<Vec<ChatGenerationOutput>, BonsaiAneChatError> {
        self.generated_token_ids.push(token_id);
        self.pending_token_ids.push(token_id);
        // `skip_special_tokens = false` preserves `<think>` and `<tool_call>`
        // delimiters so the channel state machine sees them verbatim.
        let candidate_text = tokenizer
            .decode(&self.pending_token_ids, false)
            .map_err(|failure| BonsaiAneChatError::Decode(failure.to_string()))?;
        if !candidate_text.ends_with(REPLACEMENT_CHARACTER) {
            self.emitted_text.push_str(&candidate_text);
            self.pending_token_ids.clear();
            if candidate_text.is_empty() {
                return Ok(Vec::new());
            }
            self.pending_tag_buffer.push_str(&candidate_text);
            return Ok(self.drain_complete_outputs(false));
        }
        if self.pending_token_ids.len() >= MAX_PENDING_UTF8_TOKENS {
            self.flush_pending_via_full_decode(tokenizer)?;
            return Ok(self.drain_complete_outputs(false));
        }
        Ok(Vec::new())
    }

    pub(crate) fn finish_with_tokenizer(
        &mut self,
        tokenizer: &Tokenizer,
    ) -> Result<Vec<ChatGenerationOutput>, BonsaiAneChatError> {
        if !self.pending_token_ids.is_empty() {
            self.flush_pending_via_full_decode(tokenizer)?;
        }
        Ok(self.drain_complete_outputs(true))
    }

    #[cfg(test)]
    pub(crate) fn finish(&mut self) -> Vec<ChatGenerationOutput> {
        self.drain_complete_outputs(true)
    }

    fn flush_pending_via_full_decode(
        &mut self,
        tokenizer: &Tokenizer,
    ) -> Result<(), BonsaiAneChatError> {
        let full_decoded_text = tokenizer
            .decode(&self.generated_token_ids, false)
            .map_err(|failure| BonsaiAneChatError::Decode(failure.to_string()))?;
        let delta = safe_decoded_suffix(&self.emitted_text, &full_decoded_text);
        if !delta.is_empty() {
            self.pending_tag_buffer.push_str(delta);
        }
        self.emitted_text = full_decoded_text;
        self.pending_token_ids.clear();
        Ok(())
    }

    pub(crate) fn drain_complete_outputs(&mut self, flush_all: bool) -> Vec<ChatGenerationOutput> {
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

/// Returns the newly appended suffix of `full_decoded_text` relative to
/// `emitted_text` without ever slicing inside a multi-byte UTF-8 codepoint.
fn safe_decoded_suffix<'decoded>(
    emitted_text: &str,
    full_decoded_text: &'decoded str,
) -> &'decoded str {
    if let Some(suffix) = full_decoded_text.strip_prefix(emitted_text) {
        return suffix;
    }
    // If a byte-fallback sequence resolves or rewrites an earlier replacement
    // character, `emitted_text.len()` may no longer fall on a UTF-8 boundary of
    // `full_decoded_text`. Advancing by matching scalar values guarantees a
    // valid char boundary in both strings.
    let mut shared_prefix_bytes = 0_usize;
    for (emitted_char, full_char) in emitted_text.chars().zip(full_decoded_text.chars()) {
        if emitted_char != full_char {
            break;
        }
        shared_prefix_bytes += full_char.len_utf8();
    }
    &full_decoded_text[shared_prefix_bytes..]
}

#[cfg(test)]
#[path = "reply_reader_tests.rs"]
pub(crate) mod tests;
