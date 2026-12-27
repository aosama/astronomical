//! Native Qwen4 chat protocol encoder matching `encoding_qwen4.py`.
//!
//! Instead of HTML-escaping user text into a flat string, Qwen4 emits ordered
//! `(text, allow_special)` segments: protocol scaffolding tokenizes with
//! `allow_special = true`, while caller/model/tool payloads tokenize with
//! `allow_special = false` so literal `<think>` or `<|im_end|>` inside data
//! cannot inject control tokens.

use std::collections::HashMap;

use ipc_protocol::{
    ChatAssistantToolCall, ChatMessage, ChatPinnedPrefixBreakpoint, ChatToolDefinition,
    ReasoningEffort,
};
use serde_json::Value;

use super::prompt::{Qwen3_5PromptError, render_parameter_value, render_tool_definition};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const TOOL_CALL_START: &str = "<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
const IMAGE_PAD: &str = "<|image_pad|>";

const QWEN4_TOOLS_PROSE_OPEN: &str = concat!(
    "# Tools\n\n",
    "You may call one or more functions to assist with the user query.\n\n",
    "You are provided with function signatures within <tools></tools> XML tags:\n",
    "<tools>\n",
);
const QWEN4_TOOLS_PROSE_CLOSE: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const QWEN4_TOOLS_EXAMPLE_BODY: &str = concat!(
    "<function={function-name}>\n",
    "<parameter={parameter-name}>\n",
    "{parameter-value}\n",
    "</parameter>\n",
    "</function>\n",
);

/// One contiguous prompt piece tagged with whether special control tokens may
/// match inside it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen4PromptSegment {
    pub text: String,
    pub allow_special: bool,
}

/// Segment-encoded Qwen4 prompt plus segment-count indices corresponding to
/// caller-requested pinned prefix breakpoints.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen4PromptWithBreakpoints {
    pub segments: Vec<Qwen4PromptSegment>,
    pub segment_end_breakpoints: Vec<usize>,
}

/// Native Qwen4 segment-based chat encoder (`encoding_qwen4.py`).
#[derive(Debug)]
pub struct Qwen4PromptEncoder;

impl Qwen4PromptEncoder {
    /// Resolves the effective Qwen4 reasoning-effort level from server thinking
    /// allowance and caller-provided `reasoning_effort`.
    #[must_use]
    pub const fn resolve_reasoning_effort(
        enable_thinking: bool,
        requested_effort: Option<ReasoningEffort>,
    ) -> ReasoningEffort {
        if !enable_thinking {
            return ReasoningEffort::Off;
        }
        match requested_effort {
            Some(effort) => effort,
            None => ReasoningEffort::High,
        }
    }

    /// Encodes chat history, tools, images, and generation prefix into ordered
    /// `(text, allow_special)` segments.
    ///
    /// `image_token_counts_per_ordered_message` aligns 1-to-1 with
    /// `reorder_tool_results_with_source_indices(messages)` so tool-result
    /// images stay synchronized with the vision tower even when parallel tool
    /// results are reordered to match `tool_calls`.
    #[cfg(test)]
    pub fn encode_segments(
        messages: &[ChatMessage],
        tools: &[ChatToolDefinition],
        enable_thinking: bool,
        requested_effort: Option<ReasoningEffort>,
        preserve_thinking: bool,
        image_token_counts_per_ordered_message: &[Vec<usize>],
    ) -> Result<Vec<Qwen4PromptSegment>, Qwen3_5PromptError> {
        Self::encode_segments_with_breakpoints(
            messages,
            tools,
            enable_thinking,
            requested_effort,
            preserve_thinking,
            image_token_counts_per_ordered_message,
            &[],
        )
        .map(|encoded| encoded.segments)
    }

    /// Encodes chat history into ordered segments and records the exact segment
    /// counts where requested `pinned_prefix_breakpoints` end so tokenization
    /// resolves token offsets with zero extra BPE passes.
    pub fn encode_segments_with_breakpoints(
        messages: &[ChatMessage],
        tools: &[ChatToolDefinition],
        enable_thinking: bool,
        requested_effort: Option<ReasoningEffort>,
        preserve_thinking: bool,
        image_token_counts_per_ordered_message: &[Vec<usize>],
        pinned_prefix_breakpoints: &[ChatPinnedPrefixBreakpoint],
    ) -> Result<Qwen4PromptWithBreakpoints, Qwen3_5PromptError> {
        if messages.is_empty() {
            return Err(Qwen3_5PromptError::MissingMessages);
        }
        let effective_effort = Self::resolve_reasoning_effort(enable_thinking, requested_effort);
        let ordered_messages = reorder_tool_results_with_source_indices(messages);
        let last_user_message_index = ordered_messages
            .iter()
            .rposition(|(_, message)| matches!(message, ChatMessage::User { .. }));
        let pin_tools_preamble =
            pinned_prefix_breakpoints.contains(&ChatPinnedPrefixBreakpoint::ToolsPreamble);
        let has_leading_system = matches!(
            ordered_messages.first(),
            Some((_, ChatMessage::System { .. }))
        );
        let mut segments = Vec::new();
        let mut segment_end_breakpoints = Vec::new();
        append_effort_and_tools_system_turn(&mut segments, effective_effort, tools)?;
        if pin_tools_preamble && !has_leading_system {
            segment_end_breakpoints.push(segments.len());
        }
        for (ordered_index, (source_index, message)) in ordered_messages.iter().enumerate() {
            let image_token_counts = image_token_counts_per_ordered_message
                .get(ordered_index)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            append_qwen4_message_turn(
                &mut segments,
                message,
                image_token_counts,
                preserve_thinking,
                ordered_index,
                last_user_message_index,
            )?;
            let is_leading_system_breakpoint =
                pin_tools_preamble && has_leading_system && ordered_index == 0;
            let is_message_breakpoint = pinned_prefix_breakpoints.iter().any(|breakpoint| {
                matches!(
                    breakpoint,
                    ChatPinnedPrefixBreakpoint::MessageEnd { message_index }
                        if usize::from(*message_index) == *source_index
                )
            });
            if is_leading_system_breakpoint || is_message_breakpoint {
                segment_end_breakpoints.push(segments.len());
            }
        }
        append_generation_prefix(&mut segments, effective_effort);
        segment_end_breakpoints.sort_unstable();
        segment_end_breakpoints.dedup();
        Ok(Qwen4PromptWithBreakpoints {
            segments,
            segment_end_breakpoints,
        })
    }

    /// Renders server-generated tool-call feedback as a native Qwen4 `tool`
    /// turn and reopens assistant generation.
    #[must_use]
    pub fn encode_model_visible_correction_segments(
        correction_text: &str,
        enable_thinking: bool,
    ) -> Vec<Qwen4PromptSegment> {
        let mut segments = Vec::new();
        push_scaffolding(&mut segments, &format!("{IM_END}\n{IM_START}tool\n"));
        push_data(&mut segments, correction_text.trim());
        push_scaffolding(&mut segments, &format!("\n{IM_END}\n"));
        let effective_effort = Self::resolve_reasoning_effort(enable_thinking, None);
        append_generation_prefix(&mut segments, effective_effort);
        segments
    }
}

fn append_qwen4_message_turn(
    segments: &mut Vec<Qwen4PromptSegment>,
    message: &ChatMessage,
    image_token_counts: &[usize],
    preserve_thinking: bool,
    ordered_index: usize,
    last_user_message_index: Option<usize>,
) -> Result<(), Qwen3_5PromptError> {
    match message {
        ChatMessage::System { content } => {
            append_system_turn(segments, content);
        }
        ChatMessage::User { content, .. } => {
            append_user_turn(segments, content, image_token_counts);
        }
        ChatMessage::Assistant {
            content,
            reasoning_content,
            tool_calls,
        } => {
            let rendered_reasoning = effective_assistant_reasoning(
                reasoning_content.as_deref(),
                preserve_thinking,
                ordered_index,
                last_user_message_index,
            );
            append_assistant_turn(
                segments,
                content.as_deref().unwrap_or_default(),
                rendered_reasoning,
                tool_calls,
            )?;
        }
        ChatMessage::Tool { content, .. } => {
            append_tool_turn(segments, content, image_token_counts);
        }
    }
    Ok(())
}

/// Resolves historical assistant reasoning per `encoding_qwen4.py`:
/// when `preserve_thinking` is false, strips reasoning from assistant turns
/// strictly preceding the final user turn while retaining reasoning inside the
/// active tool loop.
fn effective_assistant_reasoning(
    reasoning_content: Option<&str>,
    preserve_thinking: bool,
    message_index: usize,
    last_user_message_index: Option<usize>,
) -> &str {
    let should_strip_reasoning = !preserve_thinking
        && last_user_message_index.is_some_and(|last_user_index| message_index < last_user_index);
    if should_strip_reasoning {
        ""
    } else {
        reasoning_content.unwrap_or_default()
    }
}

fn effort_instruction_line(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "Reasoning effort is set to off.",
        ReasoningEffort::Low => "Reasoning effort is set to low.",
        ReasoningEffort::High => "Reasoning effort is set to high.",
        ReasoningEffort::Xhigh => "Reasoning effort is set to xhigh.",
    }
}

fn append_effort_and_tools_system_turn(
    segments: &mut Vec<Qwen4PromptSegment>,
    effective_effort: ReasoningEffort,
    tools: &[ChatToolDefinition],
) -> Result<(), Qwen3_5PromptError> {
    push_scaffolding(segments, &format!("{IM_START}system\n"));
    push_data(segments, effort_instruction_line(effective_effort));
    if !tools.is_empty() {
        push_scaffolding(segments, "\n\n");
        append_tools_block(segments, tools)?;
    }
    push_scaffolding(segments, &format!("{IM_END}\n"));
    Ok(())
}

fn append_tools_block(
    segments: &mut Vec<Qwen4PromptSegment>,
    tools: &[ChatToolDefinition],
) -> Result<(), Qwen3_5PromptError> {
    push_scaffolding(segments, QWEN4_TOOLS_PROSE_OPEN);
    for tool in tools {
        push_data(segments, &render_tool_definition(tool)?);
        push_scaffolding(segments, "\n");
    }
    push_scaffolding(segments, QWEN4_TOOLS_PROSE_CLOSE);
    push_scaffolding(segments, &format!("{TOOL_CALL_START}\n"));
    push_data(segments, QWEN4_TOOLS_EXAMPLE_BODY);
    push_scaffolding(segments, TOOL_CALL_END);
    Ok(())
}

fn append_system_turn(segments: &mut Vec<Qwen4PromptSegment>, content: &str) {
    push_scaffolding(segments, &format!("{IM_START}system\n"));
    push_data(segments, content);
    push_scaffolding(segments, &format!("{IM_END}\n"));
}

fn append_vision_spans(segments: &mut Vec<Qwen4PromptSegment>, image_token_counts: &[usize]) {
    for &per_image_token_count in image_token_counts {
        let mut vision_span = String::with_capacity(
            VISION_START.len() + VISION_END.len() + per_image_token_count * IMAGE_PAD.len(),
        );
        vision_span.push_str(VISION_START);
        for _ in 0..per_image_token_count {
            vision_span.push_str(IMAGE_PAD);
        }
        vision_span.push_str(VISION_END);
        push_scaffolding(segments, &vision_span);
    }
}

fn append_user_turn(
    segments: &mut Vec<Qwen4PromptSegment>,
    content: &str,
    image_token_counts: &[usize],
) {
    push_scaffolding(segments, &format!("{IM_START}user\n"));
    append_vision_spans(segments, image_token_counts);
    push_data(segments, content);
    push_scaffolding(segments, &format!("{IM_END}\n"));
}

fn append_tool_turn(
    segments: &mut Vec<Qwen4PromptSegment>,
    content: &str,
    image_token_counts: &[usize],
) {
    push_scaffolding(segments, &format!("{IM_START}tool\n"));
    append_vision_spans(segments, image_token_counts);
    push_data(segments, content);
    push_scaffolding(segments, &format!("\n{IM_END}\n"));
}

fn append_assistant_turn(
    segments: &mut Vec<Qwen4PromptSegment>,
    content: &str,
    reasoning_content: &str,
    tool_calls: &[ChatAssistantToolCall],
) -> Result<(), Qwen3_5PromptError> {
    push_scaffolding(segments, &format!("{IM_START}assistant\n"));
    push_scaffolding(segments, THINK_START);
    push_data(segments, reasoning_content.trim());
    push_scaffolding(segments, THINK_END);
    push_data(segments, content.trim());
    for tool_call in tool_calls {
        append_tool_call_segments(segments, tool_call)?;
    }
    push_scaffolding(segments, IM_END);
    push_scaffolding(segments, "\n");
    Ok(())
}

fn append_tool_call_segments(
    segments: &mut Vec<Qwen4PromptSegment>,
    tool_call: &ChatAssistantToolCall,
) -> Result<(), Qwen3_5PromptError> {
    // Keep `<function=...>` through `</function>\n` in one contiguous data
    // segment so BPE merges across `=` and the function name match generation.
    let mut call_body = format!("<function={}>\n", tool_call.function.name);
    let parsed_arguments = serde_json::from_str::<Value>(&tool_call.function.arguments_json).ok();
    match parsed_arguments {
        Some(Value::Object(argument_map)) => {
            for (argument_name, argument_value) in argument_map {
                call_body.push_str("<parameter=");
                call_body.push_str(&argument_name);
                call_body.push_str(">\n");
                call_body.push_str(&render_parameter_value(&argument_value)?);
                call_body.push_str("\n</parameter>\n");
            }
        }
        _ if !tool_call.function.arguments_json.trim().is_empty() => {
            call_body.push_str(&tool_call.function.arguments_json);
            call_body.push('\n');
        }
        _ => {}
    }
    call_body.push_str("</function>\n");
    push_scaffolding(segments, &format!("{TOOL_CALL_START}\n"));
    push_data(segments, &call_body);
    push_scaffolding(segments, TOOL_CALL_END);
    Ok(())
}

fn append_generation_prefix(
    segments: &mut Vec<Qwen4PromptSegment>,
    effective_effort: ReasoningEffort,
) {
    push_scaffolding(segments, &format!("{IM_START}assistant\n"));
    push_scaffolding(segments, THINK_START);
    if effective_effort == ReasoningEffort::Off {
        push_scaffolding(segments, THINK_END);
    }
}

/// Reorders each consecutive run of `tool` messages to match the preceding
/// assistant turn's `tool_calls` order by `tool_call_id`, retaining each
/// message's original index in `messages` so breakpoint hints stay aligned.
pub(super) fn reorder_tool_results_with_source_indices(
    messages: &[ChatMessage],
) -> Vec<(usize, &ChatMessage)> {
    let mut ordered_messages = Vec::with_capacity(messages.len());
    let mut call_position_by_id: HashMap<&str, usize> = HashMap::new();
    let mut message_index = 0_usize;
    while message_index < messages.len() {
        match &messages[message_index] {
            ChatMessage::Assistant { tool_calls, .. } => {
                call_position_by_id.clear();
                for (position, tool_call) in tool_calls.iter().enumerate() {
                    call_position_by_id
                        .entry(tool_call.id.as_str())
                        .or_insert(position);
                }
                ordered_messages.push((message_index, &messages[message_index]));
                message_index += 1;
            }
            ChatMessage::Tool { .. } => {
                let run_start = message_index;
                while message_index < messages.len()
                    && matches!(messages[message_index], ChatMessage::Tool { .. })
                {
                    message_index += 1;
                }
                append_reordered_tool_run(
                    &mut ordered_messages,
                    run_start,
                    &messages[run_start..message_index],
                    &call_position_by_id,
                );
            }
            other_message => {
                ordered_messages.push((message_index, other_message));
                message_index += 1;
            }
        }
    }
    ordered_messages
}

fn append_reordered_tool_run<'messages>(
    ordered_messages: &mut Vec<(usize, &'messages ChatMessage)>,
    run_start: usize,
    tool_run: &'messages [ChatMessage],
    call_position_by_id: &HashMap<&str, usize>,
) {
    let mut keyed_messages = Vec::with_capacity(tool_run.len());
    for (original_offset, tool_message) in tool_run.iter().enumerate() {
        let ChatMessage::Tool { tool_call_id, .. } = tool_message else {
            return;
        };
        let Some(&call_position) = call_position_by_id.get(tool_call_id.as_str()) else {
            ordered_messages.extend(
                tool_run
                    .iter()
                    .enumerate()
                    .map(|(offset, message)| (run_start + offset, message)),
            );
            return;
        };
        keyed_messages.push((
            call_position,
            original_offset,
            run_start + original_offset,
            tool_message,
        ));
    }
    keyed_messages.sort_unstable_by_key(|(call_position, original_offset, _, _)| {
        (*call_position, *original_offset)
    });
    for (_, _, source_index, tool_message) in keyed_messages {
        ordered_messages.push((source_index, tool_message));
    }
}

fn push_scaffolding(segments: &mut Vec<Qwen4PromptSegment>, text: &str) {
    if !text.is_empty() {
        segments.push(Qwen4PromptSegment {
            text: text.to_owned(),
            allow_special: true,
        });
    }
}

fn push_data(segments: &mut Vec<Qwen4PromptSegment>, text: &str) {
    if !text.is_empty() {
        segments.push(Qwen4PromptSegment {
            text: text.to_owned(),
            allow_special: false,
        });
    }
}

#[cfg(test)]
#[path = "qwen4_prompt_tests.rs"]
mod qwen4_prompt_tests;
