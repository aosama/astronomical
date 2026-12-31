//! Native Qwen4 segment-based chat encoder (`encoding_qwen4.py`).

use serde::{Deserialize, Serialize};

use crate::error::Qwen4NgramStoreError;
use crate::tokenizer::TiktokenBpe;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Qwen4ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Qwen4ChatMessage {
    pub role: Qwen4ChatRole,
    pub content: String,
}

pub struct Qwen4PromptEncoder;

impl Qwen4PromptEncoder {
    /// Encodes a single user question into Qwen4's exact wire token IDs with zero extra system facts.
    pub fn encode_single_user_prompt(
        tokenizer: &TiktokenBpe,
        user_question: &str,
        enable_thinking: bool,
    ) -> Result<(String, Vec<u32>), Qwen4NgramStoreError> {
        let messages = [Qwen4ChatMessage {
            role: Qwen4ChatRole::User,
            content: user_question.to_owned(),
        }];
        Self::encode_chat_messages(tokenizer, &messages, enable_thinking)
    }

    /// Encodes a multi-turn Qwen4 chat conversation into `(rendered_wire_prompt, token_ids)`.
    pub fn encode_chat_messages(
        tokenizer: &TiktokenBpe,
        messages: &[Qwen4ChatMessage],
        enable_thinking: bool,
    ) -> Result<(String, Vec<u32>), Qwen4NgramStoreError> {
        let effort_line = if enable_thinking {
            "Reasoning effort is set to high."
        } else {
            "Reasoning effort is set to off."
        };
        let mut rendered = String::new();
        let mut token_ids = Vec::new();
        append_segment(
            tokenizer,
            "<|im_start|>system\n",
            true,
            &mut rendered,
            &mut token_ids,
        )?;
        append_segment(tokenizer, effort_line, false, &mut rendered, &mut token_ids)?;
        append_segment(
            tokenizer,
            "<|im_end|>\n",
            true,
            &mut rendered,
            &mut token_ids,
        )?;
        for message in messages {
            encode_one_turn(tokenizer, message, &mut rendered, &mut token_ids)?;
        }
        let assistant_open = if enable_thinking {
            "<|im_start|>assistant\n<think>"
        } else {
            "<|im_start|>assistant\n<think></think>"
        };
        append_segment(
            tokenizer,
            assistant_open,
            true,
            &mut rendered,
            &mut token_ids,
        )?;
        Ok((rendered, token_ids))
    }
}

fn encode_one_turn(
    tokenizer: &TiktokenBpe,
    message: &Qwen4ChatMessage,
    rendered: &mut String,
    token_ids: &mut Vec<u32>,
) -> Result<(), Qwen4NgramStoreError> {
    match message.role {
        Qwen4ChatRole::System => {
            append_segment(tokenizer, "<|im_start|>system\n", true, rendered, token_ids)?;
            append_segment(tokenizer, &message.content, false, rendered, token_ids)?;
            append_segment(tokenizer, "<|im_end|>\n", true, rendered, token_ids)?;
        }
        Qwen4ChatRole::User => {
            append_segment(tokenizer, "<|im_start|>user\n", true, rendered, token_ids)?;
            append_segment(tokenizer, &message.content, false, rendered, token_ids)?;
            append_segment(tokenizer, "<|im_end|>\n", true, rendered, token_ids)?;
        }
        Qwen4ChatRole::Assistant => {
            append_segment(
                tokenizer,
                "<|im_start|>assistant\n<think></think>",
                true,
                rendered,
                token_ids,
            )?;
            append_segment(
                tokenizer,
                message.content.trim(),
                false,
                rendered,
                token_ids,
            )?;
            append_segment(tokenizer, "<|im_end|>\n", true, rendered, token_ids)?;
        }
    }
    Ok(())
}

fn append_segment(
    tokenizer: &TiktokenBpe,
    text: &str,
    allow_special: bool,
    rendered: &mut String,
    token_ids: &mut Vec<u32>,
) -> Result<(), Qwen4NgramStoreError> {
    if text.is_empty() {
        return Ok(());
    }
    rendered.push_str(text);
    let segment_ids = crate::tokenizer::encode_tiktoken_checked(tokenizer, text, allow_special)?;
    token_ids.extend_from_slice(&segment_ids);
    Ok(())
}
