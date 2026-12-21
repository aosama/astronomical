//! Kev's tokenizer and the five control tokens its layout is built from.

use std::path::Path;

use decision_contract::DecisionFailure;
use decision_contract::kev_rendering::kev_escape_control_tokens;

use crate::qwen_tokenizer::BoundedQwenTokenizer;

/// The state token, question token, option opening and closing tokens, and
/// decision token, in that order, as `kev/model.py`'s `SPECIAL` lists them.
const KEV_CONTROL_TOKEN_TEXTS: [&str; 5] = [
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|fim_suffix|>",
];

/// The identifiers of Kev's control tokens.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KevControlTokens {
    pub state_token_id: u32,
    pub question_token_id: u32,
    pub option_opening_token_id: u32,
    pub option_closing_token_id: u32,
    pub decision_token_id: u32,
}

pub struct KevTokenizer {
    qwen_tokenizer: BoundedQwenTokenizer,
    pub control_tokens: KevControlTokens,
}

impl KevTokenizer {
    pub fn read(model_directory: &Path) -> Result<Self, DecisionFailure> {
        let (qwen_tokenizer, control_token_ids) = BoundedQwenTokenizer::read_with_required_tokens(
            model_directory,
            "Kev",
            KEV_CONTROL_TOKEN_TEXTS,
        )?;
        Ok(Self::from_parts(qwen_tokenizer, control_token_ids))
    }

    #[cfg(test)]
    pub fn from_json_bytes(tokenizer_bytes: &[u8]) -> Result<Self, DecisionFailure> {
        let (qwen_tokenizer, control_token_ids) =
            BoundedQwenTokenizer::from_json_bytes_with_required_tokens(
                tokenizer_bytes,
                "Kev",
                KEV_CONTROL_TOKEN_TEXTS,
            )?;
        Ok(Self::from_parts(qwen_tokenizer, control_token_ids))
    }

    fn from_parts(qwen_tokenizer: BoundedQwenTokenizer, control_token_ids: [u32; 5]) -> Self {
        let [
            state_token_id,
            question_token_id,
            option_opening_token_id,
            option_closing_token_id,
            decision_token_id,
        ] = control_token_ids;
        Self {
            qwen_tokenizer,
            control_tokens: KevControlTokens {
                state_token_id,
                question_token_id,
                option_opening_token_id,
                option_closing_token_id,
                decision_token_id,
            },
        }
    }

    /// `user_tokens(tok, text)`: caller text, escaped, without added
    /// beginning or end tokens.
    pub fn encode_caller_text(&self, caller_text: &str) -> Result<Vec<u32>, DecisionFailure> {
        let escaped_text = kev_escape_control_tokens(caller_text);
        self.qwen_tokenizer
            .encode_without_special_tokens(&escaped_text)
    }
}

#[cfg(test)]
#[path = "tokenizer_tests.rs"]
mod tests;
