//! Clef's tokenizer: Qwen3.5's, used exactly as `encode_record` uses it.

use std::path::Path;

use decision_contract::DecisionFailure;

use crate::qwen_tokenizer::BoundedQwenTokenizer;

/// The chat markers the prompt is built from; a tokenizer without them is not Clef's.
const CLEF_CHAT_MARKERS: [&str; 2] = ["<|im_start|>", "<|im_end|>"];

pub struct ClefTokenizer {
    qwen_tokenizer: BoundedQwenTokenizer,
}

impl ClefTokenizer {
    pub fn read(model_directory: &Path) -> Result<Self, DecisionFailure> {
        let (qwen_tokenizer, _) = BoundedQwenTokenizer::read_with_required_tokens(
            model_directory,
            "Clef",
            CLEF_CHAT_MARKERS,
        )?;
        Ok(Self { qwen_tokenizer })
    }

    #[cfg(test)]
    pub fn from_json_bytes(tokenizer_bytes: &[u8]) -> Result<Self, DecisionFailure> {
        let (qwen_tokenizer, _) = BoundedQwenTokenizer::from_json_bytes_with_required_tokens(
            tokenizer_bytes,
            "Clef",
            CLEF_CHAT_MARKERS,
        )?;
        Ok(Self { qwen_tokenizer })
    }

    /// `_tokens(tokenizer, text)`.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, DecisionFailure> {
        self.qwen_tokenizer.encode_without_special_tokens(text)
    }
}
