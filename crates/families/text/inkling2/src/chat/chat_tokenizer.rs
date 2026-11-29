//! The pack's tokenizer, with the control tokens the chat format needs
//! looked up once.

use std::collections::HashSet;

use tokenizers::Tokenizer;

use super::control_tokens::{
    END_OF_MESSAGE, END_OF_SAMPLING, END_OF_TEXT, InklingControlTokenIds, MODEL_MESSAGE,
    TEXT_CONTENT, THINKING_CONTENT,
};

#[derive(Debug, thiserror::Error)]
pub enum InklingChatTokenizerError {
    #[error("the pack's tokenizer could not be read: {0}")]
    Unreadable(String),
    #[error("the pack's tokenizer has no {0} token")]
    MissingControlToken(&'static str),
    #[error("the prompt could not be tokenized: {0}")]
    Encoding(String),
    #[error("generated tokens could not be decoded: {0}")]
    Decoding(String),
}

#[derive(Clone, Debug)]
pub struct InklingChatTokenizer {
    tokenizer: Tokenizer,
    control_token_ids: InklingControlTokenIds,
    /// Every token the tokenizer marks special. None of them is reply text.
    special_token_ids: HashSet<u32>,
}

impl InklingChatTokenizer {
    pub fn from_json_bytes(tokenizer_json: &[u8]) -> Result<Self, InklingChatTokenizerError> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_json)
            .map_err(|failure| InklingChatTokenizerError::Unreadable(failure.to_string()))?;
        let control_token_ids = InklingControlTokenIds {
            model_message: control_token_id(&tokenizer, MODEL_MESSAGE)?,
            text_content: control_token_id(&tokenizer, TEXT_CONTENT)?,
            thinking_content: control_token_id(&tokenizer, THINKING_CONTENT)?,
            end_of_message: control_token_id(&tokenizer, END_OF_MESSAGE)?,
            end_of_sampling: control_token_id(&tokenizer, END_OF_SAMPLING)?,
            end_of_text: control_token_id(&tokenizer, END_OF_TEXT)?,
        };
        let mut special_token_ids = HashSet::new();
        for (token_id, added_token) in tokenizer.get_added_tokens_decoder() {
            if added_token.special {
                special_token_ids.insert(token_id);
            }
        }
        Ok(Self {
            tokenizer,
            control_token_ids,
            special_token_ids,
        })
    }

    #[must_use]
    pub fn control_token_ids(&self) -> InklingControlTokenIds {
        self.control_token_ids
    }

    #[must_use]
    pub fn is_special_token(&self, token_id: u32) -> bool {
        self.special_token_ids.contains(&token_id)
    }

    /// Tokenizes a rendered prompt. Control tokens in it become their ids;
    /// the tokenizer adds nothing of its own.
    pub fn encode_prompt(
        &self,
        rendered_prompt: &str,
    ) -> Result<Vec<u32>, InklingChatTokenizerError> {
        let encoding = self
            .tokenizer
            .encode(rendered_prompt, false)
            .map_err(|failure| InklingChatTokenizerError::Encoding(failure.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, token_ids: &[u32]) -> Result<String, InklingChatTokenizerError> {
        self.tokenizer
            .decode(token_ids, false)
            .map_err(|failure| InklingChatTokenizerError::Decoding(failure.to_string()))
    }
}

fn control_token_id(
    tokenizer: &Tokenizer,
    control_token: &'static str,
) -> Result<u32, InklingChatTokenizerError> {
    tokenizer
        .token_to_id(control_token)
        .ok_or(InklingChatTokenizerError::MissingControlToken(
            control_token,
        ))
}
