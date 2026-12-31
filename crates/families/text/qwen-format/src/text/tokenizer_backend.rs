//! Unified tokenizer backend over HuggingFace `tokenizer.json` and Qwen4's
//! native `tiktoken.model` + `tokenizer_config.json`.

use std::collections::HashMap;
#[cfg(feature = "direct-mlx")]
use std::path::Path;
use std::sync::Arc;

use tokenizers::Tokenizer;

use super::tiktoken_bpe::TiktokenBpe;

type BoxedTokenizerError = Box<dyn std::error::Error + Send + Sync>;

/// Executable tokenizer engine backing `Qwen3_5Tokenizer`, `Qwen3_5TokenDecoder`,
/// and draft-vocabulary lookup.
#[derive(Clone, Debug)]
pub enum TokenizerBackend {
    HuggingFace(Arc<Tokenizer>),
    Tiktoken(Arc<TiktokenBpe>),
}

impl TokenizerBackend {
    pub fn from_huggingface_bytes(tokenizer_bytes: &[u8]) -> Result<Self, BoxedTokenizerError> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)?;
        Ok(Self::HuggingFace(Arc::new(tokenizer)))
    }

    pub fn from_tiktoken_bytes(
        tiktoken_model_bytes: &[u8],
        tokenizer_config_bytes: &[u8],
        minimum_vocabulary_size: u32,
    ) -> Result<Self, BoxedTokenizerError> {
        let tiktoken_bpe = TiktokenBpe::from_bytes(
            tiktoken_model_bytes,
            tokenizer_config_bytes,
            minimum_vocabulary_size,
        )?;
        Ok(Self::Tiktoken(Arc::new(tiktoken_bpe)))
    }

    /// Loads whichever tokenizer format `model_directory` ships (`tokenizer.json`
    /// first, then `tiktoken.model` + `tokenizer_config.json`).
    #[cfg(feature = "direct-mlx")]
    pub fn from_model_directory(
        model_directory: &Path,
        minimum_vocabulary_size: u32,
    ) -> Result<Self, BoxedTokenizerError> {
        let huggingface_path = model_directory.join("tokenizer.json");
        if huggingface_path.is_file() {
            let tokenizer = Tokenizer::from_file(huggingface_path)?;
            return Ok(Self::HuggingFace(Arc::new(tokenizer)));
        }
        let tiktoken_model_bytes = std::fs::read(model_directory.join("tiktoken.model"))?;
        let tokenizer_config_bytes = std::fs::read(model_directory.join("tokenizer_config.json"))?;
        Self::from_tiktoken_bytes(
            &tiktoken_model_bytes,
            &tokenizer_config_bytes,
            minimum_vocabulary_size,
        )
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.get_vocab_size(true),
            Self::Tiktoken(tiktoken_bpe) => tiktoken_bpe.vocab_size(),
        }
    }

    #[must_use]
    pub fn token_to_id(&self, token_content: &str) -> Option<u32> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.token_to_id(token_content),
            Self::Tiktoken(tiktoken_bpe) => tiktoken_bpe.token_to_id(token_content),
        }
    }

    #[must_use]
    pub fn id_to_token(&self, token_id: u32) -> Option<String> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.id_to_token(token_id),
            Self::Tiktoken(tiktoken_bpe) => tiktoken_bpe.id_to_token(token_id),
        }
    }

    #[must_use]
    pub fn vocabulary_map(&self) -> HashMap<String, u32> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.get_vocab(true),
            Self::Tiktoken(tiktoken_bpe) => tiktoken_bpe.vocabulary_map(),
        }
    }

    /// Encodes `text` into token IDs. `allow_special` controls whether special
    /// token strings are recognized as control tokens (for tiktoken) or encoded
    /// as literal UTF-8 bytes.
    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, BoxedTokenizerError> {
        match self {
            Self::HuggingFace(tokenizer) => Ok(tokenizer.encode(text, false)?.get_ids().to_vec()),
            Self::Tiktoken(tiktoken_bpe) => Ok(tiktoken_bpe.encode(text, allow_special)?),
        }
    }

    pub fn decode(
        &self,
        token_ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, BoxedTokenizerError> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.decode(token_ids, skip_special_tokens),
            Self::Tiktoken(tiktoken_bpe) => Ok(tiktoken_bpe.decode(token_ids, skip_special_tokens)),
        }
    }
}
