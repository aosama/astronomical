//! Request-local monotonic decoding of generated token identifiers.
//!
//! Delegates linear-time incremental UTF-8 buffering and strict monotonic
//! full-history fallback to `chat_protocol::IncrementalUtf8TokenStream`,
//! shared across `qwen35`, `bonsai-ane`, and `inkling2` (issue #3376).

use chat_protocol::{IncrementalUtf8TokenStream, StrictUtf8StreamError};

use super::tokenizer_backend::TokenizerBackend;
use super::{Qwen3_5TokenIds, Qwen3_5TokenizerError};

#[derive(Clone, Debug)]
pub struct Qwen3_5TokenDecoder {
    tokenizer: TokenizerBackend,
    model_vocabulary_size: u32,
    token_ids: Qwen3_5TokenIds,
    utf8_stream: IncrementalUtf8TokenStream,
}

impl Qwen3_5TokenDecoder {
    pub(super) fn new(
        tokenizer: TokenizerBackend,
        model_vocabulary_size: u32,
        token_ids: Qwen3_5TokenIds,
    ) -> Self {
        Self {
            tokenizer,
            model_vocabulary_size,
            token_ids,
            utf8_stream: IncrementalUtf8TokenStream::default(),
        }
    }

    /// Decodes one generated token while suppressing both model stop tokens.
    pub fn push_token(
        &mut self,
        generated_token_id: u32,
    ) -> Result<Option<String>, Qwen3_5TokenizerError> {
        if generated_token_id == self.token_ids.end_of_text_token_id
            || generated_token_id == self.token_ids.im_end_token_id
        {
            return Ok(None);
        }
        if generated_token_id >= self.model_vocabulary_size
            || self.tokenizer.id_to_token(generated_token_id).is_none()
        {
            return Err(Qwen3_5TokenizerError::GeneratedTokenOutOfVocabulary {
                generated_token_id,
                model_vocabulary_size: self.model_vocabulary_size,
            });
        }
        let tokenizer = &self.tokenizer;
        self.utf8_stream
            .push_token_strict(generated_token_id, |token_ids| {
                tokenizer.decode(token_ids, true)
            })
            .map_err(map_strict_stream_error)
    }

    /// Flushes a final incomplete byte-fallback sequence at request completion.
    pub fn finish(&mut self) -> Result<Option<String>, Qwen3_5TokenizerError> {
        let tokenizer = &self.tokenizer;
        self.utf8_stream
            .finish_strict(|token_ids| tokenizer.decode(token_ids, true))
            .map_err(map_strict_stream_error)
    }

    pub fn generated_token_ids_for_diagnostics(&self) -> &[u32] {
        self.utf8_stream.generated_token_ids()
    }

    pub fn pending_token_ids_for_diagnostics(&self) -> &[u32] {
        self.utf8_stream.pending_token_ids()
    }

    pub fn emitted_text_for_diagnostics(&self) -> &str {
        self.utf8_stream.emitted_text()
    }
}

fn map_strict_stream_error(
    stream_error: StrictUtf8StreamError<Box<dyn std::error::Error + Send + Sync>>,
) -> Qwen3_5TokenizerError {
    match stream_error {
        StrictUtf8StreamError::Decode(source) => {
            Qwen3_5TokenizerError::DecodeGeneratedTokens { source }
        }
        StrictUtf8StreamError::PrefixRewritten => Qwen3_5TokenizerError::DecodedTextRewrotePrefix,
    }
}
