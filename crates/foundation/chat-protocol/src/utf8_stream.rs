//! Linear-time incremental UTF-8 token stream decoder.
//!
//! Normal byte-pair tokenizers decode one token or a small pending multi-byte
//! sequence at a time. Buffering only an incomplete trailing replacement
//! character up to `MAX_PENDING_UTF8_TOKENS` keeps ordinary streaming linear
//! in reply length while falling back to a full-prefix decode with
//! char-boundary-safe diffing when multi-byte UTF-8 spans tokens or terminates
//! incomplete.

/// Maximum incomplete byte-fallback tokens buffered before falling back to a
/// full-history decode. Four tokens cover every valid 4-byte UTF-8 scalar
/// value without deferring invalid byte sequences indefinitely.
const MAX_PENDING_UTF8_TOKENS: usize = 4;
const REPLACEMENT_CHARACTER: char = '\u{FFFD}';

/// Failure from strict monotonic UTF-8 streaming, where a full-prefix fallback
/// must never rewrite text that was already emitted to callers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StrictUtf8StreamError<DecodeError> {
    Decode(DecodeError),
    PrefixRewritten,
}

/// Incremental UTF-8 safe token buffer usable with any tokenizer backend.
#[derive(Clone, Debug, Default)]
pub struct IncrementalUtf8TokenStream {
    generated_token_ids: Vec<u32>,
    pending_token_ids: Vec<u32>,
    emitted_text: String,
}

impl IncrementalUtf8TokenStream {
    /// Pushes one generated token and returns any newly completed UTF-8 text.
    pub fn push_token<DecodeError>(
        &mut self,
        generated_token_id: u32,
        mut decode_tokens: impl FnMut(&[u32]) -> Result<String, DecodeError>,
    ) -> Result<Option<String>, DecodeError> {
        match self.try_push_pending_token(generated_token_id, &mut decode_tokens)? {
            PendingTokenStep::Emit(decoded_delta) => Ok(decoded_delta),
            PendingTokenStep::FlushFullHistory => self.flush_via_full_decode(decode_tokens),
        }
    }

    /// Flushes any trailing incomplete byte-fallback tokens at message or
    /// reply completion.
    pub fn finish<DecodeError>(
        &mut self,
        decode_tokens: impl FnMut(&[u32]) -> Result<String, DecodeError>,
    ) -> Result<Option<String>, DecodeError> {
        if self.pending_token_ids.is_empty() {
            return Ok(None);
        }
        self.flush_via_full_decode(decode_tokens)
    }

    /// Pushes one generated token, failing with [`StrictUtf8StreamError::PrefixRewritten`]
    /// if a full-history fallback rewrites text that was already emitted.
    pub fn push_token_strict<DecodeError>(
        &mut self,
        generated_token_id: u32,
        mut decode_tokens: impl FnMut(&[u32]) -> Result<String, DecodeError>,
    ) -> Result<Option<String>, StrictUtf8StreamError<DecodeError>> {
        match self
            .try_push_pending_token(generated_token_id, &mut decode_tokens)
            .map_err(StrictUtf8StreamError::Decode)?
        {
            PendingTokenStep::Emit(decoded_delta) => Ok(decoded_delta),
            PendingTokenStep::FlushFullHistory => self.flush_via_strict_full_decode(decode_tokens),
        }
    }

    /// Flushes any trailing incomplete byte-fallback tokens, rejecting any
    /// full-history decode that rewrites already-emitted text.
    pub fn finish_strict<DecodeError>(
        &mut self,
        decode_tokens: impl FnMut(&[u32]) -> Result<String, DecodeError>,
    ) -> Result<Option<String>, StrictUtf8StreamError<DecodeError>> {
        if self.pending_token_ids.is_empty() {
            return Ok(None);
        }
        self.flush_via_strict_full_decode(decode_tokens)
    }

    /// Resets the incremental buffer for a new independent message segment
    /// (for example when a control token closes one channel and opens another).
    pub fn clear(&mut self) {
        self.generated_token_ids.clear();
        self.pending_token_ids.clear();
        self.emitted_text.clear();
    }

    #[must_use]
    pub fn has_pending_tokens(&self) -> bool {
        !self.pending_token_ids.is_empty()
    }

    #[must_use]
    pub fn generated_token_ids(&self) -> &[u32] {
        &self.generated_token_ids
    }

    #[must_use]
    pub fn pending_token_ids(&self) -> &[u32] {
        &self.pending_token_ids
    }

    #[must_use]
    pub fn emitted_text(&self) -> &str {
        &self.emitted_text
    }

    fn try_push_pending_token<DecodeError>(
        &mut self,
        generated_token_id: u32,
        decode_tokens: &mut impl FnMut(&[u32]) -> Result<String, DecodeError>,
    ) -> Result<PendingTokenStep, DecodeError> {
        self.generated_token_ids.push(generated_token_id);
        self.pending_token_ids.push(generated_token_id);
        let candidate_text = decode_tokens(&self.pending_token_ids)?;
        if !candidate_text.ends_with(REPLACEMENT_CHARACTER) {
            self.emitted_text.push_str(&candidate_text);
            self.pending_token_ids.clear();
            return Ok(PendingTokenStep::Emit(
                (!candidate_text.is_empty()).then_some(candidate_text),
            ));
        }
        if self.pending_token_ids.len() >= MAX_PENDING_UTF8_TOKENS {
            return Ok(PendingTokenStep::FlushFullHistory);
        }
        Ok(PendingTokenStep::Emit(None))
    }

    fn flush_via_full_decode<DecodeError>(
        &mut self,
        mut decode_tokens: impl FnMut(&[u32]) -> Result<String, DecodeError>,
    ) -> Result<Option<String>, DecodeError> {
        let full_decoded_text = decode_tokens(&self.generated_token_ids)?;
        let decoded_delta = safe_decoded_suffix(&self.emitted_text, &full_decoded_text).to_owned();
        self.emitted_text = full_decoded_text;
        self.pending_token_ids.clear();
        Ok((!decoded_delta.is_empty()).then_some(decoded_delta))
    }

    fn flush_via_strict_full_decode<DecodeError>(
        &mut self,
        mut decode_tokens: impl FnMut(&[u32]) -> Result<String, DecodeError>,
    ) -> Result<Option<String>, StrictUtf8StreamError<DecodeError>> {
        let full_decoded_text =
            decode_tokens(&self.generated_token_ids).map_err(StrictUtf8StreamError::Decode)?;
        let Some(new_text_suffix) = full_decoded_text.strip_prefix(&self.emitted_text) else {
            return Err(StrictUtf8StreamError::PrefixRewritten);
        };
        let decoded_delta = new_text_suffix.to_owned();
        self.emitted_text = full_decoded_text;
        self.pending_token_ids.clear();
        Ok((!decoded_delta.is_empty()).then_some(decoded_delta))
    }
}

enum PendingTokenStep {
    Emit(Option<String>),
    FlushFullHistory,
}

/// Returns the newly appended suffix of `full_decoded_text` relative to
/// `emitted_text` without ever slicing inside a multi-byte UTF-8 codepoint.
#[must_use]
pub fn safe_decoded_suffix<'decoded>(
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
#[path = "utf8_stream_tests.rs"]
mod utf8_stream_tests;
