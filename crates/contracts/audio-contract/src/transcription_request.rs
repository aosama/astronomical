//! Model-independent validation for speech-to-text requests.

use thiserror::Error;

/// Bounded to 20 MiB (~10.9 minutes of 16 kHz mono 16-bit WAV) so the base64
/// payload inside an IPC `TranscriptionCommand` stays comfortably below
/// `MAX_IPC_FRAME_BYTES` (32 MB).
pub const MAXIMUM_AUDIO_UPLOAD_BYTES: usize = 20 * 1024 * 1024;
/// Upper bound on optional prompt guidance so callers cannot ship megabytes.
pub const MAXIMUM_PROMPT_CHARACTERS: usize = 1000;
/// Upper bound on ISO-639 language codes or tags (e.g. `en`, `zh`, `en-US`).
const MAXIMUM_LANGUAGE_CODE_CHARACTERS: usize = 16;

/// Output formats supported by `POST /v1/audio/transcriptions`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TranscriptionResponseFormat {
    #[default]
    Json,
    Text,
}

impl TranscriptionResponseFormat {
    /// Parses the OpenAI `response_format` form field.
    pub fn parse(raw_format: &str) -> Result<Self, TranscriptionValidationError> {
        match raw_format.trim() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            other => Err(TranscriptionValidationError::UnsupportedResponseFormat {
                format: other.to_owned(),
            }),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Json => "json",
            Self::Text => "text",
        }
    }
}

/// Model-independent reasons a transcription request is refused before hitting
/// the GPU worker.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum TranscriptionValidationError {
    #[error("audio file must not be empty")]
    EmptyAudio,
    #[error(
        "audio file is {byte_count} bytes, exceeding the {maximum_bytes}-byte transcription limit"
    )]
    AudioTooLarge {
        byte_count: usize,
        maximum_bytes: usize,
    },
    #[error(
        "language code `{language}` must be a non-empty ASCII tag of at most {maximum} characters"
    )]
    InvalidLanguage { language: String, maximum: usize },
    #[error("prompt exceeds the {maximum_characters}-character transcription limit")]
    PromptTooLong { maximum_characters: usize },
    #[error("unsupported response_format `{format}`; supported formats are `json` and `text`")]
    UnsupportedResponseFormat { format: String },
}

/// A validated speech-to-text request handed to a transcription engine.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TranscriptionRequest {
    pub audio_bytes: Vec<u8>,
    pub language: Option<String>,
    pub prompt: Option<String>,
}

impl TranscriptionRequest {
    /// Validates raw request fields and normalizes optional language/prompt text.
    pub fn new(
        audio_bytes: Vec<u8>,
        language: Option<String>,
        prompt: Option<String>,
    ) -> Result<Self, TranscriptionValidationError> {
        if audio_bytes.is_empty() {
            return Err(TranscriptionValidationError::EmptyAudio);
        }
        if audio_bytes.len() > MAXIMUM_AUDIO_UPLOAD_BYTES {
            return Err(TranscriptionValidationError::AudioTooLarge {
                byte_count: audio_bytes.len(),
                maximum_bytes: MAXIMUM_AUDIO_UPLOAD_BYTES,
            });
        }
        let normalized_language = normalize_language(language)?;
        let normalized_prompt = normalize_prompt(prompt)?;
        Ok(Self {
            audio_bytes,
            language: normalized_language,
            prompt: normalized_prompt,
        })
    }
}

fn normalize_language(
    language: Option<String>,
) -> Result<Option<String>, TranscriptionValidationError> {
    let Some(raw_language) = language else {
        return Ok(None);
    };
    let trimmed_language = raw_language.trim();
    if trimmed_language.is_empty() {
        return Ok(None);
    }
    let is_valid_tag = trimmed_language.len() <= MAXIMUM_LANGUAGE_CODE_CHARACTERS
        && trimmed_language
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_');
    if !is_valid_tag {
        return Err(TranscriptionValidationError::InvalidLanguage {
            language: trimmed_language.to_owned(),
            maximum: MAXIMUM_LANGUAGE_CODE_CHARACTERS,
        });
    }
    Ok(Some(trimmed_language.to_ascii_lowercase()))
}

fn normalize_prompt(
    prompt: Option<String>,
) -> Result<Option<String>, TranscriptionValidationError> {
    let Some(raw_prompt) = prompt else {
        return Ok(None);
    };
    let trimmed_prompt = raw_prompt.trim();
    if trimmed_prompt.is_empty() {
        return Ok(None);
    }
    if trimmed_prompt.chars().count() > MAXIMUM_PROMPT_CHARACTERS {
        return Err(TranscriptionValidationError::PromptTooLong {
            maximum_characters: MAXIMUM_PROMPT_CHARACTERS,
        });
    }
    Ok(Some(trimmed_prompt.to_owned()))
}

#[cfg(test)]
#[path = "transcription_request_tests.rs"]
mod tests;
