//! OpenAI-compatible `POST /v1/audio/transcriptions` multipart request parser
//! and JSON response DTO.
//!
//! Parsed directly in pure Rust so the daemon needs no extra third-party
//! multipart crates and enforces exact field bounds before queue admission.

use serde::Serialize;
use thiserror::Error;
use transcription_contract::{
    TranscriptionRequest, TranscriptionResponseFormat, TranscriptionValidationError,
};

use crate::multipart_form_data::{extract_multipart_boundary, split_multipart_parts};

/// Validated parts extracted from a `multipart/form-data` transcription request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiTranscriptionRequestParts {
    /// Optional model name; when omitted the daemon selects the installed
    /// transcription model.
    pub model: Option<String>,
    pub request: TranscriptionRequest,
    pub response_format: TranscriptionResponseFormat,
}

/// OpenAI JSON response body for `POST /v1/audio/transcriptions`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct OpenAiTranscriptionResponse {
    pub text: String,
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum OpenAiTranscriptionRequestError {
    #[error("Content-Type must be `multipart/form-data` with a boundary parameter")]
    MissingMultipartBoundary,
    #[error("multipart body is malformed or missing its closing boundary")]
    MalformedMultipartBody,
    #[error("multipart form field `{field_name}` must not appear more than once")]
    DuplicateField { field_name: String },
    #[error("multipart form field `{field_name}` must be valid UTF-8 text")]
    InvalidUtf8Field { field_name: String },
    #[error("multipart request must include a non-empty `file` audio part")]
    MissingAudioFile,
    #[error("`temperature` must be a finite number between 0.0 and 1.0")]
    InvalidTemperature,
    #[error("non-zero `temperature` is not supported; greedy decoding requires `temperature=0`")]
    UnsupportedTemperature,
    #[error("streaming transcription (`stream=true`) is not supported")]
    UnsupportedStreaming,
    #[error("`stream` must be a boolean (`false` or `true`)")]
    InvalidStream,
    #[error(transparent)]
    Validation(#[from] TranscriptionValidationError),
}

#[derive(Default)]
struct ParsedMultipartFields {
    file_bytes: Option<Vec<u8>>,
    model: Option<Option<String>>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: Option<TranscriptionResponseFormat>,
    has_temperature: bool,
    has_stream: bool,
}

/// Parses an OpenAI `POST /v1/audio/transcriptions` `multipart/form-data` body.
pub fn parse_openai_transcription_multipart(
    content_type_header: &str,
    body_bytes: &[u8],
) -> Result<OpenAiTranscriptionRequestParts, OpenAiTranscriptionRequestError> {
    let boundary = extract_multipart_boundary(content_type_header)
        .ok_or(OpenAiTranscriptionRequestError::MissingMultipartBoundary)?;
    let parts = split_multipart_parts(body_bytes, &boundary)
        .ok_or(OpenAiTranscriptionRequestError::MalformedMultipartBody)?;
    let mut parsed_fields = ParsedMultipartFields::default();
    for (field_name, payload) in parts {
        apply_multipart_field(&mut parsed_fields, &field_name, payload)?;
    }
    let audio_bytes = parsed_fields
        .file_bytes
        .ok_or(OpenAiTranscriptionRequestError::MissingAudioFile)?;
    let request =
        TranscriptionRequest::new(audio_bytes, parsed_fields.language, parsed_fields.prompt)?;
    Ok(OpenAiTranscriptionRequestParts {
        model: parsed_fields.model.flatten(),
        request,
        response_format: parsed_fields
            .response_format
            .unwrap_or(TranscriptionResponseFormat::Json),
    })
}

fn apply_multipart_field(
    parsed_fields: &mut ParsedMultipartFields,
    field_name: &str,
    payload: &[u8],
) -> Result<(), OpenAiTranscriptionRequestError> {
    match field_name {
        "file" => apply_audio_file_field(parsed_fields, payload),
        "model" | "language" | "prompt" | "response_format" => {
            apply_text_metadata_field(parsed_fields, field_name, payload)
        }
        "temperature" | "stream" => {
            apply_decoding_option_field(parsed_fields, field_name, payload)
        }
        // Ignore non-conflicting OpenAI extension fields (e.g. timestamp_granularities).
        _ => Ok(()),
    }
}

fn apply_audio_file_field(
    parsed_fields: &mut ParsedMultipartFields,
    payload: &[u8],
) -> Result<(), OpenAiTranscriptionRequestError> {
    if parsed_fields.file_bytes.is_some() {
        return Err(duplicate_field_error("file"));
    }
    parsed_fields.file_bytes = Some(payload.to_vec());
    Ok(())
}

fn apply_text_metadata_field(
    parsed_fields: &mut ParsedMultipartFields,
    field_name: &str,
    payload: &[u8],
) -> Result<(), OpenAiTranscriptionRequestError> {
    let field_text = decode_utf8_field(field_name, payload)?;
    match field_name {
        "model" => {
            let trimmed = field_text.trim();
            set_unique_field(
                &mut parsed_fields.model,
                "model",
                (!trimmed.is_empty()).then(|| trimmed.to_owned()),
            )
        }
        "language" => set_unique_field(&mut parsed_fields.language, "language", field_text),
        "prompt" => set_unique_field(&mut parsed_fields.prompt, "prompt", field_text),
        "response_format" => {
            let parsed_format = TranscriptionResponseFormat::parse(&field_text)?;
            set_unique_field(
                &mut parsed_fields.response_format,
                "response_format",
                parsed_format,
            )
        }
        _ => Ok(()),
    }
}

fn apply_decoding_option_field(
    parsed_fields: &mut ParsedMultipartFields,
    field_name: &str,
    payload: &[u8],
) -> Result<(), OpenAiTranscriptionRequestError> {
    let flag_slot = if field_name == "temperature" {
        &mut parsed_fields.has_temperature
    } else {
        &mut parsed_fields.has_stream
    };
    if *flag_slot {
        return Err(duplicate_field_error(field_name));
    }
    *flag_slot = true;
    if field_name == "temperature" {
        validate_temperature_field(payload)
    } else {
        validate_stream_field(payload)
    }
}

fn set_unique_field<T>(
    slot: &mut Option<T>,
    field_name: &str,
    field_value: T,
) -> Result<(), OpenAiTranscriptionRequestError> {
    if slot.is_some() {
        return Err(duplicate_field_error(field_name));
    }
    *slot = Some(field_value);
    Ok(())
}

fn duplicate_field_error(field_name: &str) -> OpenAiTranscriptionRequestError {
    OpenAiTranscriptionRequestError::DuplicateField {
        field_name: field_name.to_owned(),
    }
}

fn validate_temperature_field(payload: &[u8]) -> Result<(), OpenAiTranscriptionRequestError> {
    let raw_temp = decode_utf8_field("temperature", payload)?;
    let parsed: f32 = raw_temp
        .trim()
        .parse()
        .map_err(|_| OpenAiTranscriptionRequestError::InvalidTemperature)?;
    if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
        return Err(OpenAiTranscriptionRequestError::InvalidTemperature);
    }
    if parsed != 0.0 {
        return Err(OpenAiTranscriptionRequestError::UnsupportedTemperature);
    }
    Ok(())
}

fn validate_stream_field(payload: &[u8]) -> Result<(), OpenAiTranscriptionRequestError> {
    let raw_stream = decode_utf8_field("stream", payload)?;
    let normalized = raw_stream.trim();
    if normalized.eq_ignore_ascii_case("true") || normalized == "1" {
        return Err(OpenAiTranscriptionRequestError::UnsupportedStreaming);
    }
    if normalized.is_empty() || normalized.eq_ignore_ascii_case("false") || normalized == "0" {
        return Ok(());
    }
    Err(OpenAiTranscriptionRequestError::InvalidStream)
}

fn decode_utf8_field(
    field_name: &str,
    payload: &[u8],
) -> Result<String, OpenAiTranscriptionRequestError> {
    std::str::from_utf8(payload)
        .map(str::to_owned)
        .map_err(|_| OpenAiTranscriptionRequestError::InvalidUtf8Field {
            field_name: field_name.to_owned(),
        })
}

#[cfg(test)]
#[path = "openai_transcription_request_tests.rs"]
mod tests;
