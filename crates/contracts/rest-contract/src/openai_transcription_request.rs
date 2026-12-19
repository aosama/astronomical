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
    #[error("multipart form field `{field_name}` must be valid UTF-8 text")]
    InvalidUtf8Field { field_name: String },
    #[error("multipart request must include a non-empty `file` audio part")]
    MissingAudioFile,
    #[error("`temperature` must be a finite number between 0.0 and 1.0")]
    InvalidTemperature,
    #[error(transparent)]
    Validation(#[from] TranscriptionValidationError),
}

#[derive(Default)]
struct ParsedMultipartFields {
    file_bytes: Option<Vec<u8>>,
    model: Option<String>,
    language: Option<String>,
    prompt: Option<String>,
    response_format: Option<TranscriptionResponseFormat>,
}

/// Parses an OpenAI `POST /v1/audio/transcriptions` `multipart/form-data` body.
pub fn parse_openai_transcription_multipart(
    content_type_header: &str,
    body_bytes: &[u8],
) -> Result<OpenAiTranscriptionRequestParts, OpenAiTranscriptionRequestError> {
    let boundary = extract_multipart_boundary(content_type_header)
        .ok_or(OpenAiTranscriptionRequestError::MissingMultipartBoundary)?;
    let parts = split_multipart_parts(body_bytes, &boundary)?;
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
        model: parsed_fields.model,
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
        "file" => parsed_fields.file_bytes = Some(payload.to_vec()),
        "model" => parsed_fields.model = parse_optional_model_field(payload)?,
        "language" => parsed_fields.language = Some(decode_utf8_field("language", payload)?),
        "prompt" => parsed_fields.prompt = Some(decode_utf8_field("prompt", payload)?),
        "response_format" => {
            let format_text = decode_utf8_field("response_format", payload)?;
            parsed_fields.response_format = Some(TranscriptionResponseFormat::parse(&format_text)?);
        }
        "temperature" => validate_temperature_field(payload)?,
        // Ignore unknown OpenAI extension fields (e.g. timestamp_granularities) cleanly.
        _ => {}
    }
    Ok(())
}

fn parse_optional_model_field(
    payload: &[u8],
) -> Result<Option<String>, OpenAiTranscriptionRequestError> {
    let text = decode_utf8_field("model", payload)?;
    let trimmed = text.trim();
    Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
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
    Ok(())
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

fn extract_multipart_boundary(content_type_header: &str) -> Option<String> {
    let mut segments = content_type_header.split(';');
    let media_type = segments.next()?.trim();
    if !media_type.eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    for parameter in segments {
        let Some((key, raw_value)) = parameter.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("boundary") {
            let trimmed = raw_value.trim().trim_matches('"');
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn split_multipart_parts<'body>(
    body_bytes: &'body [u8],
    boundary: &str,
) -> Result<Vec<(String, &'body [u8])>, OpenAiTranscriptionRequestError> {
    let delimiter = format!("--{boundary}").into_bytes();
    let mut cursor = find_subslice(body_bytes, &delimiter)
        .ok_or(OpenAiTranscriptionRequestError::MalformedMultipartBody)?
        + delimiter.len();
    let mut extracted_parts = Vec::new();
    let mut saw_closing_boundary = false;

    while cursor < body_bytes.len() {
        if body_bytes[cursor..].starts_with(b"--") {
            saw_closing_boundary = true;
            break;
        }
        cursor = skip_line_ending(body_bytes, cursor)
            .ok_or(OpenAiTranscriptionRequestError::MalformedMultipartBody)?;
        let next_delimiter_offset = find_subslice(&body_bytes[cursor..], &delimiter)
            .ok_or(OpenAiTranscriptionRequestError::MalformedMultipartBody)?;
        let part_slice =
            strip_trailing_line_ending(&body_bytes[cursor..cursor + next_delimiter_offset]);
        if let Some((field_name, payload)) = parse_single_part(part_slice)? {
            extracted_parts.push((field_name, payload));
        }
        cursor += next_delimiter_offset + delimiter.len();
    }

    if !saw_closing_boundary {
        return Err(OpenAiTranscriptionRequestError::MalformedMultipartBody);
    }
    Ok(extracted_parts)
}

fn parse_single_part(
    part_bytes: &[u8],
) -> Result<Option<(String, &[u8])>, OpenAiTranscriptionRequestError> {
    let (header_bytes, payload) = if let Some(offset) = find_subslice(part_bytes, b"\r\n\r\n") {
        (&part_bytes[..offset], &part_bytes[offset + 4..])
    } else if let Some(offset) = find_subslice(part_bytes, b"\n\n") {
        (&part_bytes[..offset], &part_bytes[offset + 2..])
    } else {
        return Err(OpenAiTranscriptionRequestError::MalformedMultipartBody);
    };
    let header_text = std::str::from_utf8(header_bytes)
        .map_err(|_| OpenAiTranscriptionRequestError::MalformedMultipartBody)?;
    for line in header_text.lines() {
        let Some((header_name, header_value)) = line.split_once(':') else {
            continue;
        };
        if header_name
            .trim()
            .eq_ignore_ascii_case("content-disposition")
            && let Some(field_name) = extract_disposition_name(header_value)
        {
            return Ok(Some((field_name, payload)));
        }
    }
    Ok(None)
}

fn extract_disposition_name(header_value: &str) -> Option<String> {
    for parameter in header_value.split(';') {
        let Some((key, raw_value)) = parameter.split_once('=') else {
            continue;
        };
        if key.trim().eq_ignore_ascii_case("name") {
            let trimmed = raw_value.trim().trim_matches('"');
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

fn skip_line_ending(bytes: &[u8], offset: usize) -> Option<usize> {
    if bytes[offset..].starts_with(b"\r\n") {
        Some(offset + 2)
    } else if bytes[offset..].starts_with(b"\n") {
        Some(offset + 1)
    } else {
        None
    }
}

fn strip_trailing_line_ending(bytes: &[u8]) -> &[u8] {
    if let Some(stripped) = bytes.strip_suffix(b"\r\n") {
        stripped
    } else if let Some(stripped) = bytes.strip_suffix(b"\n") {
        stripped
    } else {
        bytes
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(test)]
#[path = "openai_transcription_request_tests.rs"]
mod tests;
