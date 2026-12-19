use transcription_contract::{TranscriptionResponseFormat, TranscriptionValidationError};

use super::{OpenAiTranscriptionRequestError, parse_openai_transcription_multipart};

fn build_multipart_body(boundary: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, filename, payload) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        match filename {
            Some(file_label) => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{name}\"; filename=\"{file_label}\"\r\nContent-Type: audio/wav\r\n\r\n"
                )
                .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            ),
        }
        body.extend_from_slice(payload);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

#[test]
fn should_parse_valid_multipart_transcription_request_with_binary_wav_and_optional_fields() {
    let boundary = "AstroBoundary7MA4YWxkTrZu0gW";
    let binary_wav = [0x52, 0x49, 0x46, 0x46, 0x00, 0xFF, 0x80, 0x7F];
    let body = build_multipart_body(
        boundary,
        &[
            ("model", None, b"whisper-base"),
            ("language", None, b"en"),
            ("prompt", None, b"Astronomical"),
            ("response_format", None, b"text"),
            ("temperature", None, b"0.0"),
            ("file", Some("dictation.wav"), &binary_wav),
        ],
    );
    let content_type = format!("multipart/form-data; boundary=\"{boundary}\"");
    let parsed = parse_openai_transcription_multipart(&content_type, &body)
        .expect("parse valid multipart transcription request");
    assert_eq!(parsed.model.as_deref(), Some("whisper-base"));
    assert_eq!(parsed.request.audio_bytes, binary_wav);
    assert_eq!(parsed.request.language.as_deref(), Some("en"));
    assert_eq!(parsed.request.prompt.as_deref(), Some("Astronomical"));
    assert_eq!(parsed.response_format, TranscriptionResponseFormat::Text);
}

#[test]
fn should_default_response_format_to_json_and_allow_omitted_model() {
    let boundary = "simple-boundary";
    let body = build_multipart_body(boundary, &[("file", Some("clip.wav"), b"RIFF1234")]);
    let parsed = parse_openai_transcription_multipart(
        "multipart/form-data; boundary=simple-boundary",
        &body,
    )
    .expect("parse minimal multipart request");
    assert_eq!(parsed.model, None);
    assert_eq!(parsed.response_format, TranscriptionResponseFormat::Json);
}

#[test]
fn should_reject_missing_boundary_missing_file_empty_audio_and_invalid_temperature() {
    assert_eq!(
        parse_openai_transcription_multipart("application/json", b"{}"),
        Err(OpenAiTranscriptionRequestError::MissingMultipartBoundary)
    );
    let boundary = "b1";
    let no_file = build_multipart_body(boundary, &[("model", None, b"whisper-base")]);
    assert_eq!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b1", &no_file),
        Err(OpenAiTranscriptionRequestError::MissingAudioFile)
    );
    let empty_file = build_multipart_body(boundary, &[("file", Some("empty.wav"), b"")]);
    assert_eq!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b1", &empty_file),
        Err(OpenAiTranscriptionRequestError::Validation(
            TranscriptionValidationError::EmptyAudio
        ))
    );
    let bad_temp = build_multipart_body(
        boundary,
        &[
            ("file", Some("clip.wav"), b"RIFF1234"),
            ("temperature", None, b"2.5"),
        ],
    );
    assert_eq!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b1", &bad_temp),
        Err(OpenAiTranscriptionRequestError::InvalidTemperature)
    );
    // Truncated body missing closing `--boundary--`.
    assert_eq!(
        parse_openai_transcription_multipart(
            "multipart/form-data; boundary=b1",
            b"--b1\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nRIFF"
        ),
        Err(OpenAiTranscriptionRequestError::MalformedMultipartBody)
    );
}
