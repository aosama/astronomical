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

#[test]
fn should_handle_lf_headers_with_crlf_binary_payload_and_quoted_semicolons() {
    // Binary payload contains both `\r\n\r\n` and bare `--astro-bin` mid-stream.
    let binary_wav = b"RIFF\x00\x01\r\n\r\n--astro-bin-mid-stream\xFF\x80";
    let mut body = Vec::new();
    body.extend_from_slice(b"--astro-bin\n");
    body.extend_from_slice(
        b"Content-Disposition: form-data; filename=\"note;1.wav\"; name=\"file\"\n\n",
    );
    body.extend_from_slice(binary_wav);
    body.extend_from_slice(b"\n--astro-bin--\n");

    let parsed = parse_openai_transcription_multipart(
        "multipart/form-data; boundary=astro-bin",
        &body,
    )
    .expect(
        "LF headers with binary CRLF+boundary bytes and quoted semicolon filename should parse",
    );
    assert_eq!(parsed.request.audio_bytes, binary_wav);
}

#[test]
fn should_reject_duplicate_fields_nonzero_temperature_and_streaming() {
    let boundary = "b2";
    let duplicate_model = build_multipart_body(
        boundary,
        &[
            ("model", None, b"whisper-base"),
            ("model", None, b"whisper-large-v3-turbo"),
            ("file", Some("clip.wav"), b"RIFF1234"),
        ],
    );
    assert_eq!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b2", &duplicate_model),
        Err(OpenAiTranscriptionRequestError::DuplicateField {
            field_name: "model".to_owned(),
        })
    );

    let nonzero_temp = build_multipart_body(
        boundary,
        &[
            ("file", Some("clip.wav"), b"RIFF1234"),
            ("temperature", None, b"0.4"),
        ],
    );
    assert_eq!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b2", &nonzero_temp),
        Err(OpenAiTranscriptionRequestError::UnsupportedTemperature)
    );

    let streaming = build_multipart_body(
        boundary,
        &[
            ("file", Some("clip.wav"), b"RIFF1234"),
            ("stream", None, b"true"),
        ],
    );
    assert_eq!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b2", &streaming),
        Err(OpenAiTranscriptionRequestError::UnsupportedStreaming)
    );

    let invalid_stream = build_multipart_body(
        boundary,
        &[
            ("file", Some("clip.wav"), b"RIFF1234"),
            ("stream", None, b"maybe"),
        ],
    );
    assert_eq!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b2", &invalid_stream),
        Err(OpenAiTranscriptionRequestError::InvalidStream)
    );

    let stream_false = build_multipart_body(
        boundary,
        &[
            ("file", Some("clip.wav"), b"RIFF1234"),
            ("stream", None, b"false"),
        ],
    );
    assert!(
        parse_openai_transcription_multipart("multipart/form-data; boundary=b2", &stream_false)
            .is_ok()
    );
}
