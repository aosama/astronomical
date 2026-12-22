use super::{
    MAXIMUM_AUDIO_UPLOAD_BYTES, MAXIMUM_PROMPT_CHARACTERS, TranscriptionRequest,
    TranscriptionResponseFormat, TranscriptionValidationError,
};

#[test]
fn should_accept_valid_audio_and_normalize_optional_language_and_prompt() {
    let request = TranscriptionRequest::new(
        vec![1, 2, 3, 4],
        Some(" EN ".to_owned()),
        Some("  Astronomical dictation  ".to_owned()),
    )
    .expect("valid transcription request");
    assert_eq!(request.language.as_deref(), Some("en"));
    assert_eq!(request.prompt.as_deref(), Some("Astronomical dictation"));
}

#[test]
fn should_treat_blank_optional_language_and_prompt_as_absent() {
    let request = TranscriptionRequest::new(
        vec![0; 16],
        Some("   ".to_owned()),
        Some("\n\t ".to_owned()),
    )
    .expect("blank optionals normalize to None");
    assert_eq!(request.language, None);
    assert_eq!(request.prompt, None);
}

#[test]
fn should_reject_empty_and_oversized_audio_uploads() {
    assert_eq!(
        TranscriptionRequest::new(Vec::new(), None, None),
        Err(TranscriptionValidationError::EmptyAudio)
    );
    let oversized_audio = vec![0u8; MAXIMUM_AUDIO_UPLOAD_BYTES + 1];
    assert_eq!(
        TranscriptionRequest::new(oversized_audio, None, None),
        Err(TranscriptionValidationError::AudioTooLarge {
            byte_count: MAXIMUM_AUDIO_UPLOAD_BYTES + 1,
            maximum_bytes: MAXIMUM_AUDIO_UPLOAD_BYTES,
        })
    );
}

#[test]
fn should_reject_invalid_language_tags_and_overlong_prompts() {
    assert!(matches!(
        TranscriptionRequest::new(vec![1], Some("en/../../etc".to_owned()), None),
        Err(TranscriptionValidationError::InvalidLanguage { .. })
    ));
    let overlong_prompt = "a".repeat(MAXIMUM_PROMPT_CHARACTERS + 1);
    assert_eq!(
        TranscriptionRequest::new(vec![1], None, Some(overlong_prompt)),
        Err(TranscriptionValidationError::PromptTooLong {
            maximum_characters: MAXIMUM_PROMPT_CHARACTERS,
        })
    );
}

#[test]
fn should_parse_supported_response_formats_and_reject_unknown_ones() {
    assert_eq!(
        TranscriptionResponseFormat::parse("json"),
        Ok(TranscriptionResponseFormat::Json)
    );
    assert_eq!(
        TranscriptionResponseFormat::parse(" text "),
        Ok(TranscriptionResponseFormat::Text)
    );
    assert_eq!(
        TranscriptionResponseFormat::parse("srt"),
        Err(TranscriptionValidationError::UnsupportedResponseFormat {
            format: "srt".to_owned()
        })
    );
}
