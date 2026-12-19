use transcription_contract::TranscriptionFailure;

use super::{TranscriptionCommand, WorkerTranscriptionCapabilities};
use crate::RequestId;

#[test]
fn should_round_trip_transcription_command_and_validate_audio_at_worker_boundary() {
    let command = TranscriptionCommand {
        request_id: RequestId::new(7),
        model: "whisper-base".to_owned(),
        audio_bytes: b"RIFFdemo".to_vec(),
        language: Some("EN".to_owned()),
        prompt: Some("Astronomical".to_owned()),
    };
    let encoded = serde_json::to_string(&command).expect("serialize command");
    let decoded: TranscriptionCommand = serde_json::from_str(&encoded).expect("deserialize");
    assert_eq!(decoded, command);

    let validated = decoded.validated_request().expect("valid request");
    assert_eq!(validated.language.as_deref(), Some("en"));
    assert_eq!(validated.prompt.as_deref(), Some("Astronomical"));
    assert_eq!(validated.audio_bytes, b"RIFFdemo");
}

#[test]
fn should_reject_empty_model_or_empty_audio_in_transcription_command() {
    let empty_model = TranscriptionCommand {
        request_id: RequestId::new(1),
        model: "   ".to_owned(),
        audio_bytes: vec![1, 2, 3],
        language: None,
        prompt: None,
    };
    assert!(matches!(
        empty_model.validated_request(),
        Err(TranscriptionFailure::InvalidRequest { .. })
    ));

    let empty_audio = TranscriptionCommand {
        request_id: RequestId::new(2),
        model: "whisper-base".to_owned(),
        audio_bytes: Vec::new(),
        language: None,
        prompt: None,
    };
    assert!(matches!(
        empty_audio.validated_request(),
        Err(TranscriptionFailure::InvalidRequest { .. })
    ));

    let caps = WorkerTranscriptionCapabilities {
        is_multilingual: true,
    };
    let encoded = serde_json::to_string(&caps).expect("serialize capabilities");
    let decoded: WorkerTranscriptionCapabilities =
        serde_json::from_str(&encoded).expect("deserialize capabilities");
    assert_eq!(decoded, caps);
}
