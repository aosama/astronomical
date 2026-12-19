//! The speech-to-text contract shared across the daemon, IPC wire, worker, and
//! speech recognition model families.

pub mod transcription_failure;
pub mod transcription_request;
pub mod wav_decoder;

pub use transcription_failure::TranscriptionFailure;
pub use transcription_request::{
    MAXIMUM_AUDIO_UPLOAD_BYTES, MAXIMUM_PROMPT_CHARACTERS, TranscriptionRequest,
    TranscriptionResponseFormat, TranscriptionValidationError,
};
pub use wav_decoder::{
    DecodedMonoAudio, WHISPER_TARGET_SAMPLE_RATE_HERTZ, WavDecodingError, decode_wav_to_mono_f32,
    resample_mono_audio, resample_mono_to_16khz,
};
