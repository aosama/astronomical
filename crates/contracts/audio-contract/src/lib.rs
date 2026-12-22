//! The audio contracts shared across the CLI, REST surface, daemon, IPC wire,
//! worker, and speech/transcription model families:
//! - text-to-speech requests, failure reasons, voice rules, and PCM/WAV encoding;
//! - speech-to-text transcription requests, failure reasons, and WAV decoding/resampling.

mod audio_format;
mod pcm16;
mod speech_failure;
mod speech_request;
pub mod transcription_failure;
pub mod transcription_request;
mod voice_and_pace_refusals;
mod voice_name;
mod wav_container;
pub mod wav_decoder;

pub use audio_format::AudioFormat;
pub use pcm16::pcm16_bytes;
pub use speech_failure::{SpeechFailure, bounded_failure_reason};
pub use speech_request::{
    FASTEST_SPEED, MAXIMUM_SPEECH_INPUT_CHARACTERS, SLOWEST_SPEED, SpeechRequest,
};
pub use transcription_failure::TranscriptionFailure;
pub use transcription_request::{
    MAXIMUM_AUDIO_UPLOAD_BYTES, MAXIMUM_PROMPT_CHARACTERS, TranscriptionRequest,
    TranscriptionResponseFormat, TranscriptionValidationError,
};
pub use voice_and_pace_refusals::{NATURAL_PACE_ONLY_REASON, unknown_voice_reason};
pub use voice_name::is_plain_voice_name;
pub use wav_container::{WavEncodingError, wav_bytes, wav_bytes_from_pcm16};
pub use wav_decoder::{
    DecodedMonoAudio, WHISPER_TARGET_SAMPLE_RATE_HERTZ, WavDecodingError, decode_wav_to_mono_f32,
    resample_mono_audio, resample_mono_to_16khz,
};
