//! The Whisper speech-recognition family on MLX (issue #3239).
//!
//! Serves HuggingFace `WhisperForConditionalGeneration` checkpoints (such as
//! `openai/whisper-base` and `openai/whisper-large-v3-turbo`) through the
//! `TranscriptionEngine` seam in `speech`.

#[cfg(feature = "direct-mlx")]
mod audio_encoder;
#[cfg(feature = "direct-mlx")]
mod configuration;
#[cfg(feature = "direct-mlx")]
mod engine;
#[cfg(feature = "direct-mlx")]
mod mel_spectrogram;
#[cfg(feature = "direct-mlx")]
mod text_decoder;
#[cfg(feature = "direct-mlx")]
mod transformer_layers;

#[cfg(feature = "direct-mlx")]
pub use engine::{WhisperTranscriptionEngine, WhisperTranscriptionFamily};
