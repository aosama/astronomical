//! The OpenAI-compatible surface: endpoint wiring for chat, responses,
//! embeddings, image generation, and model listing, plus the pure
//! translation, assembly, and streaming-encoding logic those endpoints use.

pub mod chat_completion;
pub mod chat_endpoint;
pub mod chat_failure_wording;
pub mod chat_generation_admission;
pub mod chat_stream;
pub mod chat_translation;
pub mod embeddings_endpoint;
pub mod image_generation_endpoint;
pub mod models_endpoint;
pub mod responses_assembly;
pub mod responses_endpoint;
pub mod responses_stream;
pub mod responses_translation;
pub mod speech_endpoint;
pub mod transcription_endpoint;
