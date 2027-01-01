//! The Anthropic-compatible surface (issue #890): `POST /v1/messages` and
//! `POST /v1/messages/count_tokens` for Messages-protocol agents such as
//! Claude Code, plus the pure translation,
//! assembly, and streaming-encoding logic it uses. Generation runs on the
//! same worker path as the OpenAI-compatible surface.

pub mod count_tokens_endpoint;
pub mod messages_assembly;
pub mod messages_endpoint;
pub mod messages_errors;
pub mod messages_sse_response;
pub mod messages_stream;
pub mod messages_translation;
