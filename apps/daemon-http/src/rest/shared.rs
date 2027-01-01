//! Shared HTTP guards, request diagnostics, translation helpers, and SSE utilities.

pub mod chat_diagnostics;
pub mod chronological_instruction;
pub mod loopback_browser_guard;
pub mod reasoning_effort;
pub mod request_body_budget;
pub mod request_rejections;
pub mod sse_keep_alive;
pub mod tool_result_images;
