//! Shared HTTP guards, request diagnostics, translation helpers, and SSE utilities.

pub(crate) mod chat_diagnostics;
pub(crate) mod chronological_instruction;
pub(crate) mod loopback_browser_guard;
pub(crate) mod reasoning_effort;
pub(crate) mod request_body_budget;
pub(crate) mod request_rejections;
pub(crate) mod sse_keep_alive;
pub(crate) mod tool_result_images;

#[cfg(test)]
mod chat_diagnostics_tests;
