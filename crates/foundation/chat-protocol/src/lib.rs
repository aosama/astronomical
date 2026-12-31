//! Hardware-neutral chat-protocol primitives shared across GPU (`direct-mlx`)
//! and pure Apple Neural Engine (`bonsai-ane`) text families (issue #3376).
//!
//! Keeps UTF-8 token streaming, `<think>` / `<tool_call>` channel splitting,
//! Qwen XML/JSON tool-call parsing and history serialization, Jinja
//! `cache_control` pinned-prefix breakpoint resolution, chat request-limit
//! validation, and `astro_ssd_prompt_cache` prefill stop planning in one
//! MLX-free, Core ML-free foundation crate.

mod chat_template;
pub mod pinned_breakpoints;
pub mod prefill_stops;
mod python_json;
pub mod reply_stream;
pub mod request_limits;
pub mod tiktoken_bpe;
pub mod tool_calls;
pub mod utf8_stream;

#[cfg(test)]
pub(crate) mod test_support;

pub use chat_template::ChatTemplate;
pub use pinned_breakpoints::{
    PinnedBreakpointInputs, TemplateChatMessage, expand_image_pad_tokens,
    resolve_pinned_prefix_token_offsets,
};
pub use prefill_stops::{
    count_image_pad_tokens, next_prefill_stop_position, plan_prefill_stop_positions,
};
pub use python_json::to_python_json;
pub use reply_stream::TagDelimitedReplyReader;
pub use request_limits::{
    ChatRequestLimits, read_eos_token_ids, ready_chat_worker_event,
    resolve_effective_output_token_budget, validate_context_window,
    validate_unstructured_chat_request_limits,
};
pub use tiktoken_bpe::{TiktokenBpe, TiktokenBpeError};
pub use tool_calls::{
    DeclaredToolSchemas, build_template_assistant_tool_calls, build_template_tools,
    parse_tool_call_body,
};
pub use utf8_stream::{IncrementalUtf8TokenStream, StrictUtf8StreamError, safe_decoded_suffix};
