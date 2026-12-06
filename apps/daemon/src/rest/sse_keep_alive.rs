//! Server-Sent Events keep-alive policy shared across streaming REST surfaces.

use std::time::Duration;

use axum::response::sse::KeepAlive;

/// Interval between SSE comment heartbeats (`: keep-alive\n\n`) while an active
/// generation is busy prefilling a long prompt, encoding images, or lazily
/// compiling Neural Engine buckets before its first token arrives. Five seconds
/// stays well below client stall watchdogs while adding negligible wire noise.
pub(crate) const SSE_KEEP_ALIVE_INTERVAL_SECONDS: u64 = 5;

pub(crate) fn chat_stream_keep_alive() -> KeepAlive {
    KeepAlive::new()
        .interval(Duration::from_secs(SSE_KEEP_ALIVE_INTERVAL_SECONDS))
        .text("keep-alive")
}
