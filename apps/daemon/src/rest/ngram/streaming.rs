//! Opt-in NDJSON (`application/x-ndjson`) live progress streaming for long-running
//! `/v1/ngram/*` operations so N-Gram Studio renders real-time progress bars, elapsed
//! timers, live step messages, and structured errors instead of blocking silently.

use std::convert::Infallible;
use std::future::Future;
use std::time::Instant;

use axum::{
    body::Body,
    http::{StatusCode, header},
    response::Response,
};
use bytes::Bytes;
use futures_util::stream;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::mpsc;

pub(crate) const NDJSON_CONTENT_TYPE: &str = "application/x-ndjson; charset=utf-8";
const STREAM_CHANNEL_CAPACITY: usize = 64;

/// Non-blocking emitter for `progress`, `result`, and `error` NDJSON frames.
#[derive(Clone)]
pub(crate) struct NgramStreamEmitter {
    sender: mpsc::Sender<Bytes>,
    started_at: Instant,
}

impl NgramStreamEmitter {
    /// Queues one live progress frame without blocking synchronous callbacks.
    pub(crate) fn emit_progress(&self, message: impl Into<String>) {
        let frame = serde_json::json!({
            "type": "progress",
            "message": message.into(),
            "elapsed_ms": self.elapsed_ms(),
        });
        let _ = self.sender.try_send(encode_ndjson_line(&frame));
    }

    /// Sends the terminal `result` frame asynchronously so it is never dropped under backpressure.
    pub(crate) async fn emit_result<T: Serialize>(&self, payload: &T) {
        let data = serde_json::to_value(payload).unwrap_or(Value::Null);
        let frame = serde_json::json!({
            "type": "result",
            "data": data,
            "elapsed_ms": self.elapsed_ms(),
        });
        let _ = self.sender.send(encode_ndjson_line(&frame)).await;
    }

    /// Sends a terminal `error` frame with its semantic HTTP status code and user-facing message.
    pub(crate) async fn emit_error(&self, status: StatusCode, message: impl Into<String>) {
        let frame = serde_json::json!({
            "type": "error",
            "status": status.as_u16(),
            "error": message.into(),
            "elapsed_ms": self.elapsed_ms(),
        });
        let _ = self.sender.send(encode_ndjson_line(&frame)).await;
    }

    /// Resolves as soon as the HTTP response body stream is dropped (client disconnect).
    pub(crate) async fn closed(&self) {
        self.sender.closed().await;
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

/// Spawns `producer` and streams its emitted NDJSON frames immediately with `no-store` caching.
pub(crate) fn spawn_ndjson_response<F, Fut>(producer: F) -> Response
where
    F: FnOnce(NgramStreamEmitter) -> Fut + Send + 'static,
    Fut: Future<Output = ()> + Send + 'static,
{
    let (sender, receiver) = mpsc::channel::<Bytes>(STREAM_CHANNEL_CAPACITY);
    let emitter = NgramStreamEmitter {
        sender,
        started_at: Instant::now(),
    };
    tokio::spawn(producer(emitter));
    let byte_stream = stream::unfold(receiver, |mut rx| async move {
        rx.recv()
            .await
            .map(|chunk| (Ok::<Bytes, Infallible>(chunk), rx))
    });
    let mut response = Response::new(Body::from_stream(byte_stream));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        header::HeaderValue::from_static(NDJSON_CONTENT_TYPE),
    );
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    response
}

fn encode_ndjson_line(value: &Value) -> Bytes {
    let mut line = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_owned());
    line.push('\n');
    Bytes::from(line)
}
