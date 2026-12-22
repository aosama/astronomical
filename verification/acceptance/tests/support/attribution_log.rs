//! Performance-attribution log readers and isolated-worker config helpers
//! shared by the expert-paging and paged-prefill journeys.

use std::fs;
use std::path::Path;

use futures_util::StreamExt;
use serde_json::Value;

use crate::support::openai_client::ChatCompletionStream;

/// Reads every JSONL entry from an isolated worker home's
/// `performance-attribution.jsonl` log.
#[allow(dead_code)]
pub(crate) fn read_all_attribution_reports(isolated_worker_home: &Path) -> Vec<Value> {
    let attribution_log_path = isolated_worker_home
        .join(".astronomical-dev")
        .join("logs")
        .join("performance-attribution.jsonl");
    let attribution_log_text = fs::read_to_string(attribution_log_path).unwrap_or_default();
    attribution_log_text
        .lines()
        .filter_map(|json_line| serde_json::from_str::<Value>(json_line).ok())
        .collect()
}

/// Reads every `report_kind == "generation"` entry from an isolated worker
/// home's `performance-attribution.jsonl` log.
#[allow(dead_code)]
pub(crate) fn read_generation_attribution_reports(isolated_worker_home: &Path) -> Vec<Value> {
    read_all_attribution_reports(isolated_worker_home)
        .into_iter()
        .filter(|attribution_report| attribution_report["report_kind"] == "generation")
        .collect()
}

/// Sums one named counter across every generation attribution report in the
/// isolated worker home's performance-attribution log.
#[allow(dead_code)]
pub(crate) fn generation_attribution_counter(
    isolated_worker_home: &Path,
    counter_identifier: &str,
) -> u64 {
    let attribution_log_path = isolated_worker_home
        .join(".astronomical-dev")
        .join("logs")
        .join("performance-attribution.jsonl");
    let attribution_log_text = fs::read_to_string(attribution_log_path)
        .expect("the completed request should flush performance attribution");
    attribution_log_text
        .lines()
        .filter_map(|json_line| serde_json::from_str::<Value>(json_line).ok())
        .filter(|attribution_report| attribution_report["report_kind"] == "generation")
        .flat_map(|attribution_report| {
            attribution_report["counters"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .filter(|counter_report| counter_report["counter"] == counter_identifier)
        .filter_map(|counter_report| counter_report["amount"].as_u64())
        .sum()
}

/// Returns all `phase == "prefill"` entries from `expert_streaming_source_summaries`.
#[allow(dead_code)]
pub(crate) fn prefill_source_summaries(generation_report: &Value) -> Vec<Value> {
    generation_report["expert_streaming_source_summaries"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|source_summary| source_summary["phase"] == "prefill")
        .cloned()
        .collect()
}

/// Sums `payload_byte_count` across all prefill expert-streaming source summaries.
#[allow(dead_code)]
pub(crate) fn prefill_streamed_bytes(generation_report: &Value) -> u64 {
    prefill_source_summaries(generation_report)
        .iter()
        .filter_map(|source_summary| source_summary["payload_byte_count"].as_u64())
        .sum()
}

/// Writes `configuration_document` to `<worker_home>/.astronomical-dev/config.json`.
#[allow(dead_code)]
pub(crate) fn write_isolated_worker_config(worker_home: &Path, configuration_document: &Value) {
    let state_directory = worker_home.join(".astronomical-dev");
    fs::create_dir_all(&state_directory).expect("the state directory should exist");
    fs::write(
        state_directory.join("config.json"),
        serde_json::to_vec_pretty(configuration_document)
            .expect("the configuration should serialize"),
    )
    .expect("the configuration should be written");
}

/// Drains a streaming chat completion, asserting no error chunk and a terminal finish reason.
#[allow(dead_code)]
pub(crate) async fn consume_completed_chat_stream(mut stream: ChatCompletionStream) {
    let mut finished = false;
    while let Some(fragment) = stream.next().await {
        let fragment = fragment.expect("the completion stream must not fail");
        assert!(fragment["error"].is_null(), "generation failed: {fragment}");
        for choice in fragment["choices"].as_array().into_iter().flatten() {
            finished |= matches!(choice["finish_reason"].as_str(), Some("stop" | "length"));
        }
    }
    assert!(finished, "the completion stream must carry a finish reason");
}
