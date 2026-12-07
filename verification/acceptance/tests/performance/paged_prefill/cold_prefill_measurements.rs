//! Cold prompt-processing measurements for representative summarization workloads.

use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use astronomical_daemon::{
    ChatGenerationExecutor, ChatGenerationStreamEvent, GenerationPerformanceLog,
    ResolvedRuntimeConfigResolver, WorkerHandle, WorkerHealthStatus,
};
use astronomical_inference_worker::worker_startup;
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice, RequestId,
};
use serde_json::json;
use serial_test::serial;
use tokio::time::{Instant, interval, sleep, timeout};

use crate::performance_measurement::model_process_metrics::{
    find_worker_process_id, measure_worker_physical_footprint,
};

const BENCHMARK_TIMEOUT: Duration = Duration::from_secs(60);
const DOCUMENT_WORD_COUNT: usize = 5_000;
const FIXED_BENCHMARK_PREFILL_CHUNK_TOKENS: u32 = 2_048;
const MAXIMUM_SUMMARY_TOKENS: u16 = 2_000;
fn model_id() -> &'static str {
    crate::support::large_sparse_moe_streaming_model_id()
}
const READY_ATTEMPT_LIMIT: u8 = 70;
const SOURCE_DOCUMENT_FIXTURE: &str =
    include_str!("../../fixtures/model_metrics_5000_romeo_and_juliet_words.txt");
const FIFTY_THOUSAND_WORD_SCALING_FIXTURE: &str =
    include_str!("../../fixtures/model_metrics_50000_romeo_and_juliet_words.txt");

struct StreamingMeasurement {
    request_started_at: Instant,
    first_output_at: Instant,
    response_completed_at: Instant,
    completion_token_count: u64,
    astro_ssd_prompt_cache_restored_token_count: u64,
    generated_text: String,
    maximum_prefill_mlx_active_memory_bytes: Option<u64>,
    maximum_prefill_mlx_buffer_cache_bytes: Option<u64>,
    maximum_prefill_mlx_peak_memory_bytes: Option<u64>,
    prompt_token_count: u64,
}

struct ColdPrefillMeasurementCase {
    instruction: &'static str,
    maximum_output_tokens: u16,
    source_document: &'static str,
    source_word_count: usize,
    should_require_three_paragraphs: bool,
}

#[test]
fn should_keep_static_metrics_fixture_at_exactly_five_thousand_words() {
    assert_eq!(
        static_source_document(SOURCE_DOCUMENT_FIXTURE)
            .split_whitespace()
            .count(),
        DOCUMENT_WORD_COUNT
    );
}

#[test]
fn should_keep_the_scaling_fixture_at_exactly_fifty_thousand_words() {
    assert_eq!(
        FIFTY_THOUSAND_WORD_SCALING_FIXTURE
            .split_whitespace()
            .count(),
        50_000
    );
}

#[test]
fn should_configure_fixed_prompt_processing_chunks_for_summary_metrics_worker() {
    let (isolated_worker_home, _worker_executable_path) =
        isolated_astro_ssd_prompt_cache_worker_launcher(
            Path::new("/bin/true"),
            Path::new("/tmp/model-artifact-measurement"),
        );
    let configuration_document_path = isolated_worker_home
        .path()
        .join(".astronomical-dev/config.json");
    let configuration_document: serde_json::Value = serde_json::from_slice(
        &fs::read(&configuration_document_path)
            .expect("the metrics worker config should be readable"),
    )
    .expect("the metrics worker config should be JSON");

    assert_eq!(
        configuration_document["chunking"]["prompt_processing_chunk_size_tokens"],
        FIXED_BENCHMARK_PREFILL_CHUNK_TOKENS,
        "summary metrics should use the fixed benchmark prefill chunk size"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "loads the Ornith model and benchmarks a 5,000-word paged-prefill summarization request"]
#[serial]
async fn should_measure_paged_prefill_summarization_throughput_and_peak_memory() {
    timeout(
        BENCHMARK_TIMEOUT,
        run_cold_prefill_measurement(five_thousand_word_case()),
    )
    .await
    .expect("the model-artifact measurement must finish within 60 seconds");
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "loads the Ornith model and measures 50,000-word paged prefill with a cold macOS file cache"]
#[serial]
async fn should_measure_paged_prefill_with_a_cold_macos_file_cache_at_fifty_thousand_words() {
    timeout(
        BENCHMARK_TIMEOUT,
        run_cold_prefill_measurement(fifty_thousand_word_case()),
    )
    .await
    .expect(
        "the model-artifact cold macOS file cache 50K measurement must finish within 60 seconds",
    );
}

async fn run_cold_prefill_measurement(measurement_case: ColdPrefillMeasurementCase) {
    let configured_model_directory = configured_model_directory_from_user_config();
    let production_worker_executable_path =
        test_harness::workspace_binary("astronomical-inference-worker");
    let (isolated_worker_home, worker_executable_path) =
        isolated_astro_ssd_prompt_cache_worker_launcher(
            Path::new(&production_worker_executable_path),
            &configured_model_directory,
        );
    let machine_mlx_memory_ceiling_bytes = worker_startup::machine_mlx_memory_ceiling_bytes()
        .await
        .expect("the machine MLX memory ceiling should be available");

    eprintln!("[performance-measurement] launching the model-artifact Ornith worker");
    let worker_handle = launch_idle_worker(
        isolated_worker_home.path(),
        Path::new(&production_worker_executable_path),
        worker_executable_path,
    )
    .await;
    let worker_process_id = find_worker_process_id().await;
    let source_document = static_source_document(measurement_case.source_document);
    eprintln!(
        "[performance-measurement] sending {} source words from the static fixture",
        measurement_case.source_word_count,
    );
    let streaming_measurement =
        measure_worker_summarization(&worker_handle, &source_document, &measurement_case).await;
    let physical_footprint_result = measure_worker_physical_footprint(worker_process_id).await;

    worker_handle
        .shutdown()
        .await
        .expect("the measured worker should terminate and be reaped");

    let physical_footprint =
        physical_footprint_result.expect("Apple footprint should report worker memory");
    assert_eq!(
        source_document.split_whitespace().count(),
        measurement_case.source_word_count
    );
    assert_measurement_shape(&streaming_measurement, &measurement_case);

    let metrics_report = cold_prefill_metrics_report(
        &streaming_measurement,
        &measurement_case,
        machine_mlx_memory_ceiling_bytes,
        physical_footprint.peak_bytes,
    );
    eprintln!("[performance-measurement] {metrics_report}");
}

async fn launch_idle_worker(
    isolated_worker_home_path: &Path,
    production_worker_executable_path: &Path,
    worker_executable_path: PathBuf,
) -> WorkerHandle {
    let performance_log_directory = isolated_worker_home_path.join("logs");
    fs::create_dir_all(&performance_log_directory)
        .expect("the metrics performance log directory should be created");
    let worker_runtime_config = ResolvedRuntimeConfigResolver::for_development_home_directory(
        isolated_worker_home_path.to_path_buf(),
        PathBuf::from(production_worker_executable_path),
    )
    .load()
    .expect("the isolated metrics worker configuration should resolve");
    let model_policy_catalog = worker_runtime_config.model_policy_catalog.clone();
    let worker_handle = WorkerHandle::launch_with_startup_configuration(
        worker_executable_path,
        Duration::from_secs(60),
        GenerationPerformanceLog::open(&performance_log_directory)
            .expect("the metrics performance log should open"),
        model_policy_catalog,
        worker_runtime_config.worker_startup_configuration(),
    )
    .await
    .expect("the daemon should launch the real worker");
    wait_until_idle(&worker_handle).await;
    worker_handle
}

fn assert_measurement_shape(
    streaming_measurement: &StreamingMeasurement,
    measurement_case: &ColdPrefillMeasurementCase,
) {
    if measurement_case.maximum_output_tokens > 1 {
        assert!(!streaming_measurement.generated_text.trim().is_empty());
    }
    if measurement_case.should_require_three_paragraphs {
        assert!(
            streaming_measurement
                .generated_text
                .split("\n\n")
                .filter(|paragraph| !paragraph.trim().is_empty())
                .count()
                >= 3,
            "the deterministic request should produce at least three paragraphs"
        );
    }
    assert!(streaming_measurement.prompt_token_count > 0);
    assert!(streaming_measurement.completion_token_count > 0);
    assert_eq!(
        streaming_measurement.astro_ssd_prompt_cache_restored_token_count, 0,
        "the performance test must measure model prefill rather than astro SSD prompt cache restoration"
    );
}

fn cold_prefill_metrics_report(
    streaming_measurement: &StreamingMeasurement,
    measurement_case: &ColdPrefillMeasurementCase,
    machine_mlx_memory_ceiling_bytes: usize,
    peak_worker_physical_footprint_bytes: u64,
) -> serde_json::Value {
    let prompt_processing_duration = streaming_measurement
        .first_output_at
        .duration_since(streaming_measurement.request_started_at);
    let generation_duration = streaming_measurement
        .response_completed_at
        .duration_since(streaming_measurement.first_output_at);
    let total_request_duration = streaming_measurement
        .response_completed_at
        .duration_since(streaming_measurement.request_started_at);
    let prompt_tokens_per_second =
        streaming_measurement.prompt_token_count as f64 / prompt_processing_duration.as_secs_f64();
    let generation_tokens_per_second =
        (streaming_measurement.completion_token_count > 1).then(|| {
            (streaming_measurement.completion_token_count - 1) as f64
                / generation_duration.as_secs_f64()
        });
    let output_paragraph_count = streaming_measurement
        .generated_text
        .split("\n\n")
        .filter(|paragraph| !paragraph.trim().is_empty())
        .count();

    json!({
        "completion_tokens": streaming_measurement.completion_token_count,
        "cached_tokens": streaming_measurement.astro_ssd_prompt_cache_restored_token_count,
        "generation_seconds": generation_duration.as_secs_f64(),
        "generation_tokens_per_second": generation_tokens_per_second,
        "machine_mlx_memory_ceiling_bytes": machine_mlx_memory_ceiling_bytes,
        "max_output_tokens": measurement_case.maximum_output_tokens,
        "maximum_prefill_mlx_active_memory_bytes": streaming_measurement.maximum_prefill_mlx_active_memory_bytes,
        "maximum_prefill_mlx_buffer_cache_bytes": streaming_measurement.maximum_prefill_mlx_buffer_cache_bytes,
        "maximum_prefill_mlx_peak_memory_bytes": streaming_measurement.maximum_prefill_mlx_peak_memory_bytes,
        "model": model_id(),
        "output_paragraphs": output_paragraph_count,
        "peak_worker_physical_footprint_bytes": peak_worker_physical_footprint_bytes,
        "prompt_processing_seconds": prompt_processing_duration.as_secs_f64(),
        "prompt_processing_tokens_per_second": prompt_tokens_per_second,
        "prompt_tokens": streaming_measurement.prompt_token_count,
        "seed": 1,
        "source_words": measurement_case.source_word_count,
        "temperature": 1.0,
        "top_p": 0.95,
        "total_request_seconds": total_request_duration.as_secs_f64(),
    })
}

fn configured_model_directory_from_user_config() -> PathBuf {
    crate::support::configured_installed_model_directory_by_id(model_id())
}

fn isolated_astro_ssd_prompt_cache_worker_launcher(
    production_worker_executable_path: &Path,
    model_directory: &Path,
) -> (tempfile::TempDir, PathBuf) {
    let isolated_worker_home = tempfile::tempdir()
        .expect("the isolated astro-ssd-prompt-cache metrics worker home should be created");
    let configuration_directory = isolated_worker_home.path().join(".astronomical-dev");
    fs::create_dir(&configuration_directory).expect(
        "the isolated astro-ssd-prompt-cache metrics configuration directory should be created",
    );
    let configuration_document = json!({
        "model_directories": [model_directory],
        "chunking": {
            "prompt_processing_chunk_size_tokens": FIXED_BENCHMARK_PREFILL_CHUNK_TOKENS,
        },
    });
    fs::write(
        configuration_directory.join("config.json"),
        serde_json::to_vec_pretty(&configuration_document)
            .expect("the isolated astro-ssd-prompt-cache metrics configuration should serialize"),
    )
    .expect("the isolated astro-ssd-prompt-cache metrics configuration should be written");

    (
        isolated_worker_home,
        production_worker_executable_path.to_path_buf(),
    )
}

fn static_source_document(source_document: &str) -> String {
    source_document
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

async fn wait_until_idle(worker_handle: &WorkerHandle) {
    for readiness_attempt in 1..=READY_ATTEMPT_LIMIT {
        let worker_health_snapshot = worker_handle.worker_health_snapshot();
        if worker_health_snapshot.status == WorkerHealthStatus::Ready
            && worker_health_snapshot.ready_model_id.is_none()
        {
            eprintln!(
                "[performance-measurement] idle worker ready after {readiness_attempt} attempts"
            );
            return;
        }
        let remaining_seconds = u16::from(READY_ATTEMPT_LIMIT - readiness_attempt);
        eprintln!(
            "[performance-measurement] startup attempt {readiness_attempt}/{READY_ATTEMPT_LIMIT}, ETA <= {remaining_seconds}s"
        );
        sleep(Duration::from_secs(1)).await;
    }
    panic!("the real worker did not become idle before the metrics deadline");
}

async fn measure_worker_summarization(
    worker_handle: &WorkerHandle,
    source_document: &str,
    measurement_case: &ColdPrefillMeasurementCase,
) -> StreamingMeasurement {
    let user_prompt = format!("{}\n\n{source_document}", measurement_case.instruction);
    let request_started_at = Instant::now();
    let mut stream_receiver = worker_handle
        .start_chat_generation(summary_generation_command(user_prompt, measurement_case))
        .await
        .expect("the worker should start the metrics generation request");
    let mut stream_observations = StreamObservations::default();
    let mut progress_interval = interval(Duration::from_secs(10));
    progress_interval.tick().await;
    eprintln!(
        "[performance-measurement] worker request accepted, waiting for first generated output"
    );
    loop {
        let stream_event = tokio::select! {
            stream_event = stream_receiver.recv() => stream_event,
            _ = progress_interval.tick(), if stream_observations.first_output_at.is_none() => {
                let elapsed = request_started_at.elapsed();
                let remaining = BENCHMARK_TIMEOUT.saturating_sub(elapsed);
                eprintln!(
                    "[performance-measurement] prompt processing elapsed={}s, ETA <= {}s",
                    elapsed.as_secs(),
                    remaining.as_secs(),
                );
                continue;
            }
        };
        let Some(stream_event) = stream_event else {
            break;
        };
        if observe_stream_event(&mut stream_observations, stream_event) {
            break;
        }
    }
    let response_completed_at = Instant::now();
    StreamingMeasurement {
        request_started_at,
        first_output_at: stream_observations
            .first_output_at
            .unwrap_or(response_completed_at),
        response_completed_at,
        completion_token_count: stream_observations
            .completion_token_count
            .expect("the terminal worker event should report completion tokens"),
        astro_ssd_prompt_cache_restored_token_count: stream_observations
            .astro_ssd_prompt_cache_restored_token_count
            .expect("the terminal worker event should report prompt tokens restored from the astro SSD prompt cache"),
        generated_text: stream_observations.generated_text,
        maximum_prefill_mlx_active_memory_bytes: stream_observations
            .maximum_prefill_mlx_active_memory_bytes,
        maximum_prefill_mlx_buffer_cache_bytes: stream_observations
            .maximum_prefill_mlx_buffer_cache_bytes,
        maximum_prefill_mlx_peak_memory_bytes: stream_observations
            .maximum_prefill_mlx_peak_memory_bytes,
        prompt_token_count: stream_observations
            .prompt_token_count
            .expect("the terminal worker event should report prompt tokens"),
    }
}

fn summary_generation_command(
    user_prompt: String,
    measurement_case: &ColdPrefillMeasurementCase,
) -> ChatGenerationCommand {
    ChatGenerationCommand {
        request_id: RequestId::new(1),
        model: model_id().to_owned(),
        messages: vec![ChatMessage::User {
            content: user_prompt,
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            max_output_tokens: measurement_case.maximum_output_tokens,
            temperature_thousandths: None,
            top_p_thousandths: None,
            repetition_penalty_thousandths: None,
            seed: None,
            thinking_budget: Some(256),
            reasoning_effort: None,
        },
        structured_generation: None,
    }
}

/// What reading the worker's stream has gathered so far.
#[derive(Default)]
struct StreamObservations {
    first_output_at: Option<Instant>,
    generated_text: String,
    prompt_token_count: Option<u64>,
    completion_token_count: Option<u64>,
    astro_ssd_prompt_cache_restored_token_count: Option<u64>,
    maximum_prefill_mlx_active_memory_bytes: Option<u64>,
    maximum_prefill_mlx_buffer_cache_bytes: Option<u64>,
    maximum_prefill_mlx_peak_memory_bytes: Option<u64>,
}

/// Folds one worker stream event into the observations. Returns whether the
/// event was the terminal one.
fn observe_stream_event(
    stream_observations: &mut StreamObservations,
    stream_event: ChatGenerationStreamEvent,
) -> bool {
    match stream_event {
        ChatGenerationStreamEvent::ReasoningFragment(text)
        | ChatGenerationStreamEvent::TextFragment(text) => {
            record_generated_output(
                &mut stream_observations.first_output_at,
                &mut stream_observations.generated_text,
                &text,
                "output",
            );
        }
        ChatGenerationStreamEvent::ToolCall {
            function_name,
            arguments_json,
            ..
        } => {
            record_generated_output(
                &mut stream_observations.first_output_at,
                &mut stream_observations.generated_text,
                &function_name,
                "tool call",
            );
            stream_observations.generated_text.push_str(&arguments_json);
        }
        ChatGenerationStreamEvent::PrefillProgress {
            mlx_active_memory_bytes,
            mlx_buffer_cache_bytes,
            mlx_peak_memory_bytes,
            ..
        } => {
            stream_observations.maximum_prefill_mlx_active_memory_bytes = maximum_optional_u64(
                stream_observations.maximum_prefill_mlx_active_memory_bytes,
                mlx_active_memory_bytes,
            );
            stream_observations.maximum_prefill_mlx_buffer_cache_bytes = maximum_optional_u64(
                stream_observations.maximum_prefill_mlx_buffer_cache_bytes,
                mlx_buffer_cache_bytes,
            );
            stream_observations.maximum_prefill_mlx_peak_memory_bytes = maximum_optional_u64(
                stream_observations.maximum_prefill_mlx_peak_memory_bytes,
                mlx_peak_memory_bytes,
            );
        }
        // A measurement of prefill, which drafting never touches.
        ChatGenerationStreamEvent::DraftingReport(_) => {}
        ChatGenerationStreamEvent::Completed {
            prompt_token_count: completed_prompt_token_count,
            generated_token_count,
            astro_ssd_prompt_cache_restored_token_count:
                completed_astro_ssd_prompt_cache_restored_token_count,
            ..
        } => {
            stream_observations.prompt_token_count = Some(u64::from(completed_prompt_token_count));
            stream_observations.completion_token_count = Some(u64::from(generated_token_count));
            stream_observations.astro_ssd_prompt_cache_restored_token_count = Some(u64::from(
                completed_astro_ssd_prompt_cache_restored_token_count,
            ));
            return true;
        }
        ChatGenerationStreamEvent::Failed { reason } => {
            panic!("the worker failed the metrics generation request: {reason:?}");
        }
        ChatGenerationStreamEvent::Error(error_code) => {
            panic!("the worker stream reported an error: {error_code:?}");
        }
    }
    false
}

fn maximum_optional_u64(current_maximum: Option<u64>, candidate: Option<u64>) -> Option<u64> {
    match (current_maximum, candidate) {
        (Some(current_maximum), Some(candidate)) => Some(current_maximum.max(candidate)),
        (Some(current_maximum), None) => Some(current_maximum),
        (None, Some(candidate)) => Some(candidate),
        (None, None) => None,
    }
}

fn five_thousand_word_case() -> ColdPrefillMeasurementCase {
    ColdPrefillMeasurementCase {
        instruction: "Summarize the following document in exactly three concise paragraphs. Do not use headings or bullet points.",
        maximum_output_tokens: MAXIMUM_SUMMARY_TOKENS,
        source_document: SOURCE_DOCUMENT_FIXTURE,
        source_word_count: DOCUMENT_WORD_COUNT,
        should_require_three_paragraphs: true,
    }
}

fn fifty_thousand_word_case() -> ColdPrefillMeasurementCase {
    ColdPrefillMeasurementCase {
        instruction: "Read the following public-domain book excerpt and reply with OK.",
        // The budget is a cap, not a target: the model still emits only "OK"
        // plus its end-of-sequence token. It must clear the chat template's
        // fixed transition tokens (about two dozen for this artifact family)
        // plus the one visible answer token, or the worker rejects the
        // request before prefill — defeating the measurement's purpose.
        maximum_output_tokens: 64,
        source_document: FIFTY_THOUSAND_WORD_SCALING_FIXTURE,
        source_word_count: 50_000,
        should_require_three_paragraphs: false,
    }
}

/// Notes when the first generated output of a measured reply arrived, the
/// boundary the time-to-first-output figure ends at, and keeps its text.
fn record_generated_output(
    first_output_at: &mut Option<Instant>,
    generated_text: &mut String,
    output_text: &str,
    output_kind: &str,
) {
    if first_output_at.is_none() {
        *first_output_at = Some(Instant::now());
        eprintln!("[performance-measurement] first generated {output_kind} received");
    }
    generated_text.push_str(output_text);
}
