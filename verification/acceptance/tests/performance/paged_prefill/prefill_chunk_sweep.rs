//! Compares fixed prompt-processing chunk sizes on the same SSD-streamed model workload.

use std::path::Path;
use std::time::Duration;

use astronomical_daemon::ResolvedRuntimeConfigResolver;
use astronomical_inference_worker::worker_startup;
use ipc_protocol::{
    ChatGenerationCommand, ChatGenerationSettings, ChatMessage, ChatToolChoice,
    MAX_IPC_FRAME_BYTES, ProtocolReader, ProtocolWriter, RequestId, WorkerCommand, WorkerEvent,
    WorkerModelConfiguration, WorkerStartupConfiguration,
};
use serial_test::serial;
use tokio::time::{Instant, timeout};

const MAXIMUM_SUMMARY_TOKENS: u16 = 2_000;
fn model_id() -> &'static str {
    crate::support::resident_sparse_moe_model_id()
}
const SOURCE_DOCUMENT_FIXTURE: &str =
    include_str!("../../fixtures/model_metrics_10000_romeo_and_juliet_words.txt");
const SWEEP_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug)]
#[allow(dead_code)]
struct PrefillChunkMetrics {
    prefill_chunk_tokens: u32,
    prompt_tokens_per_second: f64,
    generation_tokens_per_second: f64,
    prompt_token_count: u64,
    completion_token_count: u64,
    prompt_processing_seconds: f64,
    generation_seconds: f64,
}

#[test]
fn should_keep_prefill_sweep_fixture_at_exactly_ten_thousand_words() {
    assert_eq!(SOURCE_DOCUMENT_FIXTURE.split_whitespace().count(), 10_000);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "loads the Ornith model in-process and benchmarks 1,024-token chunks of SSD-paged prefill"]
#[serial]
async fn should_measure_paged_prefill_with_1024_token_chunks() {
    assert_valid_prefill_chunk_sweep_result(run_prefill_chunk_sweep_with_timeout(1024).await);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "loads the Ornith model in-process and benchmarks 2,048-token chunks of SSD-paged prefill"]
#[serial]
async fn should_measure_paged_prefill_with_2048_token_chunks() {
    assert_valid_prefill_chunk_sweep_result(run_prefill_chunk_sweep_with_timeout(2048).await);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "loads the Ornith model in-process and benchmarks 4,096-token chunks of SSD-paged prefill"]
#[serial]
async fn should_measure_paged_prefill_with_4096_token_chunks() {
    assert_valid_prefill_chunk_sweep_result(run_prefill_chunk_sweep_with_timeout(4096).await);
}

async fn run_prefill_chunk_sweep_with_timeout(prefill_chunk_tokens: u32) -> PrefillChunkMetrics {
    let local_task_set = tokio::task::LocalSet::new();
    timeout(
        SWEEP_TIMEOUT,
        local_task_set.run_until(run_model_with_prefill_chunk_tokens(prefill_chunk_tokens)),
    )
    .await
    .expect("the model SSD streaming prefill-chunk benchmark must finish within 60 seconds")
}

fn assert_valid_prefill_chunk_sweep_result(prefill_chunk_metrics: PrefillChunkMetrics) {
    assert!(
        prefill_chunk_metrics.prompt_token_count > 0
            && prefill_chunk_metrics.completion_token_count > 1
    );
}

/// Loads the Ornith model over duplex pipes with one neutral fixed chunk policy.
async fn run_model_with_prefill_chunk_tokens(prefill_chunk_tokens: u32) -> PrefillChunkMetrics {
    let (test_to_worker, worker_from_test) = tokio::io::duplex(MAX_IPC_FRAME_BYTES * 4);
    let (worker_to_test, test_from_worker) = tokio::io::duplex(MAX_IPC_FRAME_BYTES * 4);
    let worker_task = tokio::task::spawn_local(async move {
        worker_startup::run_bootstrapped_worker(worker_from_test, worker_to_test)
            .await
            .expect("the in-process worker should run successfully");
    });

    let mut protocol_writer = ProtocolWriter::new(test_to_worker);
    let mut protocol_reader = ProtocolReader::new(test_from_worker);

    let isolated_development_home = crate::support::isolated_development_home_from_user_config();
    let model_id = load_benchmark_model(
        &mut protocol_writer,
        &mut protocol_reader,
        isolated_development_home.path(),
        prefill_chunk_tokens,
    )
    .await;
    eprintln!("[model-ssd-streaming-prefill-{prefill_chunk_tokens}] worker ready: {model_id}");

    let chat_command = summarization_chat_command(model_id);

    eprintln!("[model-ssd-streaming-prefill-{prefill_chunk_tokens}] sending generate command");
    let request_started_at = Instant::now();
    protocol_writer
        .send_command(&WorkerCommand::Generate(chat_command))
        .await
        .expect("the test should send the generate command");

    let sweep_observations = read_sweep_events(&mut protocol_reader, prefill_chunk_tokens).await;
    let response_completed_at = Instant::now();

    // Each sweep cell must release its MLX process state before another fixed-size
    // cell can establish an independent measurement.
    protocol_writer
        .close()
        .await
        .expect("the benchmark protocol should close cleanly");
    worker_task
        .await
        .expect("the in-process benchmark worker should not panic");

    let first_output_at = sweep_observations
        .first_output_at
        .expect("the benchmark should receive generated output");
    let prompt_token_count = sweep_observations
        .prompt_token_count
        .expect("the terminal event should report prompt tokens");
    let completion_token_count = sweep_observations
        .completion_token_count
        .expect("the terminal event should report generated tokens");
    let prompt_processing_duration = first_output_at.duration_since(request_started_at);
    let generation_duration = response_completed_at.duration_since(first_output_at);
    let prompt_tokens_per_second =
        prompt_token_count as f64 / prompt_processing_duration.as_secs_f64();
    let generation_tokens_per_second =
        completion_token_count.saturating_sub(1) as f64 / generation_duration.as_secs_f64();
    eprintln!(
        "[model-ssd-streaming-prefill-{prefill_chunk_tokens}] done: prompt={prompt_tokens_per_second:.1} tok/s, generation={generation_tokens_per_second:.1} tok/s"
    );

    PrefillChunkMetrics {
        prefill_chunk_tokens,
        prompt_tokens_per_second,
        generation_tokens_per_second,
        prompt_token_count,
        completion_token_count,
        prompt_processing_seconds: prompt_processing_duration.as_secs_f64(),
        generation_seconds: generation_duration.as_secs_f64(),
    }
}

type SweepWriter = ProtocolWriter<tokio::io::DuplexStream>;
type SweepReader = ProtocolReader<tokio::io::DuplexStream>;

/// Initializes the in-process worker and swaps the configured model in with
/// the sweep cell's fixed chunk size. Returns the id the worker loaded.
async fn load_benchmark_model(
    protocol_writer: &mut SweepWriter,
    protocol_reader: &mut SweepReader,
    isolated_development_home_path: &Path,
    prefill_chunk_tokens: u32,
) -> String {
    let worker_runtime_config = ResolvedRuntimeConfigResolver::for_development_home_directory(
        isolated_development_home_path.to_path_buf(),
        std::path::PathBuf::new(),
    )
    .load()
    .expect("the prefill sweep worker configuration should resolve");
    let worker_startup_configuration = worker_runtime_config.worker_startup_configuration();
    let model_policy = worker_runtime_config
        .model_policy_catalog
        .get(model_id())
        .expect("the configured benchmark model should have a resolved policy");
    let mut worker_model_configuration = model_policy.worker_model_configuration.clone();
    worker_model_configuration
        .autoregressive_mut()
        .expect("the model SSD streaming benchmark requires an autoregressive model")
        .chunking
        .prompt_processing_chunk_size_tokens = Some(prefill_chunk_tokens);
    initialize_worker(
        protocol_writer,
        protocol_reader,
        worker_startup_configuration,
    )
    .await;
    swap_in_benchmark_model(
        protocol_writer,
        protocol_reader,
        &model_policy.model_directory,
        worker_model_configuration,
    )
    .await
}

async fn initialize_worker(
    protocol_writer: &mut SweepWriter,
    protocol_reader: &mut SweepReader,
    worker_startup_configuration: WorkerStartupConfiguration,
) {
    protocol_writer
        .send_command(&WorkerCommand::InitializeWorker(
            worker_startup_configuration,
        ))
        .await
        .expect("the benchmark should initialize its worker");

    let startup_event = protocol_reader
        .next_event()
        .await
        .expect("the worker event stream should be readable")
        .expect("the worker should report idle startup before closing");
    if !matches!(startup_event, WorkerEvent::Idle { .. }) {
        panic!("the first worker event should be Idle, got {startup_event:?}");
    }
}

async fn swap_in_benchmark_model(
    protocol_writer: &mut SweepWriter,
    protocol_reader: &mut SweepReader,
    configured_model_directory: &Path,
    worker_model_configuration: WorkerModelConfiguration,
) -> String {
    protocol_writer
        .send_command(&WorkerCommand::SwapModel {
            model_directory: configured_model_directory.to_string_lossy().into_owned(),
            model_configuration: worker_model_configuration,
        })
        .await
        .expect("the benchmark should select its configured model");
    // Idle startup can leave its process-scoped configuration event queued;
    // model-swap acknowledgement remains the boundary that permits generation.
    loop {
        let model_loaded_event = protocol_reader
            .next_event()
            .await
            .expect("the worker event stream should remain readable")
            .expect("the worker should report model loading before closing");
        match model_loaded_event {
            WorkerEvent::ModelSwapped { model_id, .. } => break model_id,
            WorkerEvent::RuntimeFeatureConfigurationApplied { .. }
            | WorkerEvent::ModelLoadInFlight { .. } => {}
            unexpected_event => {
                panic!("the worker should load the benchmark model, got {unexpected_event:?}");
            }
        }
    }
}

fn summarization_chat_command(model_id: String) -> ChatGenerationCommand {
    let source_document = static_source_document();
    let user_prompt = format!(
        "Summarize the following document in exactly three concise paragraphs. Do not use headings or bullet points.\n\n{source_document}"
    );
    ChatGenerationCommand {
        request_id: RequestId::new(1),
        model: model_id,
        messages: vec![ChatMessage::User {
            content: user_prompt,
            images: Vec::new(),
        }],
        tools: Vec::new(),
        tool_choice: ChatToolChoice::None,
        settings: ChatGenerationSettings {
            thinking_budget: Some(256),
            ..ChatGenerationSettings::with_max_output_tokens(MAXIMUM_SUMMARY_TOKENS)
        },
        structured_generation: None,
    }
}

/// What reading the worker's events gathered: when the first output arrived
/// and the terminal event's token counts.
#[derive(Default)]
struct SweepObservations {
    first_output_at: Option<Instant>,
    prompt_token_count: Option<u64>,
    completion_token_count: Option<u64>,
}

async fn read_sweep_events(
    protocol_reader: &mut SweepReader,
    prefill_chunk_tokens: u32,
) -> SweepObservations {
    let mut sweep_observations = SweepObservations::default();
    loop {
        let Some(worker_event) = protocol_reader
            .next_event()
            .await
            .expect("the worker event stream should be readable")
        else {
            break;
        };
        if observe_sweep_worker_event(&mut sweep_observations, worker_event, prefill_chunk_tokens) {
            break;
        }
    }
    sweep_observations
}

/// Folds one worker event into the observations. Returns whether the event
/// was the terminal one.
fn observe_sweep_worker_event(
    sweep_observations: &mut SweepObservations,
    worker_event: WorkerEvent,
    prefill_chunk_tokens: u32,
) -> bool {
    match worker_event {
        WorkerEvent::Output { .. } => {
            if sweep_observations.first_output_at.is_none() {
                sweep_observations.first_output_at = Some(Instant::now());
                eprintln!(
                    "[model-ssd-streaming-prefill-{prefill_chunk_tokens}] first output received"
                );
            }
        }
        WorkerEvent::Completed {
            prompt_token_count: completed_prompt_tokens,
            generated_token_count,
            ..
        } => {
            sweep_observations.prompt_token_count = Some(u64::from(completed_prompt_tokens));
            sweep_observations.completion_token_count = Some(u64::from(generated_token_count));
            return true;
        }
        WorkerEvent::Failed { reason, .. } => {
            panic!("the worker failed the model SSD streaming prefill sweep: {reason:?}");
        }
        WorkerEvent::ModelSwapFailed { .. } => {
            panic!("the worker failed to load the prefill sweep model");
        }
        WorkerEvent::PromptPreparationProgress { .. }
        | WorkerEvent::PrefillProgress { .. }
        | WorkerEvent::GenerationPreparationStarted { .. }
        | WorkerEvent::FirstDecodeCompleted { .. }
        | WorkerEvent::GenerationProgress { .. }
        | WorkerEvent::PromptWorkReuse { .. }
        | WorkerEvent::MlxMemorySample { .. }
        | WorkerEvent::MlxMemoryLimitChanged { .. }
        | WorkerEvent::MlxMemoryLimitRejected { .. }
        | WorkerEvent::GenerationFinalized { .. }
        | WorkerEvent::ExpertMemoryModeChanged { .. }
        | WorkerEvent::NeuralEnginePrefillChanged { .. }
        | WorkerEvent::NeuralEngineVisionChanged { .. }
        | WorkerEvent::DraftModelChanged { .. }
        | WorkerEvent::CustomMetalKernelsChanged { .. }
        | WorkerEvent::PromptProcessingChunkChanged { .. }
        | WorkerEvent::ParallelSlotsChanged { .. }
        | WorkerEvent::DraftingReport { .. }
        | WorkerEvent::NeuralEngineChunkFinished { .. }
        | WorkerEvent::ModelLoadInFlight { .. }
        | WorkerEvent::AstroSsdPromptCacheStats { .. }
        | WorkerEvent::ExpertStreamingStats { .. }
        | WorkerEvent::AstroSsdPromptCacheCleared { .. }
        | WorkerEvent::NgramDatabaseProgress { .. }
        | WorkerEvent::NgramDatabaseCompleted { .. }
        | WorkerEvent::NgramDatabaseFailed { .. }
        | WorkerEvent::ModelSwapped { .. }
        | WorkerEvent::Idle { .. }
        | WorkerEvent::RuntimeFeatureConfigurationApplied { .. }
        | WorkerEvent::Ready { .. } => {}
        WorkerEvent::ImageGenerationProgress { .. }
        | WorkerEvent::ImageGenerationCompleted { .. }
        | WorkerEvent::ImageGenerationFailed { .. }
        | WorkerEvent::ImageGenerationFinalized { .. }
        | WorkerEvent::EmbeddingsCompleted { .. }
        | WorkerEvent::EmbeddingsFailed { .. }
        | WorkerEvent::EmbeddingsFinalized { .. }
        | WorkerEvent::DecisionsCompleted { .. }
        | WorkerEvent::DecisionTrainingProgress { .. }
        | WorkerEvent::DecisionModelTrained { .. }
        | WorkerEvent::DecisionsFailed { .. }
        | WorkerEvent::DecisionsFinalized { .. }
        | WorkerEvent::SpeechSegmentSpoken { .. }
        | WorkerEvent::SpeechCompleted { .. }
        | WorkerEvent::SpeechFailed { .. }
        | WorkerEvent::SpeechFinalized { .. }
        | WorkerEvent::TranscriptionCompleted { .. }
        | WorkerEvent::TranscriptionFailed { .. }
        | WorkerEvent::TranscriptionFinalized { .. } => {
            panic!(
                "an autoregressive model SSD streaming benchmark received an image, embeddings, decisions, speech or transcription event"
            )
        }
    }
    false
}

fn static_source_document() -> String {
    SOURCE_DOCUMENT_FIXTURE
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
