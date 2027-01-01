//! Shared end-to-end served chat throughput confirmation harness for installed
//! model profiler audits across all five isolated chat families (Epic #3765).
//!
//! Runs once after `mlx-performance-profiler` paired comparisons settle:
//! 1. With `astro_ssd_prompt_cache` disabled (per `AGENTS.md`) for short coding
//!    reply throughput and ~4,000-token `synthetic_coding_fixture.txt` prompt
//!    prefill throughput.
//! 2. With `astro_ssd_prompt_cache` enabled (per `AGENTS.md`) for long-context
//!    coding reply throughput, reporting `milliseconds_per_draft_round`
//!    alongside `tokens_per_second` to separate kernel speed from stochastic
//!    draft acceptance at `temperature > 0`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
use ipc_protocol::{
    ChatGenerationCommand, RequestId, WorkerAutoregressiveModelConfiguration,
    WorkerDecodeAstroExpertCachePolicy,
};
use mlx_performance_profiler::{
    MeasuredProcedure, ProcedureComparison, ReportLocation, compare_procedures,
};
use model_serving::{
    AstroSsdPromptCacheDiskStoreConfig, ChatFamilyConstruction, ChatFamilySettings,
    ChatRuntimeParts, DynInferenceEngine, GeneratedToken, ModelGenerationProcessor,
};

pub const SYNTHETIC_CODING_FIXTURE: &str =
    include_str!("../../fixtures/synthetic_coding_fixture.txt");
pub const SHORT_CODING_PROMPT: &str =
    "Write an iterative binary search in Rust over a sorted slice and explain its invariants.";
pub const CODE_REFACTOR_COPY_PROMPT: &str = "Refactor the following Rust struct and impl block by \
    adding Clone, Debug, PartialEq, and a validated constructor while keeping every field name and \
    doc comment intact:\n\n```rust\n/// Execution budget for a bounded worker pool.\npub struct \
    BoundedWorkerPoolBudget {\n    pub maximum_concurrent_workers: usize,\n    pub \
    queue_capacity_entries: usize,\n    pub idle_shutdown_timeout_milliseconds: u64,\n}\n```";
pub const DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 1 << 30;
const LONG_CODING_PROMPT_CHAR_LIMIT: usize = 16_000;
const ASTRO_SSD_PROMPT_CACHE_MAX_BYTES: u64 = 64 << 30;

/// Throughput and speculative-drafting summary for one served chat request.
pub struct ServedChatRequestMetrics {
    pub prompt_token_count: usize,
    pub restored_prefix_token_count: u32,
    pub prefill_tokens_per_second: f64,
    pub decode_tokens_per_second: f64,
    pub draft_round_count: u32,
    pub kept_tokens_per_draft_round: f64,
    pub milliseconds_per_draft_round: f64,
}

/// Runs one warmup pass on both `baseline` and `candidate`, executes a paired
/// `mlx-performance-profiler` race, and logs the structured verdict.
pub fn warmup_and_compare_procedures(
    audit_tag: &str,
    race_name: &str,
    report_title: &'static str,
    report_directory: &Path,
    report_file_base: &str,
    baseline: &mut dyn MeasuredProcedure,
    candidate: &mut dyn MeasuredProcedure,
) {
    baseline
        .prepare()
        .and_then(|()| baseline.run())
        .expect("baseline warmup succeeds");
    candidate
        .prepare()
        .and_then(|()| candidate.run())
        .expect("candidate warmup succeeds");
    let comparison = compare_procedures(
        baseline,
        candidate,
        ReportLocation {
            title: report_title,
            directory: report_directory,
            file_base: report_file_base,
        },
    )
    .expect("paired profiler procedure comparison succeeds");
    log_profiler_comparison(audit_tag, race_name, &comparison);
}

/// Logs one `mlx-performance-profiler` paired procedure verdict in structured
/// key-value form.
pub fn log_profiler_comparison(audit_tag: &str, race_name: &str, comparison: &ProcedureComparison) {
    let baseline_median_ms = comparison.duration.baseline_median_microseconds / 1_000.0;
    let candidate_median_ms = comparison.duration.candidate_median_microseconds / 1_000.0;
    let speedup_ratio = comparison.duration.baseline_median_microseconds
        / comparison.duration.candidate_median_microseconds.max(1.0);
    eprintln!(
        "[{audit_tag}] race={race_name} verdict={:?} baseline_ms={baseline_median_ms:.2} \
         candidate_ms={candidate_median_ms:.2} speedup={speedup_ratio:.3}x \
         gpu_busy_ms={:.2}->{:.2} gpu_idle_ms={:.2}->{:.2} \
         command_buffers={:.1}->{:.1} candidate_faster={}/{}",
        comparison.duration.verdict,
        comparison.gpu_busy.baseline_median_microseconds / 1_000.0,
        comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        comparison.gpu_idle.baseline_median_microseconds / 1_000.0,
        comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
        comparison.baseline.median_command_buffer_count,
        comparison.candidate.median_command_buffer_count,
        comparison.duration.rounds_candidate_faster,
        comparison.duration.round_count,
    );
}

/// Builds a ~4,000-token prefix of `synthetic_coding_fixture.txt` for served
/// prefill and long-context decode confirmations.
pub fn long_coding_prompt_text() -> String {
    SYNTHETIC_CODING_FIXTURE
        .chars()
        .take(LONG_CODING_PROMPT_CHAR_LIMIT)
        .collect()
}

/// Builds a temporary `AstroSsdPromptCacheDiskStoreConfig` scoped to one
/// confirmation sitting.
pub fn temporary_astro_ssd_prompt_cache_config(
    cache_directory: &Path,
    model_identifier: &str,
) -> AstroSsdPromptCacheDiskStoreConfig {
    let cache_root_directory = cache_directory.to_path_buf();
    AstroSsdPromptCacheDiskStoreConfig::new(
        cache_root_directory.join(model_identifier.replace('/', "__")),
        cache_root_directory,
        ASTRO_SSD_PROMPT_CACHE_MAX_BYTES,
    )
}

/// Derives `<publisher>/<repo>` when `model_directory` sits inside an instance
/// `models/` tree so warm `astro_neural_engine_program_cache` lookups match.
pub fn derive_portable_model_identifier(model_directory: &Path) -> String {
    let repo_name = model_directory
        .file_name()
        .expect("model directory basename")
        .to_string_lossy();
    if let Some(parent_dir) = model_directory.parent()
        && let Some(owner_name) = parent_dir.file_name()
        && owner_name != "models"
    {
        return format!("{}/{repo_name}", owner_name.to_string_lossy());
    }
    repo_name.into_owned()
}

/// Resolves an existing sibling `neural_engine_programs` directory from
/// `model_directory` when running inside an Astronomical state tree.
pub fn discover_sibling_neural_engine_program_directory(model_directory: &Path) -> Option<PathBuf> {
    for ancestor in model_directory.ancestors() {
        if ancestor.file_name().is_some_and(|name| name == "models")
            && let Some(state_root) = ancestor.parent()
        {
            let candidate = state_root.join(config::NEURAL_ENGINE_PROGRAM_DIRECTORY_NAME);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Boots a loaded `ChatRuntimeParts` for any `ChatFamilyConstruction` family.
pub async fn start_served_chat_family_runtime<F: ChatFamilyConstruction>(
    model_directory: &Path,
    model_identifier: &str,
    memory_limit_bytes: usize,
    prompt_cache_directory: &Path,
    astro_ssd_prompt_cache_enabled: bool,
    neural_engine_prefill_enabled: bool,
) -> ChatRuntimeParts {
    let mut chunking = worker_chunking_with_prompt_chunks(None, 4_096);
    chunking.experimental_in_memory_prefix_adoption_enabled = false;
    chunking.experimental_neural_engine_prefill_enabled = neural_engine_prefill_enabled;
    chunking.neural_engine_prefill_mode = Some(
        if neural_engine_prefill_enabled {
            "on"
        } else {
            "off"
        }
        .to_owned(),
    );
    let chat_settings = ChatFamilySettings {
        effective_mlx_memory_ceiling_bytes: memory_limit_bytes,
        mlx_buffer_cache_limit_bytes: DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES,
        astro_ssd_prompt_cache_config: temporary_astro_ssd_prompt_cache_config(
            prompt_cache_directory,
            model_identifier,
        ),
        neural_engine_program_directory: discover_sibling_neural_engine_program_directory(
            model_directory,
        ),
        performance_attribution_enabled: false,
        decode_astro_expert_cache_policy: WorkerDecodeAstroExpertCachePolicy::Baseline,
        performance_attribution_log_path: prompt_cache_directory.join("attribution.jsonl"),
        astro_ssd_prompt_cache_enabled,
        requested_parallel_slots: Some(1),
    };
    let model_configuration = WorkerAutoregressiveModelConfiguration {
        model_id: model_identifier.to_owned(),
        maximum_context_tokens: 32_768,
        maximum_output_tokens: 1_024,
        chunking,
    };
    let mut runtime_parts = F::build_chat_runtime(
        chat_settings,
        model_directory.to_path_buf(),
        model_configuration,
    )
    .expect("chat family runtime initializes");
    runtime_parts
        .inference_engine
        .load_boxed()
        .await
        .expect("chat family engine loads");
    runtime_parts
}

/// Runs the full served prefill (`astro_ssd_prompt_cache` OFF) and decode
/// (`astro_ssd_prompt_cache` ON) confirmation suite for any isolated chat family.
pub async fn run_chat_family_served_confirmation<F: ChatFamilyConstruction>(
    served_tag: &str,
    model_directory: &Path,
    memory_limit_bytes: usize,
    temperature_thousandths: u16,
    decode_output_tokens: u16,
) {
    let prompt_cache_tempdir = tempfile::tempdir().expect("temporary prompt cache directory");
    let model_identifier = derive_portable_model_identifier(model_directory);
    let long_prompt = long_coding_prompt_text();
    let (short_metrics, long_prefill_metrics) = measure_uncached_served_requests::<F>(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        &long_prompt,
        temperature_thousandths,
        decode_output_tokens,
    )
    .await;
    let long_decode_metrics = measure_cached_long_decode_request::<F>(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        &long_prompt,
        temperature_thousandths,
        decode_output_tokens,
    )
    .await;
    log_served_confirmation_suite(
        served_tag,
        &model_identifier,
        &short_metrics,
        &long_prefill_metrics,
        &long_decode_metrics,
    );
}

async fn measure_uncached_served_requests<F: ChatFamilyConstruction>(
    model_directory: &Path,
    model_identifier: &str,
    memory_limit_bytes: usize,
    prompt_cache_root: &Path,
    long_prompt: &str,
    temperature_thousandths: u16,
    decode_output_tokens: u16,
) -> (ServedChatRequestMetrics, ServedChatRequestMetrics) {
    let mut uncached = start_served_chat_family_runtime::<F>(
        model_directory,
        model_identifier,
        memory_limit_bytes,
        prompt_cache_root,
        false,
        true,
    )
    .await;
    let _ = run_served_chat_request(
        &uncached.generation_processor,
        &mut uncached.inference_engine,
        model_identifier,
        1,
        "Say hi.",
        8,
        temperature_thousandths,
    )
    .await;
    let short_metrics = run_served_chat_request(
        &uncached.generation_processor,
        &mut uncached.inference_engine,
        model_identifier,
        2,
        SHORT_CODING_PROMPT,
        decode_output_tokens,
        temperature_thousandths,
    )
    .await;
    let long_prefill_metrics = run_served_chat_request(
        &uncached.generation_processor,
        &mut uncached.inference_engine,
        model_identifier,
        3,
        long_prompt,
        1,
        temperature_thousandths,
    )
    .await;
    (short_metrics, long_prefill_metrics)
}

async fn measure_cached_long_decode_request<F: ChatFamilyConstruction>(
    model_directory: &Path,
    model_identifier: &str,
    memory_limit_bytes: usize,
    prompt_cache_root: &Path,
    long_prompt: &str,
    temperature_thousandths: u16,
    decode_output_tokens: u16,
) -> ServedChatRequestMetrics {
    let mut cached = start_served_chat_family_runtime::<F>(
        model_directory,
        model_identifier,
        memory_limit_bytes,
        prompt_cache_root,
        true,
        true,
    )
    .await;
    let _ = run_served_chat_request(
        &cached.generation_processor,
        &mut cached.inference_engine,
        model_identifier,
        10,
        long_prompt,
        4,
        temperature_thousandths,
    )
    .await;
    run_served_chat_request(
        &cached.generation_processor,
        &mut cached.inference_engine,
        model_identifier,
        11,
        long_prompt,
        decode_output_tokens,
        temperature_thousandths,
    )
    .await
}

/// Executes one chat request against a loaded `ModelGenerationProcessor` +
/// `DynInferenceEngine` pair at an explicit non-zero sampling temperature.
pub async fn run_served_chat_request<P, E>(
    generation_processor: &P,
    inference_engine: &mut E,
    model_identifier: &str,
    request_sequence_number: u64,
    prompt_text: &str,
    maximum_output_tokens: u16,
    temperature_thousandths: u16,
) -> ServedChatRequestMetrics
where
    P: ModelGenerationProcessor<InferenceRequest = text_generation::TextInferenceRequest>,
    E: DynInferenceEngine<text_generation::TextInferenceRequest>,
{
    let chat_command = build_chat_generation_command(
        model_identifier,
        request_sequence_number,
        prompt_text,
        maximum_output_tokens,
        temperature_thousandths,
    );
    let prepared_generation = generation_processor
        .prepare_chat_generation(&chat_command)
        .expect("chat request prepares cleanly");
    let prompt_token_count = prepared_generation
        .inference_request
        .input_token_ids()
        .len();
    let request_started_at = Instant::now();
    let generation_start_summary = inference_engine
        .start_generation_boxed(prepared_generation.inference_request)
        .await
        .expect("served generation starts");
    let restored_prefix_token_count = generation_start_summary.restored_prompt_prefix_token_count();
    let stream_outcome =
        drain_served_reply_stream(inference_engine, RequestId::new(request_sequence_number)).await;
    compute_served_request_metrics(
        prompt_token_count,
        restored_prefix_token_count,
        request_started_at,
        stream_outcome,
    )
}

fn build_chat_generation_command(
    model_identifier: &str,
    request_sequence_number: u64,
    prompt_text: &str,
    maximum_output_tokens: u16,
    temperature_thousandths: u16,
) -> ChatGenerationCommand {
    assert!(
        temperature_thousandths > 0,
        "decode throughput confirmations must never run at greedy temperature 0"
    );
    serde_json::from_value(serde_json::json!({
        "request_id": request_sequence_number,
        "model": model_identifier,
        "messages": [{"role": "user", "content": prompt_text}],
        "tools": [],
        "tool_choice": {"kind": "auto"},
        "settings": {
            "max_output_tokens": maximum_output_tokens,
            "temperature_thousandths": temperature_thousandths,
            "top_p_thousandths": 950,
            "seed": 42,
            "thinking_budget": 0
        },
    }))
    .expect("valid ChatGenerationCommand JSON")
}

struct DrainedReplyStream {
    prefill_completed_at: Option<Instant>,
    first_reply_token_at: Option<Instant>,
    finished_at: Instant,
    emitted_token_count: usize,
    draft_round_count: u32,
    accepted_draft_token_count: u32,
}

async fn drain_served_reply_stream<E>(
    inference_engine: &mut E,
    request_identifier: RequestId,
) -> DrainedReplyStream
where
    E: DynInferenceEngine<text_generation::TextInferenceRequest>,
{
    let mut prefill_completed_at: Option<Instant> = None;
    let mut first_reply_token_at: Option<Instant> = None;
    let mut emitted_token_count = 0_usize;
    let mut draft_round_count = 0_u32;
    let mut accepted_draft_token_count = 0_u32;

    loop {
        let next_step = inference_engine
            .decode_next_token_boxed(request_identifier)
            .await
            .expect("served decode step succeeds");
        match next_step {
            GeneratedToken::PrefillProgress { .. }
            | GeneratedToken::PromptProcessingPhaseStarted { .. } => {}
            GeneratedToken::GenerationPreparationStarted { .. } => {
                prefill_completed_at.get_or_insert_with(Instant::now);
            }
            GeneratedToken::EndOfSequence => break,
            GeneratedToken::TokenId {
                generation_finalization,
                ..
            } => {
                let token_emitted_at = Instant::now();
                prefill_completed_at.get_or_insert(token_emitted_at);
                first_reply_token_at.get_or_insert(token_emitted_at);
                emitted_token_count += 1;
                if let Some(finalization) = generation_finalization {
                    if let Some(drafting_statistics) = finalization.drafting_statistics() {
                        draft_round_count = drafting_statistics.round_count;
                        accepted_draft_token_count = drafting_statistics.accepted_token_count;
                    }
                    break;
                }
            }
        }
    }

    DrainedReplyStream {
        prefill_completed_at,
        first_reply_token_at,
        finished_at: Instant::now(),
        emitted_token_count,
        draft_round_count,
        accepted_draft_token_count,
    }
}

fn compute_served_request_metrics(
    prompt_token_count: usize,
    restored_prefix_token_count: u32,
    request_started_at: Instant,
    drained: DrainedReplyStream,
) -> ServedChatRequestMetrics {
    let prefill_elapsed_seconds = drained
        .prefill_completed_at
        .unwrap_or(drained.finished_at)
        .duration_since(request_started_at)
        .as_secs_f64()
        .max(1e-6);
    let decode_elapsed_seconds = drained
        .finished_at
        .duration_since(drained.first_reply_token_at.unwrap_or(drained.finished_at))
        .as_secs_f64()
        .max(1e-6);
    let unread_prompt_token_count =
        prompt_token_count.saturating_sub(restored_prefix_token_count as usize);
    let (kept_tokens_per_draft_round, milliseconds_per_draft_round) = if drained.draft_round_count
        > 0
    {
        (
            f64::from(drained.accepted_draft_token_count) / f64::from(drained.draft_round_count),
            (decode_elapsed_seconds * 1_000.0) / f64::from(drained.draft_round_count),
        )
    } else {
        (0.0, 0.0)
    };
    ServedChatRequestMetrics {
        prompt_token_count,
        restored_prefix_token_count,
        prefill_tokens_per_second: (unread_prompt_token_count as f64) / prefill_elapsed_seconds,
        decode_tokens_per_second: (drained.emitted_token_count.saturating_sub(1) as f64)
            / decode_elapsed_seconds,
        draft_round_count: drained.draft_round_count,
        kept_tokens_per_draft_round,
        milliseconds_per_draft_round,
    }
}

/// Logs the short-prompt, long-prefill, and cached long-decode confirmation
/// suite in one structured summary line.
pub fn log_served_confirmation_suite(
    served_tag: &str,
    model_identifier: &str,
    short_prompt_metrics: &ServedChatRequestMetrics,
    long_prefill_metrics: &ServedChatRequestMetrics,
    long_decode_metrics: &ServedChatRequestMetrics,
) {
    eprintln!(
        "[{served_tag}] model={model_identifier} \
         short_prefill_tps={:.1} short_decode_tps={:.1} short_rounds={} \
         short_kept_per_round={:.2} short_ms_per_round={:.2} \
         long_prefill_tokens={} long_prefill_tps={:.1} \
         long_restored_tokens={} long_decode_tps={:.1} long_rounds={} \
         long_kept_per_round={:.2} long_ms_per_round={:.2}",
        short_prompt_metrics.prefill_tokens_per_second,
        short_prompt_metrics.decode_tokens_per_second,
        short_prompt_metrics.draft_round_count,
        short_prompt_metrics.kept_tokens_per_draft_round,
        short_prompt_metrics.milliseconds_per_draft_round,
        long_prefill_metrics.prompt_token_count,
        long_prefill_metrics.prefill_tokens_per_second,
        long_decode_metrics.restored_prefix_token_count,
        long_decode_metrics.decode_tokens_per_second,
        long_decode_metrics.draft_round_count,
        long_decode_metrics.kept_tokens_per_draft_round,
        long_decode_metrics.milliseconds_per_draft_round,
    );
}
