//! Measures multi-turn agent prefix reuse latency across all three #3094 §4
//! scenarios under both resident (32 GB) and constrained streaming (16 GB)
//! memory limits, plus a paired `mlx-performance-profiler` verdict comparing
//! `astro_ssd_prompt_cache` restore against retained live
//! `astro_decoder_state_cache` rewind:
//!   (a) 5,000-token strip-thinking chat turn
//!   (b) 7,950 -> 8,300-token block-crossing turn
//!   (c) 3,200-token `cache_control`-pinned document Q&A (5 questions)
//!
//! All prompt text comes from `synthetic_coding_fixture.txt`, a minimal warmup
//! pass runs before measurements, and `skill.declare_to_models` stays off.

use std::path::Path;
use std::time::{Duration, Instant};

use ipc_protocol::{RequestId, WorkerEvent};
use mlx_performance_profiler::{MeasuredProcedure, ReportLocation, compare_procedures};
use model_serving::{
    GeneratedToken, InferenceEngine, Qwen3_5ArtifactValidator, Qwen3_5TextEngine,
    Qwen3_5TextEngineTestControls, Qwen3_5Tokenizer, TextInferenceRequest,
};
use serial_test::serial;

use super::agent_prefix_latency_support::{
    BYTES_PER_GB, CONSTRAINED_STREAMING_LIMIT_BYTES, LatencySample, RESIDENT_LIMIT_BYTES,
    TurnRunMetrics, build_block_crossing_turns, build_pinned_document_requests,
    build_strip_thinking_5k_turns, directory_safetensors_bytes, load_engine, print_latency_table,
    resolve_measurement_model_directory, sample_from_metrics, simple_one_token_request,
};

#[tokio::test(flavor = "multi_thread")]
#[serial]
#[ignore = "loads a configured Qwen model to measure multi-turn prefix reuse latency"]
async fn should_measure_multi_turn_agent_prefix_latency() {
    let model_directory = resolve_measurement_model_directory();
    let validated = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 20_480)
        .expect("measurement artifact should validate");
    let model_id = validated.model_id().to_owned();
    let tokenizer = Qwen3_5Tokenizer::from_validated_artifact(&validated)
        .expect("measurement tokenizer should load");

    let (turn_one_5k, turn_two_5k) = build_strip_thinking_5k_turns(&tokenizer, &model_id);
    let (turn_one_cross, turn_two_cross) = build_block_crossing_turns(&tokenizer, &model_id);
    let pinned_requests = build_pinned_document_requests(&tokenizer, &model_id);
    let mut samples = Vec::new();
    let started_all = Instant::now();

    for (regime_index, (regime, limit_bytes)) in [
        ("resident_32gb", RESIDENT_LIMIT_BYTES),
        ("streaming_16gb", CONSTRAINED_STREAMING_LIMIT_BYTES),
    ]
    .into_iter()
    .enumerate()
    {
        eprintln!(
            "[measurement] regime {}/2 ({regime}, {:.1} GB) starting (elapsed {:.1}s)",
            regime_index + 1,
            limit_bytes as f64 / BYTES_PER_GB as f64,
            started_all.elapsed().as_secs_f64()
        );
        measure_strip_thinking_regime(
            regime,
            limit_bytes,
            &model_directory,
            &tokenizer,
            &turn_one_5k,
            &turn_two_5k,
            &mut samples,
        )
        .await;
        measure_block_crossing_regime(
            regime,
            limit_bytes,
            &model_directory,
            &tokenizer,
            &turn_one_cross,
            &turn_two_cross,
            &mut samples,
        )
        .await;
        measure_pinned_document_regime(
            regime,
            limit_bytes,
            &model_directory,
            &tokenizer,
            &pinned_requests,
            &mut samples,
        )
        .await;
    }

    print_latency_table(&samples);
    run_mlx_profiler_live_vs_ssd_verdict(&model_directory, &tokenizer, &turn_one_5k, &turn_two_5k)
        .await;
}

async fn measure_strip_thinking_regime(
    regime: &'static str,
    limit_bytes: u64,
    model_directory: &Path,
    tokenizer: &Qwen3_5Tokenizer,
    turn_one: &[u32],
    turn_two: &[u32],
    samples: &mut Vec<LatencySample>,
) {
    let cold = measure_two_turn_mode(
        model_directory,
        tokenizer,
        None,
        false,
        limit_bytes,
        turn_one,
        turn_two,
        false,
    )
    .await;
    samples.push(sample_from_metrics(
        regime,
        "a_5k_strip_think",
        "cold",
        cold,
    ));

    let ssd_dir = tempfile::tempdir().expect("tempdir for SSD strip-think should create");
    let ssd = measure_two_turn_mode(
        model_directory,
        tokenizer,
        Some(ssd_dir.path()),
        false,
        limit_bytes,
        turn_one,
        turn_two,
        false,
    )
    .await;
    samples.push(sample_from_metrics(
        regime,
        "a_5k_strip_think",
        "ssd_restore",
        ssd,
    ));

    let live_dir = tempfile::tempdir().expect("tempdir for live rewind should create");
    let live = measure_two_turn_mode(
        model_directory,
        tokenizer,
        Some(live_dir.path()),
        true,
        limit_bytes,
        turn_one,
        turn_two,
        false,
    )
    .await;
    samples.push(sample_from_metrics(
        regime,
        "a_5k_strip_think",
        "live_rewind",
        live,
    ));
}

async fn measure_block_crossing_regime(
    regime: &'static str,
    limit_bytes: u64,
    model_directory: &Path,
    tokenizer: &Qwen3_5Tokenizer,
    turn_one: &[u32],
    turn_two: &[u32],
    samples: &mut Vec<LatencySample>,
) {
    let cold = measure_two_turn_mode(
        model_directory,
        tokenizer,
        None,
        false,
        limit_bytes,
        turn_one,
        turn_two,
        false,
    )
    .await;
    samples.push(sample_from_metrics(
        regime,
        "b_7950_to_8300_cross",
        "cold",
        cold,
    ));

    let cross_dir = tempfile::tempdir().expect("tempdir for block-crossing should create");
    let cross = measure_two_turn_mode(
        model_directory,
        tokenizer,
        Some(cross_dir.path()),
        false,
        limit_bytes,
        turn_one,
        turn_two,
        true,
    )
    .await;
    samples.push(sample_from_metrics(
        regime,
        "b_7950_to_8300_cross",
        "tail_restore",
        cross,
    ));
}

async fn measure_pinned_document_regime(
    regime: &'static str,
    limit_bytes: u64,
    model_directory: &Path,
    tokenizer: &Qwen3_5Tokenizer,
    pinned_requests: &[TextInferenceRequest],
    samples: &mut Vec<LatencySample>,
) {
    let cache_dir = tempfile::tempdir().expect("tempdir for pinned Q&A should create");
    let mut follow_up_ttft_sum = 0.0;
    let mut follow_up_restored = 0_u32;
    let mut follow_up_ssd_bytes = 0_u64;
    let mut follow_up_evicted = 0_u64;
    let mut follow_up_eviction_delta = 0_u64;

    for (question_index, template_request) in pinned_requests.iter().enumerate() {
        let mut engine =
            load_engine(model_directory, Some(cache_dir.path()), false, limit_bytes).await;
        run_warmup_pass(
            &mut engine,
            &template_request.input_token_ids()[..64],
            tokenizer.image_pad_token_id(),
        )
        .await;
        let metrics = run_single_request_metrics(
            &mut engine,
            template_request.clone(),
            Some(cache_dir.path()),
        )
        .await;
        if question_index == 0 {
            wait_for_published_blocks(&engine, 1).await;
            samples.push(sample_from_metrics(
                regime,
                "c_3200_pinned_qa",
                "q1_cold_pin",
                metrics,
            ));
        } else {
            follow_up_ttft_sum += metrics.ttft_elapsed.as_secs_f64() * 1_000.0;
            follow_up_restored = metrics.restored_tokens;
            follow_up_ssd_bytes = metrics.ssd_bytes_read;
            follow_up_evicted = follow_up_evicted.saturating_add(metrics.expert_bytes_evicted);
            follow_up_eviction_delta =
                follow_up_eviction_delta.saturating_add(metrics.expert_eviction_delta);
        }
    }
    let follow_up_count = (pinned_requests.len() - 1).max(1) as f64;
    samples.push(LatencySample {
        regime,
        scenario: "c_3200_pinned_qa",
        mode: "q2_to_q5_avg",
        restored_tokens: follow_up_restored,
        ttft_ms: follow_up_ttft_sum / follow_up_count,
        ssd_bytes_read: follow_up_ssd_bytes,
        expert_bytes_evicted: follow_up_evicted,
        expert_eviction_delta: follow_up_eviction_delta,
    });
}

#[allow(clippy::too_many_arguments)]
async fn measure_two_turn_mode(
    model_directory: &Path,
    tokenizer: &Qwen3_5Tokenizer,
    cache_directory: Option<&Path>,
    enable_live_adoption: bool,
    limit_bytes: u64,
    turn_one_tokens: &[u32],
    turn_two_tokens: &[u32],
    restart_between_turns: bool,
) -> TurnRunMetrics {
    let mut engine = load_engine(
        model_directory,
        cache_directory,
        enable_live_adoption,
        limit_bytes,
    )
    .await;
    run_warmup_pass(
        &mut engine,
        &turn_one_tokens[..64],
        tokenizer.image_pad_token_id(),
    )
    .await;
    let turn_one_request =
        simple_one_token_request(RequestId::new(10_001), turn_one_tokens, tokenizer);
    let _ = run_single_request_metrics(&mut engine, turn_one_request, cache_directory).await;
    if cache_directory.is_some() {
        wait_for_published_blocks(&engine, 1).await;
    }
    if restart_between_turns {
        drop(engine);
        engine = load_engine(
            model_directory,
            cache_directory,
            enable_live_adoption,
            limit_bytes,
        )
        .await;
        run_warmup_pass(
            &mut engine,
            &turn_one_tokens[..64],
            tokenizer.image_pad_token_id(),
        )
        .await;
    }
    let turn_two_request =
        simple_one_token_request(RequestId::new(10_002), turn_two_tokens, tokenizer);
    run_single_request_metrics(&mut engine, turn_two_request, cache_directory).await
}

async fn run_mlx_profiler_live_vs_ssd_verdict(
    model_directory: &Path,
    tokenizer: &Qwen3_5Tokenizer,
    turn_one_tokens: &[u32],
    turn_two_tokens: &[u32],
) {
    let runtime_handle = tokio::runtime::Handle::current();
    let cache_dir = tempfile::tempdir().expect("profiler cache tempdir should create");
    let mut engine = load_engine(
        model_directory,
        Some(cache_dir.path()),
        true,
        RESIDENT_LIMIT_BYTES,
    )
    .await;
    run_warmup_pass(&mut engine, &[], tokenizer.image_pad_token_id()).await;
    // Seed both `astro_ssd_prompt_cache` blocks + partial tail on disk once.
    let _ = run_single_request_metrics(
        &mut engine,
        simple_one_token_request(RequestId::new(11_000), turn_one_tokens, tokenizer),
        Some(cache_dir.path()),
    )
    .await;
    wait_for_published_blocks(&engine, 1).await;

    // Share one loaded 35B model across both procedures so two full models
    // never sit in unified memory at once and weight residency stays identical.
    let shared_engine = std::rc::Rc::new(std::cell::RefCell::new(engine));
    let report_dir = tempfile::tempdir().expect("profiler report tempdir should create");
    let mut ssd_proc = build_turn_two_procedure(
        "ssd-restore-5k",
        runtime_handle.clone(),
        std::rc::Rc::clone(&shared_engine),
        turn_one_tokens,
        turn_two_tokens,
        tokenizer.image_pad_token_id(),
        false,
        12_000,
    );
    let mut live_proc = build_turn_two_procedure(
        "live-rewind-5k",
        runtime_handle,
        shared_engine,
        turn_one_tokens,
        turn_two_tokens,
        tokenizer.image_pad_token_id(),
        true,
        13_000,
    );
    let comparison = tokio::task::block_in_place(|| {
        compare_procedures(
            &mut ssd_proc,
            &mut live_proc,
            ReportLocation {
                title: "agent-prefix-5k-ssd-vs-live-rewind",
                directory: report_dir.path(),
                file_base: "agent-prefix-5k",
            },
        )
    })
    .expect("mlx-performance-profiler paired comparison should succeed");
    print_profiler_comparison(&comparison);
}

#[allow(clippy::too_many_arguments)]
fn build_turn_two_procedure(
    name: &'static str,
    runtime_handle: tokio::runtime::Handle,
    engine: std::rc::Rc<std::cell::RefCell<Qwen3_5TextEngine>>,
    turn_one_tokens: &[u32],
    turn_two_tokens: &[u32],
    image_pad_token_id: u32,
    retain_turn_one_live: bool,
    next_request_id: u64,
) -> TurnTwoMeasuredProcedure {
    TurnTwoMeasuredProcedure {
        name,
        runtime_handle,
        engine,
        turn_one_tokens: turn_one_tokens.to_vec(),
        turn_two_tokens: turn_two_tokens.to_vec(),
        image_pad_token_id,
        retain_turn_one_live,
        next_request_id,
    }
}

fn print_profiler_comparison(comparison: &mlx_performance_profiler::ProcedureComparison) {
    eprintln!(
        "\n=== mlx-performance-profiler verdict (ssd_restore vs live_rewind, 5,000 tokens) ==="
    );
    eprintln!(
        "duration_verdict={:?} ssd_median_ms={:.2} live_median_ms={:.2} gpu_busy_ssd_ms={:.2} gpu_busy_live_ms={:.2} gpu_idle_ssd_ms={:.2} gpu_idle_live_ms={:.2} launches_ssd={} launches_live={} blocking_waits_ssd={:.0} blocking_waits_live={:.0}",
        comparison.duration.verdict,
        comparison.duration.baseline_median_microseconds / 1_000.0,
        comparison.duration.candidate_median_microseconds / 1_000.0,
        comparison.gpu_busy.baseline_median_microseconds / 1_000.0,
        comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        comparison.gpu_idle.baseline_median_microseconds / 1_000.0,
        comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
        comparison.baseline.kernel_launch_count,
        comparison.candidate.kernel_launch_count,
        comparison.baseline.median_blocking_wait_count,
        comparison.candidate.median_blocking_wait_count,
    );
}

struct TurnTwoMeasuredProcedure {
    name: &'static str,
    runtime_handle: tokio::runtime::Handle,
    engine: std::rc::Rc<std::cell::RefCell<Qwen3_5TextEngine>>,
    turn_one_tokens: Vec<u32>,
    turn_two_tokens: Vec<u32>,
    image_pad_token_id: u32,
    retain_turn_one_live: bool,
    next_request_id: u64,
}

impl MeasuredProcedure for TurnTwoMeasuredProcedure {
    fn name(&self) -> &str {
        self.name
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.next_request_id += 1;
        // For the SSD baseline, run a short unrelated prompt so the retained
        // live session no longer matches Turn 2 and Turn 2 must restore from
        // `astro_ssd_prompt_cache`. For live rewind, run Turn 1 so the live
        // session sits warm at Turn 1's checkpoint.
        let prep_tokens = if self.retain_turn_one_live {
            self.turn_one_tokens.clone()
        } else {
            (10..42).collect()
        };
        let request = TextInferenceRequest::new_sampling(
            RequestId::new(self.next_request_id),
            prep_tokens,
            1,
            0,
            1_000,
            None,
        )
        .with_image_pad_token_id(self.image_pad_token_id)
        .with_thinking_configuration(false, None, Vec::new(), Vec::new());
        let mut engine = self.engine.borrow_mut();
        self.runtime_handle
            .block_on(run_one_token_only(&mut engine, request))
    }

    fn run(&mut self) -> Result<(), String> {
        self.next_request_id += 1;
        // Vary the suffix's first new token per round so `turn_two` never
        // caches itself on disk across rounds and both procedures prefill the
        // exact same 24-token suffix after restoring 4,999 prefix tokens.
        let mut round_tokens = self.turn_two_tokens.clone();
        let prefix_len = self.turn_one_tokens.len().saturating_sub(1);
        if let Some(slot) = round_tokens.get_mut(prefix_len) {
            *slot = 500 + (self.next_request_id % 500) as u32;
        }
        let request = TextInferenceRequest::new_sampling(
            RequestId::new(self.next_request_id),
            round_tokens,
            1,
            0,
            1_000,
            None,
        )
        .with_image_pad_token_id(self.image_pad_token_id)
        .with_thinking_configuration(false, None, Vec::new(), Vec::new());
        let mut engine = self.engine.borrow_mut();
        self.runtime_handle
            .block_on(run_one_token_only(&mut engine, request))
    }
}

async fn run_one_token_only(
    engine: &mut Qwen3_5TextEngine,
    request: TextInferenceRequest,
) -> Result<(), String> {
    let request_id = request.request_id();
    engine
        .start_generation(request)
        .await
        .map_err(|error| format!("start_generation failed: {error}"))?;
    loop {
        match engine
            .decode_next_token(request_id)
            .await
            .map_err(|error| format!("decode_next_token failed: {error}"))?
        {
            GeneratedToken::TokenId { .. } | GeneratedToken::EndOfSequence => return Ok(()),
            GeneratedToken::PrefillProgress { .. }
            | GeneratedToken::PromptProcessingPhaseStarted { .. }
            | GeneratedToken::GenerationPreparationStarted { .. } => {}
        }
    }
}

async fn run_single_request_metrics(
    engine: &mut Qwen3_5TextEngine,
    request: TextInferenceRequest,
    cache_directory: Option<&Path>,
) -> TurnRunMetrics {
    let stats_before = engine.astro_expert_cache_statistics_for_tests().await.ok();
    let request_id = request.request_id();
    let started_at = Instant::now();
    let start = engine
        .start_generation(request)
        .await
        .expect("measurement turn should start");
    let restored_tokens = start.astro_ssd_prompt_cache_restored_token_count();
    let diagnostics = start.astro_ssd_prompt_cache_diagnostics().cloned();
    loop {
        match engine
            .decode_next_token(request_id)
            .await
            .expect("measurement turn should advance")
        {
            GeneratedToken::TokenId { .. } | GeneratedToken::EndOfSequence => break,
            GeneratedToken::PrefillProgress { .. }
            | GeneratedToken::PromptProcessingPhaseStarted { .. }
            | GeneratedToken::GenerationPreparationStarted { .. } => {}
        }
    }
    let ttft_elapsed = started_at.elapsed();
    let stats_after = engine.astro_expert_cache_statistics_for_tests().await.ok();
    let expert_eviction_delta = match (stats_before, stats_after) {
        (Some(before), Some(after)) => after.eviction_count.saturating_sub(before.eviction_count),
        _ => 0,
    };
    let expert_bytes_evicted = diagnostics.as_ref().map_or(0, |diag| {
        diag.expert_bytes_reclaimed_for_restore
            .saturating_add(diag.expert_bytes_reclaimed_for_publication)
    });
    let used_ssd_restore = restored_tokens > 0
        && diagnostics
            .as_ref()
            .and_then(|d| d.in_memory_prefix_adoption)
            != Some(ipc_protocol::WorkerInMemoryPrefixAdoptionOutcome::Adopted);
    let ssd_bytes_read = if used_ssd_restore {
        cache_directory.map_or(0, directory_safetensors_bytes)
    } else {
        0
    };
    TurnRunMetrics {
        restored_tokens,
        ttft_elapsed,
        ssd_bytes_read,
        expert_bytes_evicted,
        expert_eviction_delta,
    }
}

async fn run_warmup_pass(
    engine: &mut Qwen3_5TextEngine,
    _warmup_tokens: &[u32],
    image_pad_token_id: u32,
) {
    let warmup_tokens: Vec<u32> = (10..74).collect();
    let request = TextInferenceRequest::new_sampling(
        RequestId::new(10_000),
        warmup_tokens,
        1,
        0,
        1_000,
        None,
    )
    .with_image_pad_token_id(image_pad_token_id)
    .with_thinking_configuration(false, None, Vec::new(), Vec::new());
    let _ = _warmup_tokens;
    run_one_token_only(engine, request)
        .await
        .expect("warmup pass should succeed");
}

async fn wait_for_published_blocks(engine: &Qwen3_5TextEngine, minimum_blocks: u64) {
    for _ in 0..80 {
        if let Ok(Some(WorkerEvent::AstroSsdPromptCacheStats {
            astro_ssd_prompt_cache_sequence_state_block_count,
            ..
        })) = engine.collect_astro_ssd_prompt_cache_stats().await
            && astro_ssd_prompt_cache_sequence_state_block_count >= minimum_blocks
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}
