//! Served prefill and decode confirmation (including Dual ANE+GPU concurrent
//! overlap A-B-A verification when `astronomical-ane-prefill.json` is present)
//! for isolated `qwen4-hybrid` models (`qwen4_moe` at native `T = 1.0` and
//! `qwen4_exp` `Flash-Next` at `T = 0.7`, Epic #3765).
//!
//! Pair with `cargo measure sorted-expert-matmul-served-chunk-4096` for
//! 12-round `mlx-performance-profiler` bit-exactness and tiled sorted-expert
//! (`GS = 64` and `GS = 32`) GPU verdicts.
//!
//! Run with:
//! `cargo measure qwen4-hybrid-profiler-audit --configuration PATH`

use std::path::Path;

use model_serving::Qwen4HybridChatFamily;
use qwen4_hybrid::Qwen3_5ArtifactValidator;
use serial_test::file_serial;

use super::hybrid_family_profiler_support::resolve_audit_run_inputs;
use super::served_chat_throughput_harness::{
    derive_portable_model_identifier, long_coding_prompt_text, run_chat_family_served_confirmation,
    run_served_chat_request, start_served_chat_family_runtime,
};

const SERVED_LOG_TAG: &str = "qwen4-hybrid-served";

#[tokio::test]
#[ignore = "confirms an installed qwen4-hybrid model via cargo measure qwen4-hybrid-profiler-audit --configuration PATH"]
#[file_serial]
async fn should_profile_and_confirm_qwen4_hybrid_prefill_and_decode() {
    let _gpu_guard = crate::common::direct_mlx_test_guard().await;
    let (model_directory, memory_limit_bytes, _) = resolve_audit_run_inputs(36, None);

    let validated = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 512)
        .expect("qwen4-hybrid artifact validates");
    // Qwen4 MoE (256 experts) must always run at native temperature = 1.0;
    // Qwen3.8-Flash-Next (512 experts, MTP) runs coding confirmation at T = 0.7.
    let is_flash_next_512e = validated.config().expert_count() >= 512;
    let temperature_thousandths = if is_flash_next_512e { 700 } else { 1_000 };
    let decode_tokens = if is_flash_next_512e { 128 } else { 256 };
    drop(validated);

    if model_directory
        .join("astronomical-ane-prefill.json")
        .is_file()
    {
        run_same_sitting_ane_prefill_aba(
            &model_directory,
            memory_limit_bytes,
            temperature_thousandths,
        )
        .await;
    }

    run_chat_family_served_confirmation::<Qwen4HybridChatFamily>(
        SERVED_LOG_TAG,
        &model_directory,
        memory_limit_bytes,
        temperature_thousandths,
        decode_tokens,
    )
    .await;
}

#[tokio::test]
#[ignore = "12-round mlx-performance-profiler compare_procedures audit of Dual ANE+GPU prefill gpu_busy/gpu_idle/hand-offs"]
#[file_serial]
async fn should_profile_qwen4_dual_ane_prefill_procedures() {
    use std::cell::RefCell;

    use super::served_chat_throughput_harness::SYNTHETIC_CODING_FIXTURE;

    let _gpu_guard = crate::common::direct_mlx_test_guard().await;
    let (model_directory, memory_limit_bytes, _) = resolve_audit_run_inputs(36, None);
    let (model, tokenizer) =
        load_resident_qwen4_with_ane_prefill(&model_directory, memory_limit_bytes);
    let encoded = tokenizer
        .encode_prompt(SYNTHETIC_CODING_FIXTURE)
        .expect("encode coding fixture");
    let tokens_8k: Vec<u32> = encoded.iter().copied().cycle().take(8_192).collect();
    let tokens_4k = &tokens_8k[..4_096];
    let model_cell = RefCell::new(model);
    let report_dir = tempfile::tempdir().expect("report dir");

    for (label, tokens, gpu_span, ane_span) in [
        ("2x4096-lookahead", tokens_8k.as_slice(), 4_096, 4_096),
        ("4096-2x2048-lookahead", tokens_4k, 4_096, 2_048),
    ] {
        run_dual_ane_prefill_race(
            &model_cell,
            report_dir.path(),
            label,
            tokens,
            gpu_span,
            ane_span,
        );
    }

    // Release the direct model before starting the served 50K A1-B1-B2-A2
    // confirmation so the served engine owns the full 36 GiB memory ceiling.
    drop(model_cell);

    let prompt_50k: String = std::iter::repeat_n(SYNTHETIC_CODING_FIXTURE, 7)
        .collect::<Vec<_>>()
        .join("\n\n");
    run_same_sitting_ane_prefill_abba(
        "50k-served",
        &model_directory,
        memory_limit_bytes,
        1_000,
        &prompt_50k,
    )
    .await;
}

struct LayerMajorPrefillProcedure<'a> {
    name: &'static str,
    model: &'a std::cell::RefCell<qwen4_hybrid::Qwen3_5TextModel>,
    tokens: &'a [u32],
    span_tokens: usize,
    ane_enabled: bool,
    decoder_state: Option<qwen4_hybrid::RequestDecoderStateStack>,
}

impl mlx_performance_profiler::MeasuredProcedure for LayerMajorPrefillProcedure<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn prepare(&mut self) -> Result<(), String> {
        use qwen4_hybrid::Qwen4ExpModelBaseExt as _;
        let model = self.model.borrow();
        if let Some(se) = model
            .base
            .optional_accelerators
            .shared_expert_overlap_engine
            .as_deref()
        {
            se.set_paused(!self.ane_enabled);
        }
        if let Some(attn) = model
            .base
            .optional_accelerators
            .attention_in_engine
            .as_deref()
        {
            attn.set_paused(!self.ane_enabled);
        }
        let mut state = model
            .base
            .empty_request_decoder_state_matching_loaded_weights(512)
            .map_err(|err| err.to_string())?;
        model
            .base
            .flash_next()
            .record_qwen4_exp_forward_tokens(&mut state, self.tokens.to_vec())
            .map_err(|err| err.to_string())?;
        self.decoder_state = Some(state);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.model.borrow();
        let state = self.decoder_state.as_mut().expect("prepared state");
        let logits = model
            .prefill_prompt_layer_major(self.tokens, 0, self.span_tokens, state)
            .map_err(|err| err.to_string())?;
        model
            .runtime()
            .evaluate_arrays(&[&logits])
            .map_err(|err| err.to_string())?;
        Ok(())
    }
}

fn load_resident_qwen4_with_ane_prefill(
    model_directory: &Path,
    memory_limit_bytes: usize,
) -> (
    qwen4_hybrid::Qwen3_5TextModel,
    qwen4_hybrid::Qwen3_5Tokenizer,
) {
    use ipc_protocol::worker_chunking_test_support::worker_chunking_with_prompt_chunks;
    use model_primitives::PerformanceAttribution;
    use model_serving::inference_engine::LoadProgressReporter;
    use qwen4_hybrid::qwen3_5_core::neural_engine::neural_engine_mixer_out_lifecycle::attach_qwen_ane_mixer_out_thermal_offload;
    use qwen4_hybrid::{
        Qwen3_5TextModel, Qwen3_5Tokenizer, Qwen4ExpModelBaseExt as _,
        TextModelChunkingConfiguration,
    };
    use runtime_integration::{MlxMemoryLimits, MlxRuntime};

    use super::served_chat_throughput_harness::{
        DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES, discover_sibling_neural_engine_program_directory,
    };

    let runtime = MlxRuntime::initialize(
        MlxMemoryLimits::new(
            memory_limit_bytes,
            DEFAULT_MLX_BUFFER_CACHE_LIMIT_BYTES.min(memory_limit_bytes),
        )
        .expect("valid MLX memory limits"),
    )
    .expect("initialize MLX runtime");
    let validated = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 4_096)
        .expect("validate Qwen4 artifact");
    let tokenizer =
        Qwen3_5Tokenizer::from_validated_artifact(&validated).expect("load Qwen4 tokenizer");
    let chunking = TextModelChunkingConfiguration::new(512, 0, 3).expect("valid chunking");
    let mut model = Qwen3_5TextModel::load_with_performance_attribution(
        runtime,
        validated,
        model_directory,
        true,
        chunking,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("load Qwen4 model");
    assert!(
        model
            .hold_every_layer_in_memory()
            .expect("hold every layer in memory"),
        "36 GiB ceiling must seat Qwen4 resident in astro_expert_cache"
    );
    model.base.flash_next_mut().enable_fused_lane_mixing();
    model.base.enable_fused_moe_decode();
    model.base.fuse_shared_input_projections();

    let mut worker_chunking = worker_chunking_with_prompt_chunks(None, 4_096);
    worker_chunking.experimental_neural_engine_prefill_enabled = true;
    worker_chunking.neural_engine_prefill_mode = Some("on".to_owned());
    let program_cache_dir = discover_sibling_neural_engine_program_directory(model_directory);
    let payload_bytes = model
        .expert_pager
        .as_ref()
        .and_then(|p| p.complete_expert_payload_byte_count().ok())
        .unwrap_or(0);
    let attach_status = attach_qwen_ane_mixer_out_thermal_offload(
        &mut model.base,
        payload_bytes,
        &worker_chunking,
        program_cache_dir.as_deref(),
        &LoadProgressReporter::from_optional_sender(None),
    );
    eprintln!("[qwen4-ane-profiler] attached status={attach_status:?}");
    (model, tokenizer)
}

fn run_dual_ane_prefill_race(
    model_cell: &std::cell::RefCell<qwen4_hybrid::Qwen3_5TextModel>,
    report_dir: &Path,
    label: &'static str,
    tokens: &[u32],
    gpu_span: usize,
    ane_span: usize,
) {
    use mlx_performance_profiler::{MeasuredProcedure, ReportLocation, compare_procedures};

    let mut baseline = LayerMajorPrefillProcedure {
        name: "gpu-only",
        model: model_cell,
        tokens,
        span_tokens: gpu_span,
        ane_enabled: false,
        decoder_state: None,
    };
    let mut candidate = LayerMajorPrefillProcedure {
        name: "ane-pipelined",
        model: model_cell,
        tokens,
        span_tokens: ane_span,
        ane_enabled: true,
        decoder_state: None,
    };
    baseline
        .prepare()
        .and_then(|()| baseline.run())
        .expect("gpu warmup");
    candidate
        .prepare()
        .and_then(|()| candidate.run())
        .expect("ane warmup");
    let cmp = compare_procedures(
        &mut baseline,
        &mut candidate,
        ReportLocation {
            title: label,
            directory: report_dir,
            file_base: label,
        },
    )
    .expect("compare_procedures");
    let base_ms = cmp.duration.baseline_median_microseconds / 1_000.0;
    let cand_ms = cmp.duration.candidate_median_microseconds / 1_000.0;
    eprintln!(
        "[qwen4-ane-profiler] race={label} tokens={} verdict={:?} faster={}/{} \
         duration_ms={base_ms:.1}->{cand_ms:.1} speedup={:.3}x \
         tps={:.1}->{:.1} gpu_busy_ms={:.1}->{:.1} gpu_idle_ms={:.1}->{:.1} \
         cbs={:.0}->{:.0} waits={:.0}->{:.0} wait_ms={:.1}->{:.1} \
         launches={}->{} underfilled={:?}->{:?}",
        tokens.len(),
        cmp.duration.verdict,
        cmp.duration.rounds_candidate_faster,
        cmp.duration.round_count,
        base_ms / cand_ms.max(1e-6),
        tokens.len() as f64 / (base_ms / 1_000.0),
        tokens.len() as f64 / (cand_ms / 1_000.0),
        cmp.gpu_busy.baseline_median_microseconds / 1_000.0,
        cmp.gpu_busy.candidate_median_microseconds / 1_000.0,
        cmp.gpu_idle.baseline_median_microseconds / 1_000.0,
        cmp.gpu_idle.candidate_median_microseconds / 1_000.0,
        cmp.baseline.median_command_buffer_count,
        cmp.candidate.median_command_buffer_count,
        cmp.baseline.median_blocking_wait_count,
        cmp.candidate.median_blocking_wait_count,
        cmp.baseline.median_blocking_wait_microseconds / 1_000.0,
        cmp.candidate.median_blocking_wait_microseconds / 1_000.0,
        cmp.baseline.kernel_launch_count,
        cmp.candidate.kernel_launch_count,
        cmp.baseline.launches_unable_to_fill_the_gpu,
        cmp.candidate.launches_unable_to_fill_the_gpu,
    );
}

async fn run_same_sitting_ane_prefill_abba(
    label: &str,
    model_directory: &Path,
    memory_limit_bytes: usize,
    temperature_thousandths: u16,
    prompt_text: &str,
) {
    let prompt_cache_tempdir = tempfile::tempdir().expect("temporary cache dir");
    let model_identifier = derive_portable_model_identifier(model_directory);

    let ane_a1 = measure_single_uncached_prefill_metrics(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        true,
        prompt_text,
        temperature_thousandths,
    )
    .await;
    let gpu_b1 = measure_single_uncached_prefill_metrics(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        false,
        prompt_text,
        temperature_thousandths,
    )
    .await;
    let gpu_b2 = measure_single_uncached_prefill_metrics(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        false,
        prompt_text,
        temperature_thousandths,
    )
    .await;
    let ane_a2 = measure_single_uncached_prefill_metrics(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        true,
        prompt_text,
        temperature_thousandths,
    )
    .await;
    let ane_mean_tps = 0.5 * (ane_a1.prefill_tokens_per_second + ane_a2.prefill_tokens_per_second);
    let gpu_mean_tps = 0.5 * (gpu_b1.prefill_tokens_per_second + gpu_b2.prefill_tokens_per_second);
    eprintln!(
        "[qwen4-ane-profiler] race={label} tokens={} ane_a1_tps={:.1} gpu_b1_tps={:.1} \
         gpu_b2_tps={:.1} ane_a2_tps={:.1} gpu_mean_tps={gpu_mean_tps:.1} \
         ane_mean_tps={ane_mean_tps:.1} speedup={:.3}x",
        ane_a1.prompt_token_count,
        ane_a1.prefill_tokens_per_second,
        gpu_b1.prefill_tokens_per_second,
        gpu_b2.prefill_tokens_per_second,
        ane_a2.prefill_tokens_per_second,
        ane_mean_tps / gpu_mean_tps.max(1e-6),
    );
}

async fn run_same_sitting_ane_prefill_aba(
    model_directory: &Path,
    memory_limit_bytes: usize,
    temperature_thousandths: u16,
) {
    let prompt_cache_tempdir = tempfile::tempdir().expect("temporary cache dir");
    let model_identifier = derive_portable_model_identifier(model_directory);
    let long_prompt = long_coding_prompt_text();

    let ane_on_first = measure_single_uncached_prefill(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        true,
        &long_prompt,
        temperature_thousandths,
    )
    .await;
    let pure_gpu = measure_single_uncached_prefill(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        false,
        &long_prompt,
        temperature_thousandths,
    )
    .await;
    let ane_on_second = measure_single_uncached_prefill(
        model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        true,
        &long_prompt,
        temperature_thousandths,
    )
    .await;
    let ane_mean_tps = 0.5 * (ane_on_first + ane_on_second);
    eprintln!(
        "[{SERVED_LOG_TAG}-ane-aba] model={model_identifier} ane_a1_tps={ane_on_first:.1} \
         gpu_only_b_tps={pure_gpu:.1} ane_a2_tps={ane_on_second:.1} \
         ane_mean_tps={ane_mean_tps:.1} speedup={:.3}x",
        ane_mean_tps / pure_gpu.max(1e-6),
    );
}

async fn measure_single_uncached_prefill(
    model_directory: &Path,
    model_identifier: &str,
    memory_limit_bytes: usize,
    cache_dir: &Path,
    ane_enabled: bool,
    long_prompt: &str,
    temperature_thousandths: u16,
) -> f64 {
    measure_single_uncached_prefill_metrics(
        model_directory,
        model_identifier,
        memory_limit_bytes,
        cache_dir,
        ane_enabled,
        long_prompt,
        temperature_thousandths,
    )
    .await
    .prefill_tokens_per_second
}

async fn measure_single_uncached_prefill_metrics(
    model_directory: &Path,
    model_identifier: &str,
    memory_limit_bytes: usize,
    cache_dir: &Path,
    ane_enabled: bool,
    prompt_text: &str,
    temperature_thousandths: u16,
) -> super::served_chat_throughput_harness::ServedChatRequestMetrics {
    let mut runtime = start_served_chat_family_runtime::<Qwen4HybridChatFamily>(
        model_directory,
        model_identifier,
        memory_limit_bytes,
        cache_dir,
        false,
        ane_enabled,
    )
    .await;
    // Warm up on a ~4K coding prefix so ANE programs, Metal pipelines, and
    // resident caches settle before measuring the full target prompt.
    let warmup_prompt = long_coding_prompt_text();
    let _ = run_served_chat_request(
        &runtime.generation_processor,
        &mut runtime.inference_engine,
        model_identifier,
        1,
        &warmup_prompt,
        1,
        temperature_thousandths,
    )
    .await;
    run_served_chat_request(
        &runtime.generation_processor,
        &mut runtime.inference_engine,
        model_identifier,
        2,
        prompt_text,
        1,
        temperature_thousandths,
    )
    .await
}
