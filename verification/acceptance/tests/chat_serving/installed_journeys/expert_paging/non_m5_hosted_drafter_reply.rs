//! Hosted DFlash2 drafting on Apple GPUs without the M5 matrix units
//! (issue #2649).
//!
//! Forces all M5 matrix-unit kernel families (`row_batched_matmul`,
//! `quantized_kv_attention`, `sorted_expert_matmul`,
//! `sorted_expert_tiled_matmul*`) unsupported while keeping the standard Metal
//! 3 kernels (`gated_delta_sequence`, `gdn_decode_prework`, `gdn_tree_prework`,
//! etc.) supported — exercising the exact M1–M4 code path through the full
//! serving engine: MLX-layout target projections, 4-bit MLX-layout drafter
//! weights, single-call MLX masked tree attention, `DraftPolicy`, and
//! `DraftRoundPayoff`.

use std::time::{Duration, Instant};

use ipc_protocol::{DraftModelStatus, RequestId, WorkerEvent};
use model_serving::{
    CustomKernelVerdict, KernelUnsupportedReason, Qwen3_5ArtifactValidator,
    Qwen3_5TextEngineTestControls, WorkerKernelCapabilities,
    install_forced_worker_verdicts_for_tests,
};
use serial_test::serial;
use tokio::time::timeout;

use super::hosted_drafter_reply::{
    assert_drafting_left_nothing_unaccounted, measured_memory_governor_reading,
};
use super::streamed_reply_requests as reply_requests;
use crate::serving_acceptance::support::performance_attribution::{
    self as engine_support, GenerationSampling, PagingExperimentEngine, RequestAttribution,
    run_generation_with_request_attribution,
};
use crate::serving_acceptance::support::romeo_and_juliet;

const CONTRACT_TIMEOUT: Duration = Duration::from_secs(420);
const WARMUP_PROMPT_TOKENS: usize = 256;
const WARMUP_OUTPUT_TOKENS: u16 = 32;
const CODE_PROMPT_TOKENS: usize = 1_024;
const ESSAY_PROMPT_TOKENS: usize = 1_024;
const MEASURED_OUTPUT_TOKENS: u16 = 256;
const BYTES_PER_GB: f64 = 1_073_741_824.0;

#[tokio::test]
#[ignore = "verifies and measures non-M5 (MLX-layout) DFlash2 drafting on code and essay"]
#[serial]
async fn should_load_and_draft_with_paired_drafter_without_m5_matrix_units() {
    timeout(CONTRACT_TIMEOUT, run_non_m5_drafter_contract())
        .await
        .expect("the non-M5 hosted drafter contract must finish within its budget");
}

#[tokio::test]
#[ignore = "verifies KernelsUnavailable when standard Metal 3 gated-delta tree kernels fail"]
#[serial]
async fn should_report_kernels_unavailable_when_metal3_tree_kernels_are_unsupported() {
    timeout(CONTRACT_TIMEOUT, run_all_kernels_unavailable_contract())
        .await
        .expect("the all-kernels-unavailable drafter contract must finish within its budget");
}

fn forced_non_m5_worker_kernel_capabilities() -> WorkerKernelCapabilities {
    use model_serving::kernel_capability::{
        GATED_DELTA_BOUNDARY_CHECKPOINT, GATED_DELTA_SEQUENCE, GDN_DECODE_PREWORK,
        GDN_TREE_PREWORK, PRISM_HADAMARD_SIGNED_ROTATION, QUANTIZED_KV_ATTENTION,
        ROW_BATCHED_MATMUL, SORTED_EXPERT_MATMUL, SORTED_EXPERT_SHARED_COMBINATION,
        SORTED_EXPERT_TILED_MATMUL, SORTED_EXPERT_TILED_MATMUL_2BIT,
        SORTED_EXPERT_TILED_MATMUL_5BIT, SORTED_EXPERT_TILED_MATMUL_6BIT,
        SORTED_EXPERT_TILED_MATMUL_8BIT, SORTED_EXPERT_WEIGHTED_SUM,
    };
    let no_matrix_units = || {
        CustomKernelVerdict::Unsupported(KernelUnsupportedReason::Compilation {
            description: "simulated non-M5 Apple GPU without matrix units".to_owned(),
        })
    };
    let kernel_verdicts: Vec<_> = [
        GATED_DELTA_SEQUENCE,
        GATED_DELTA_BOUNDARY_CHECKPOINT,
        GDN_DECODE_PREWORK,
        GDN_TREE_PREWORK,
        SORTED_EXPERT_WEIGHTED_SUM,
        SORTED_EXPERT_SHARED_COMBINATION,
        PRISM_HADAMARD_SIGNED_ROTATION,
    ]
    .into_iter()
    .map(|family| (family, CustomKernelVerdict::Supported))
    .chain(
        [
            ROW_BATCHED_MATMUL,
            QUANTIZED_KV_ATTENTION,
            SORTED_EXPERT_MATMUL,
            SORTED_EXPERT_TILED_MATMUL,
            SORTED_EXPERT_TILED_MATMUL_2BIT,
            SORTED_EXPERT_TILED_MATMUL_5BIT,
            SORTED_EXPERT_TILED_MATMUL_6BIT,
            SORTED_EXPERT_TILED_MATMUL_8BIT,
        ]
        .into_iter()
        .map(|family| (family, no_matrix_units())),
    )
    .collect();
    WorkerKernelCapabilities::with_forced_verdicts_for_tests(kernel_verdicts)
}

async fn run_non_m5_drafter_contract() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    install_forced_worker_verdicts_for_tests(forced_non_m5_worker_kernel_capabilities());
    let mut paging_engine =
        engine_support::load_paging_experiment_engine("non_m5_hosted_drafter_load").await;
    assert_non_m5_drafter_loaded(&paging_engine.load_result);
    run_code_and_essay_aba(&mut paging_engine, "non_m5").await;
    assert_non_m5_memory_accounting(&paging_engine).await;
}

/// Checks the memory ledger after non-M5 drafting: dense targets and resident
/// models enforce the strict `assert_drafting_left_nothing_unaccounted` cap,
/// while streamed MoE targets running wide 16-row `context_copy` verify passes
/// still enforce staying under the configured MLX active ceiling (both M5 and
/// non-M5 see ~0.5–0.6 GB of transient multi-row MoE `mlx_working_buffers`
/// beyond the 1-row ledger line).
async fn assert_non_m5_memory_accounting(paging_engine: &PagingExperimentEngine) {
    let is_streamed_moe = reply_requests::model_has_experts(&paging_engine.model_directory)
        && paging_engine.load_result.expert_memory_mode()
            != Some(ipc_protocol::ExpertMemoryMode::Resident);
    if !is_streamed_moe {
        assert_drafting_left_nothing_unaccounted(paging_engine).await;
        return;
    }
    let ledger_reading = measured_memory_governor_reading(paging_engine).await;
    let limit_gb = ledger_reading.accounts.limit_bytes as f64 / BYTES_PER_GB;
    let peak_gb = mlx_bridge::peak_memory_bytes().unwrap_or(0) as f64 / BYTES_PER_GB;
    let largest_unaccounted_gb = ledger_reading.largest_unaccounted_bytes as f64 / BYTES_PER_GB;
    eprintln!(
        "[non-m5-dflash2-ledger] streamed_moe peak_gb={peak_gb:.2} limit_gb={limit_gb:.2} largest_unaccounted_gb={largest_unaccounted_gb:.3}"
    );
    assert!(
        peak_gb <= limit_gb,
        "streamed MoE non-M5 drafting peak {peak_gb:.2} GB exceeded limit {limit_gb:.2} GB"
    );
}

async fn run_all_kernels_unavailable_contract() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    install_forced_worker_verdicts_for_tests(
        crate::common::forced_unsupported_worker_kernel_capabilities(),
    );
    let mut paging_engine =
        engine_support::load_paging_experiment_engine("all_kernels_unavailable_load").await;
    match paging_engine.load_result.draft_model_event() {
        Some(WorkerEvent::DraftModelChanged {
            draft_model: DraftModelStatus::Unavailable { reason },
        }) => {
            assert!(
                !reason.contains("M5"),
                "unavailable reason must not claim M5 is required: {reason}"
            );
        }
        other => panic!("expected DraftModelStatus::Unavailable, got {other:?}"),
    }
    let prompt_ids = reply_requests::code_prompt_token_ids(
        &paging_engine.model_directory,
        RequestId::new(99_301),
        WARMUP_PROMPT_TOKENS,
        WARMUP_OUTPUT_TOKENS,
    );
    let sampling = native_sampling_for_model(&paging_engine.model_directory);
    let generated = run_generation_with_request_attribution(
        &mut paging_engine.engine,
        RequestId::new(99_301),
        &prompt_ids,
        "all_kernels_unavailable_plain",
        WARMUP_OUTPUT_TOKENS,
        &paging_engine.end_of_sequence_token_ids,
        sampling,
        RequestAttribution::Disabled,
    )
    .await;
    assert!(!generated.is_empty());
    let stages = paging_engine
        .engine
        .last_reply_stage_counts_for_tests()
        .await
        .expect("stages")
        .expect("reply left stages");
    assert_eq!(stages.draft_round_count, 0);
}

fn assert_draft_status_is_drafting(load_result: &model_serving::EngineLoadResult) {
    assert!(
        matches!(
            load_result.draft_model_event(),
            Some(WorkerEvent::DraftModelChanged {
                draft_model: DraftModelStatus::Drafting { .. },
            })
        ),
        "expected paired drafter to load as Drafting, got {:?}",
        load_result.draft_model_event()
    );
}

fn assert_non_m5_drafter_loaded(load_result: &model_serving::EngineLoadResult) {
    assert_draft_status_is_drafting(load_result);
    let Some(WorkerEvent::CustomMetalKernelsChanged {
        custom_metal_kernels,
    }) = load_result.custom_metal_kernels_event()
    else {
        panic!("expected custom_metal_kernels report at load");
    };
    let in_use = &custom_metal_kernels.in_use;
    eprintln!("[non-m5-dflash2] custom_metal_kernels_in_use={in_use:?}");
    assert!(
        in_use.iter().any(|kernel| kernel == "gated_delta_tree"),
        "non-M5 drafting must hold gated_delta_tree: {in_use:?}"
    );
    assert!(
        in_use
            .iter()
            .any(|kernel| kernel == "gated_delta_fold_deltas"),
        "non-M5 drafting must hold gated_delta_fold_deltas: {in_use:?}"
    );
    assert!(
        !in_use.iter().any(|kernel| kernel == "row_batched_matmul"),
        "non-M5 drafting must NOT hold row_batched_matmul: {in_use:?}"
    );
    assert!(
        !in_use
            .iter()
            .any(|kernel| kernel == "row_exact_tree_attention"),
        "non-M5 drafting must NOT hold row_exact_tree_attention: {in_use:?}"
    );
}

fn native_sampling_for_model(model_directory: &std::path::Path) -> GenerationSampling {
    let artifact = Qwen3_5ArtifactValidator::new()
        .validate(model_directory, 4_096)
        .expect("artifact validates");
    if artifact.config().qwen4_exp_architecture().is_some() {
        // Keep Qwen 4 at its native T = 1.0 temperature.
        GenerationSampling::Seeded
    } else {
        GenerationSampling::SeededForCode
    }
}

struct MeasuredReply {
    tokens_per_second: f64,
    output_tokens: usize,
    stages: model_serving::ReplyStageCounts,
    peak_gb: f64,
}

async fn run_code_and_essay_aba(paging_engine: &mut PagingExperimentEngine, mode_label: &str) {
    let sampling = native_sampling_for_model(&paging_engine.model_directory);
    let model_name = reply_requests::model_id_of(&paging_engine.model_directory);
    let code_prompt = reply_requests::code_prompt_token_ids(
        &paging_engine.model_directory,
        RequestId::new(99_100),
        CODE_PROMPT_TOKENS,
        MEASURED_OUTPUT_TOKENS,
    );
    let essay_prompt = romeo_and_juliet::prepare_romeo_and_juliet_three_paragraph_summary_prompt(
        &paging_engine.model_directory,
        &model_name,
        RequestId::new(99_101),
        ESSAY_PROMPT_TOKENS,
        MEASURED_OUTPUT_TOKENS,
    );
    run_warmup_pair(paging_engine, sampling, mode_label).await;
    for (workload_index, (workload_name, prompt_ids)) in
        [("code", &code_prompt), ("essay", &essay_prompt)]
            .into_iter()
            .enumerate()
    {
        measure_workload_aba(
            paging_engine,
            mode_label,
            &model_name,
            workload_name,
            prompt_ids,
            99_200 + (workload_index as u64) * 10,
            sampling,
        )
        .await;
    }
}

async fn run_warmup_pair(
    paging_engine: &mut PagingExperimentEngine,
    sampling: GenerationSampling,
    mode_label: &str,
) {
    let warmup_prompt = reply_requests::code_prompt_token_ids(
        &paging_engine.model_directory,
        RequestId::new(99_102),
        WARMUP_PROMPT_TOKENS,
        WARMUP_OUTPUT_TOKENS,
    );
    for (offset, drafting_enabled, suffix) in [(0, false, "plain"), (1, true, "drafted")] {
        let _ = measure_one_reply(
            paging_engine,
            RequestId::new(99_103 + offset),
            &warmup_prompt,
            WARMUP_OUTPUT_TOKENS,
            sampling,
            drafting_enabled,
            &format!("{mode_label}_warmup_{suffix}"),
        )
        .await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn measure_workload_aba(
    paging_engine: &mut PagingExperimentEngine,
    mode_label: &str,
    model_name: &str,
    workload_name: &str,
    prompt_ids: &[u32],
    base_request_id: u64,
    sampling: GenerationSampling,
) {
    let mut replies = Vec::with_capacity(3);
    for (offset, drafting_enabled, suffix) in [
        (0, false, "plain_A1"),
        (1, true, "drafted_B"),
        (2, false, "plain_A2"),
    ] {
        replies.push(
            measure_one_reply(
                paging_engine,
                RequestId::new(base_request_id + offset),
                prompt_ids,
                MEASURED_OUTPUT_TOKENS,
                sampling,
                drafting_enabled,
                &format!("{mode_label}_{workload_name}_{suffix}"),
            )
            .await,
        );
    }
    let [plain_before, drafted, plain_after] = replies
        .try_into()
        .unwrap_or_else(|_| panic!("expected 3 A-B-A replies"));
    assert_eq!(plain_before.stages.draft_round_count, 0);
    assert_eq!(plain_after.stages.draft_round_count, 0);
    if workload_name == "code" {
        assert!(
            drafted.stages.draft_round_count > 0,
            "{mode_label} code must execute draft rounds"
        );
    }
    report_aba_summary(
        mode_label,
        model_name,
        workload_name,
        sampling,
        &plain_before,
        &drafted,
        &plain_after,
    );
}

#[allow(clippy::too_many_arguments)]
async fn measure_one_reply(
    paging_engine: &mut PagingExperimentEngine,
    request_id: RequestId,
    prompt_ids: &[u32],
    output_tokens: u16,
    sampling: GenerationSampling,
    drafting_enabled: bool,
    phase_name: &str,
) -> MeasuredReply {
    paging_engine
        .engine
        .set_hosted_drafter_writes_replies_for_tests(drafting_enabled)
        .await
        .expect("set drafter toggle");
    let _ = mlx_bridge::reset_peak_memory();
    let started_at = Instant::now();
    let generated = run_generation_with_request_attribution(
        &mut paging_engine.engine,
        request_id,
        prompt_ids,
        phase_name,
        output_tokens,
        &paging_engine.end_of_sequence_token_ids,
        sampling,
        RequestAttribution::Disabled,
    )
    .await;
    let total_elapsed = started_at.elapsed().as_secs_f64();
    let stages = paging_engine
        .engine
        .last_reply_stage_counts_for_tests()
        .await
        .expect("stage counts query")
        .expect("reply recorded stages");
    let peak_gb = mlx_bridge::peak_memory_bytes().unwrap_or(0) as f64 / BYTES_PER_GB;
    let steady_tokens = generated.len().saturating_sub(1);
    let decode_seconds = reply_decode_seconds(&stages, total_elapsed);
    MeasuredReply {
        tokens_per_second: steady_tokens as f64 / decode_seconds.max(f64::EPSILON),
        output_tokens: generated.len(),
        stages,
        peak_gb,
    }
}

/// Computes decode duration from drafted round stages when drafting ran
/// throughout, or from wall time (note `run_generation_with_request_attribution`
/// also prints exact steady-state `output_tokens_per_second` on stdout/stderr).
fn reply_decode_seconds(stages: &model_serving::ReplyStageCounts, fallback_seconds: f64) -> f64 {
    let stage_ns = stages
        .draft_nanoseconds
        .saturating_add(stages.verify_nanoseconds)
        .saturating_add(stages.pick_nanoseconds)
        .saturating_add(stages.keep_nanoseconds);
    if stages.draft_round_count > 0 && stage_ns > 0 {
        stage_ns as f64 / 1e9
    } else {
        fallback_seconds
    }
}

fn report_aba_summary(
    mode_label: &str,
    model_name: &str,
    workload_name: &str,
    sampling: GenerationSampling,
    plain_before: &MeasuredReply,
    drafted: &MeasuredReply,
    plain_after: &MeasuredReply,
) {
    let rounds = drafted.stages.draft_round_count.max(1) as f64;
    let draft_ms = drafted.stages.draft_nanoseconds as f64 / 1e6 / rounds;
    let verify_ms = drafted.stages.verify_nanoseconds as f64 / 1e6 / rounds;
    let pick_ms = drafted.stages.pick_nanoseconds as f64 / 1e6 / rounds;
    let keep_ms = drafted.stages.keep_nanoseconds as f64 / 1e6 / rounds;
    let round_ms = draft_ms + verify_ms + pick_ms + keep_ms;
    let plain_avg_forwards = (plain_before.stages.reply_forward_count
        + plain_after.stages.reply_forward_count) as f64
        / 2.0;
    let kept_per_round = if drafted.stages.draft_round_count > 0 {
        let plain_steps_during_drafted = drafted
            .stages
            .reply_forward_count
            .saturating_sub(drafted.stages.draft_round_count);
        let drafted_tokens = drafted
            .output_tokens
            .saturating_sub(plain_steps_during_drafted as usize);
        drafted_tokens as f64 / rounds
    } else {
        0.0
    };
    eprintln!(
        "[non-m5-aba] mode={mode_label} model={model_name} workload={workload_name} T={:.1} \
         plain_A1_tokens={} plain_A2_tokens={} plain_avg_forwards={plain_avg_forwards:.1} \
         drafted_tokens={} draft_rounds={} reply_forwards={} reply_rows={} \
         draft_ms={draft_ms:.2} verify_ms={verify_ms:.2} pick_ms={pick_ms:.2} keep_ms={keep_ms:.2} \
         round_ms={round_ms:.2} kept_per_round={kept_per_round:.2} \
         drafted_stage_tok_s={:.2} peak_gb_plain={:.2} peak_gb_drafted={:.2}",
        f64::from(sampling.temperature_thousandths()) / 1_000.0,
        plain_before.output_tokens,
        plain_after.output_tokens,
        drafted.output_tokens,
        drafted.stages.draft_round_count,
        drafted.stages.reply_forward_count,
        drafted.stages.reply_row_count,
        drafted.tokens_per_second,
        plain_before.peak_gb.max(plain_after.peak_gb),
        drafted.peak_gb,
    );
}
