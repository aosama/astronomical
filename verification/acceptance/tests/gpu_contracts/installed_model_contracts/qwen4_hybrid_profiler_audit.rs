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
    let mut runtime = start_served_chat_family_runtime::<Qwen4HybridChatFamily>(
        model_directory,
        model_identifier,
        memory_limit_bytes,
        cache_dir,
        false,
        ane_enabled,
    )
    .await;
    let _ = run_served_chat_request(
        &runtime.generation_processor,
        &mut runtime.inference_engine,
        model_identifier,
        1,
        long_prompt,
        1,
        temperature_thousandths,
    )
    .await;
    run_served_chat_request(
        &runtime.generation_processor,
        &mut runtime.inference_engine,
        model_identifier,
        2,
        long_prompt,
        1,
        temperature_thousandths,
    )
    .await
    .prefill_tokens_per_second
}
