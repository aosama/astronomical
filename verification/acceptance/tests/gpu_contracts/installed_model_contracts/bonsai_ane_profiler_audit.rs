//! Pure-ANE (`0.0 GB` GPU) served prefill and `T = 0.7` decode confirmation
//! (including code-refactoring `ContextCopyProposer` zero-drafter rounds +
//! `DFlash2` neural drafting) for isolated `bonsai-ane` models (`9B-ANE` and
//! `4B-ANE`, Epic #3765).
//!
//! Run with:
//! `cargo measure bonsai-ane-profiler-audit --configuration PATH`

use std::time::Duration;

use model_serving::BonsaiAneChatFamily;
use serial_test::file_serial;

use super::hybrid_family_profiler_support::resolve_audit_run_inputs;
use super::served_chat_throughput_harness::{
    CODE_REFACTOR_COPY_PROMPT, SHORT_CODING_PROMPT, derive_portable_model_identifier,
    long_coding_prompt_text, run_served_chat_request, start_served_chat_family_runtime,
};

const SERVED_LOG_TAG: &str = "bonsai-ane-served";
const BONSAI_ANE_TEMPERATURE_THOUSANDTHS: u16 = 700;

#[tokio::test]
#[ignore = "confirms an installed bonsai-ane bundle via cargo measure bonsai-ane-profiler-audit --configuration PATH"]
#[file_serial]
async fn should_profile_and_confirm_bonsai_ane_prefill_and_decode() {
    let _gpu_guard = crate::common::direct_mlx_test_guard().await;
    let (model_directory, memory_limit_bytes, _) = resolve_audit_run_inputs(24, None);
    let prompt_cache_tempdir = tempfile::tempdir().expect("temporary cache dir");
    let model_identifier = derive_portable_model_identifier(&model_directory);
    let long_prompt = long_coding_prompt_text();

    let mut runtime = start_served_chat_family_runtime::<BonsaiAneChatFamily>(
        &model_directory,
        &model_identifier,
        memory_limit_bytes,
        prompt_cache_tempdir.path(),
        false,
        true,
    )
    .await;

    // Wait for `BackgroundSpeculativeWarmup` (`drafter.mlmodelc` + `verify_8`) to
    // publish on the startup tier so steady-state DFlash2 + ContextCopyProposer
    // decode is measured rather than only cold startup `reply_1` fallback.
    for probe_idx in 0..18_u64 {
        let probe = run_served_chat_request(
            &runtime.generation_processor,
            &mut runtime.inference_engine,
            &model_identifier,
            100 + probe_idx,
            "Write two short lines of Rust.",
            24,
            BONSAI_ANE_TEMPERATURE_THOUSANDTHS,
        )
        .await;
        if probe.draft_round_count > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_secs(3)).await;
    }

    let short_metrics = run_served_chat_request(
        &runtime.generation_processor,
        &mut runtime.inference_engine,
        &model_identifier,
        2,
        SHORT_CODING_PROMPT,
        192,
        BONSAI_ANE_TEMPERATURE_THOUSANDTHS,
    )
    .await;
    let copy_refactor_metrics = run_served_chat_request(
        &runtime.generation_processor,
        &mut runtime.inference_engine,
        &model_identifier,
        3,
        CODE_REFACTOR_COPY_PROMPT,
        192,
        BONSAI_ANE_TEMPERATURE_THOUSANDTHS,
    )
    .await;
    let long_prefill_metrics = run_served_chat_request(
        &runtime.generation_processor,
        &mut runtime.inference_engine,
        &model_identifier,
        4,
        &long_prompt,
        1,
        BONSAI_ANE_TEMPERATURE_THOUSANDTHS,
    )
    .await;
    eprintln!(
        "[{SERVED_LOG_TAG}] model={model_identifier} short_prefill_tps={:.1} \
         short_decode_tps={:.1} short_rounds={} short_kept_per_round={:.2} \
         short_ms_per_round={:.2} long_prefill_tokens={} long_prefill_tps={:.1} \
         copy_decode_tps={:.1} copy_rounds={} copy_kept_per_round={:.2} copy_ms_per_round={:.2}",
        short_metrics.prefill_tokens_per_second,
        short_metrics.decode_tokens_per_second,
        short_metrics.draft_round_count,
        short_metrics.kept_tokens_per_draft_round,
        short_metrics.milliseconds_per_draft_round,
        long_prefill_metrics.prompt_token_count,
        long_prefill_metrics.prefill_tokens_per_second,
        copy_refactor_metrics.decode_tokens_per_second,
        copy_refactor_metrics.draft_round_count,
        copy_refactor_metrics.kept_tokens_per_draft_round,
        copy_refactor_metrics.milliseconds_per_draft_round,
    );
}
