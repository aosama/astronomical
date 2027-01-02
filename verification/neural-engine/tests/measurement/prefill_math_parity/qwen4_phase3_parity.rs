//! Chained 40-layer parity and ANE invocation telemetry assertions for the
//! Qwen4 Phase 3 dual-engine hardware journey (#3626).

use qwen4_hybrid::Qwen3_5TextModel;

use super::qwen4_phase2_mixer_out::{
    assert_chained_parity_and_report, run_full_40_layer_forward_with_sync,
};
use super::qwen4_phase3_dual_engine::{
    CompiledPhase3Packages, Phase3Mode, TAIL_LOGIT_POSITIONS, attach_mode,
    detach_all_ane_prefill_engines,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_mode_chained_parity(
    model: &mut Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    mode: Phase3Mode,
    parity_tokens: &[u32],
    gpu_hidden: &[f32],
    gpu_logits: &[f32],
    vocab_size: usize,
    verify_placement: bool,
) {
    let load_seconds = attach_mode(model, packages, mode, verify_placement);
    let (ane_hidden, ane_logits, _, wall_ms) =
        run_full_40_layer_forward_with_sync(model, parity_tokens, TAIL_LOGIT_POSITIONS, false);
    let (ane_predict_ms, invocations) = summarize_and_assert_invocations(model, packages, mode);
    detach_all_ane_prefill_engines(model);

    eprintln!(
        "[qwen4-phase3] PARITY {}: wall={wall_ms:.1} ms | invocations={invocations} | ane_predict={ane_predict_ms:.2} ms",
        mode.label(),
    );
    assert_chained_parity_and_report(
        gpu_hidden,
        gpu_logits,
        &ane_hidden,
        &ane_logits,
        vocab_size,
        ane_predict_ms,
        load_seconds,
    );
}

fn summarize_and_assert_invocations(
    model: &Qwen3_5TextModel,
    packages: &CompiledPhase3Packages,
    mode: Phase3Mode,
) -> (f64, u64) {
    let se_t = model
        .base
        .optional_accelerators
        .shared_expert_overlap_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let attn_t = model
        .base
        .optional_accelerators
        .attention_in_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let mix_t = model
        .base
        .optional_accelerators
        .mixer_out_engine
        .as_ref()
        .map(|e| e.telemetry_snapshot());
    let gdn_count = packages
        .gdn_slot_by_decoder_layer
        .iter()
        .filter(|s| s.is_some())
        .count() as u64;
    let l = packages.layer_count as u64;
    match mode {
        Phase3Mode::SharedExpertOnly => assert_eq!(se_t.unwrap().offloaded_layer_invocations, l),
        Phase3Mode::ConcurrentOverlap => {
            assert_eq!(se_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, gdn_count);
        }
        Phase3Mode::ConcurrentOverlap40L => {
            assert_eq!(se_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l);
        }
        Phase3Mode::MixerOutOnly => assert_eq!(mix_t.unwrap().offloaded_layer_invocations, l),
        Phase3Mode::AttentionInOnly => assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l),
        Phase3Mode::ThermalOffloadDeep => {
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(mix_t.unwrap().offloaded_layer_invocations, l);
        }
        Phase3Mode::PipelinedAttentionInOverlap | Phase3Mode::AttentionInPlusSharedExpert => {
            assert_eq!(attn_t.unwrap().offloaded_layer_invocations, l);
            assert_eq!(se_t.unwrap().offloaded_layer_invocations, l);
        }
    }
    let predict_us = se_t.map_or(0, |t| t.total_ane_predict_microseconds)
        + attn_t.map_or(0, |t| t.total_ane_predict_microseconds)
        + mix_t.map_or(0, |t| t.total_ane_predict_microseconds);
    let invocations = se_t.map_or(0, |t| t.offloaded_layer_invocations)
        + attn_t.map_or(0, |t| t.offloaded_layer_invocations)
        + mix_t.map_or(0, |t| t.offloaded_layer_invocations);
    (predict_us as f64 / 1_000.0, invocations)
}
