//! Activation distribution statistics, numerical parity helpers, and raw-logit
//! top-2 argmax helpers for the Phase 0 Qwen4-35B-A3B audit (#3626).

use astronomical_neural_engine_research::numerical_comparison::compare_values;
use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;

use super::parity_harness::read_mlx_reference_f32;

const FP16_SMALLEST_NORMAL: f32 = 6.103_515_6e-5;

/// Distribution summary of a real activation tensor across `[tokens, channels]`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ActivationStats {
    pub(super) max_abs: f32,
    pub(super) p999_abs: f32,
    pub(super) rms: f32,
    pub(super) outlier_ratio: f32,
    pub(super) min_token_peak: f32,
    pub(super) median_token_peak: f32,
    pub(super) max_token_peak: f32,
    pub(super) non_finite_count: usize,
    pub(super) subnormal_fraction: f32,
}

pub(super) fn stats_from_mlx(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    channels: usize,
    token_count: usize,
) -> ActivationStats {
    let values = read_mlx_reference_f32(runtime, tensor);
    compute_activation_stats(&values, channels, token_count)
}

fn compute_activation_stats(
    values: &[f32],
    channels: usize,
    token_count: usize,
) -> ActivationStats {
    let mut non_finite_count = 0_usize;
    let mut subnormal_count = 0_usize;
    let mut sum_squares = 0.0_f64;
    let mut abs_values = Vec::with_capacity(values.len());
    for &value in values {
        if !value.is_finite() {
            non_finite_count += 1;
            continue;
        }
        let magnitude = value.abs();
        if magnitude > 0.0 && magnitude < FP16_SMALLEST_NORMAL {
            subnormal_count += 1;
        }
        sum_squares += f64::from(value) * f64::from(value);
        abs_values.push(magnitude);
    }
    abs_values.sort_unstable_by(f32::total_cmp);
    let max_abs = abs_values.last().copied().unwrap_or(0.0);
    let p999_index =
        ((abs_values.len() as f64 * 0.999) as usize).min(abs_values.len().saturating_sub(1));
    let p999_abs = abs_values.get(p999_index).copied().unwrap_or(0.0);
    let rms = (sum_squares / abs_values.len().max(1) as f64).sqrt() as f32;
    let (min_token_peak, median_token_peak, max_token_peak) =
        token_peak_quantiles(values, channels, token_count);
    ActivationStats {
        max_abs,
        p999_abs,
        rms,
        outlier_ratio: max_abs / rms.max(1e-12),
        min_token_peak,
        median_token_peak,
        max_token_peak,
        non_finite_count,
        subnormal_fraction: subnormal_count as f32 / values.len().max(1) as f32,
    }
}

fn token_peak_quantiles(values: &[f32], channels: usize, token_count: usize) -> (f32, f32, f32) {
    let mut token_peaks = Vec::with_capacity(token_count);
    for token_slice in values.chunks_exact(channels) {
        let peak = token_slice
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        token_peaks.push(peak);
    }
    token_peaks.sort_unstable_by(f32::total_cmp);
    let min_peak = token_peaks.first().copied().unwrap_or(0.0);
    let median_peak = token_peaks
        .get(token_peaks.len() / 2)
        .copied()
        .unwrap_or(0.0);
    let max_peak = token_peaks.last().copied().unwrap_or(0.0);
    (min_peak, median_peak, max_peak)
}

/// Compares a candidate MLX array against a host f32 reference, returning
/// `(cosine_similarity, max_abs_error, non_finite_count)`.
pub(super) fn compare_host_against_mlx(
    runtime: &MlxRuntime,
    reference: &[f32],
    candidate: &MlxArray,
) -> (f64, f64, usize) {
    let candidate_values = read_mlx_reference_f32(runtime, candidate);
    let non_finite_count = candidate_values.iter().filter(|v| !v.is_finite()).count();
    let comparison = compare_values(reference, &candidate_values).expect("equal lengths");
    (
        comparison.cosine_similarity,
        comparison.maximum_absolute_error,
        non_finite_count,
    )
}

/// Summary metrics reported at the end of a 40-layer chained ANE run.
pub(super) struct ChainedVerdictSummary {
    pub(super) positions: usize,
    pub(super) vocab_size: usize,
    pub(super) hidden_cosine: f64,
    pub(super) logit_cosine: f64,
    pub(super) max_logit_diff: f64,
    pub(super) worst_layer_se: (usize, f64),
    pub(super) total_ane_eval_ms: f64,
    pub(super) total_compile_load_s: f64,
}

/// Evaluates raw-logit greedy argmax agreement and runner-up near-tie gaps over
/// the last `summary.positions` prompt positions and prints the Phase 0 verdict.
pub(super) fn report_greedy_near_tie_contract(
    gpu_logits: &[f32],
    ane_logits: &[f32],
    summary: ChainedVerdictSummary,
) {
    let mut exact_matches = 0_usize;
    let mut runner_up_flips = 0_usize;
    let mut non_runner_up_flips = 0_usize;
    let mut worst_flip_gap = 0.0_f32;
    for pos in 0..summary.positions {
        let start = pos * summary.vocab_size;
        let gpu_row = &gpu_logits[start..start + summary.vocab_size];
        let ane_row = &ane_logits[start..start + summary.vocab_size];
        let (gpu_top1, gpu_v1, gpu_top2, gpu_v2) = top_two_indices(gpu_row);
        let (ane_top1, _, _, _) = top_two_indices(ane_row);
        if gpu_top1 == ane_top1 {
            exact_matches += 1;
        } else {
            let gap = gpu_v1 - gpu_v2;
            worst_flip_gap = worst_flip_gap.max(gap);
            let is_runner_up = ane_top1 == gpu_top2;
            if is_runner_up {
                runner_up_flips += 1;
            } else {
                non_runner_up_flips += 1;
            }
            eprintln!(
                "  [flip] pos={pos:02}: gpu_top1={gpu_top1} (v={gpu_v1:.3}), gpu_top2={gpu_top2} (v={gpu_v2:.3}, gap={gap:.4}) -> ane_top1={ane_top1} (runner_up={is_runner_up})"
            );
        }
    }
    eprintln!("\n=== PHASE 0 PART C VERDICT (40-LAYER CHAINED REAL-ANE SHARED EXPERT) ===");
    eprintln!(
        "  Worst single-layer Shared Expert cosine : {:.6} (Layer {})",
        summary.worst_layer_se.1, summary.worst_layer_se.0
    );
    eprintln!(
        "  Chained final mixed hidden cosine       : {:.6}",
        summary.hidden_cosine
    );
    eprintln!(
        "  Chained raw-logit cosine (last {} pos)  : {:.6} (max_abs_diff={:.4})",
        summary.positions, summary.logit_cosine, summary.max_logit_diff
    );
    eprintln!(
        "  Raw-logit greedy argmax agreement       : {exact_matches}/{} exact | {runner_up_flips} runner-up near-tie flips (max_gap={worst_flip_gap:.4}) | {non_runner_up_flips} other flips",
        summary.positions
    );
    eprintln!(
        "  40-layer ANE Shared Expert total timing : eval={:.2} ms ({:.2} ms/layer) | compile+load+eval={:.1}s",
        summary.total_ane_eval_ms,
        summary.total_ane_eval_ms / 40.0,
        summary.total_compile_load_s,
    );
    eprintln!("========================================================================\n");
}

/// Returns `(top1_index, top1_value, top2_index, top2_value)` over one vocab row.
fn top_two_indices(logits: &[f32]) -> (usize, f32, usize, f32) {
    let mut top1 = (0_usize, f32::NEG_INFINITY);
    let mut top2 = (0_usize, f32::NEG_INFINITY);
    for (index, &score) in logits.iter().enumerate() {
        if score > top1.1 {
            top2 = top1;
            top1 = (index, score);
        } else if score > top2.1 {
            top2 = (index, score);
        }
    }
    (top1.0, top1.1, top2.0, top2.1)
}
