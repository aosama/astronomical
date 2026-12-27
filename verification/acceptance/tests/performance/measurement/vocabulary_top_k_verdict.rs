//! Paired 12-round `mlx-performance-profiler` verdicts comparing the
//! zero-alloca `vocabulary_top_k` sampling distribution (`1 <= K <= 64`)
//! against MLX's `softmax + argpartition + slice + 2x take` fallback across
//! 1, 7, and 16 rows at `top_k = 20, 32, 40, 64` on `V = 248,320` bf16 logits
//! (issue #2657).
//!
//! Run with `cargo measure vocabulary-top-k-verdict`. No model required.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_primitives::gpu_token_sampling::{apply_top_p_mask, sampling_distribution_rows};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::verdict_text::metric_text;

const VOCABULARY_SIZE: i32 = 248_320;
const TEMPERATURE_THOUSANDTHS: u16 = 700;
const TOP_P_THOUSANDTHS: u16 = 950;
const REPORT_SUBDIRECTORY: &str = "vocabulary-top-k-verdict";

struct SamplingDistributionRaceJob<'job> {
    name: String,
    use_fused: bool,
    runtime: &'job MlxRuntime,
    logits: &'job MlxArray,
    top_k: u16,
}

impl MeasuredJob for SamplingDistributionRaceJob<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        if self.use_fused {
            let (token_ids, probabilities) = sampling_distribution_rows(
                self.runtime,
                self.logits,
                TEMPERATURE_THOUSANDTHS,
                TOP_P_THOUSANDTHS,
                self.top_k,
            )
            .map_err(|error| error.to_string())?;
            return Ok(vec![token_ids, probabilities]);
        }
        let (token_ids, probabilities) =
            argpartition_sampling_distribution(self.runtime, self.logits, self.top_k)?;
        Ok(vec![token_ids, probabilities])
    }
}

fn argpartition_sampling_distribution(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    top_k: u16,
) -> Result<(MlxArray, MlxArray), String> {
    let row_count = logits.shape()[1];
    let kept_count = i32::from(top_k);
    let probabilities = runtime
        .softmax_axis(logits, -1)
        .map_err(|error| error.to_string())?;
    let negative = runtime
        .negative(logits)
        .map_err(|error| error.to_string())?;
    let partitioned = runtime
        .argpartition_axis(&negative, kept_count - 1, -1)
        .map_err(|error| error.to_string())?;
    let token_ids = runtime
        .slice(
            &partitioned,
            &[0, 0, 0],
            &[1, row_count, kept_count],
            &[1, 1, 1],
        )
        .map_err(|error| error.to_string())?;
    let kept_logits = runtime
        .take_along_axis(logits, &token_ids, -1)
        .map_err(|error| error.to_string())?;
    let full_vocab_probs = runtime
        .take_along_axis(&probabilities, &token_ids, -1)
        .map_err(|error| error.to_string())?;
    let masked = apply_top_p_mask(runtime, &full_vocab_probs, &kept_logits, TOP_P_THOUSANDTHS)
        .map_err(|error| error.to_string())?;
    let tempered = runtime
        .multiply_scalar(
            &masked,
            (f32::from(TEMPERATURE_THOUSANDTHS) / 1_000.0).recip(),
        )
        .map_err(|error| error.to_string())?;
    let final_probs = runtime
        .astype(
            &runtime
                .softmax_axis(&tempered, -1)
                .map_err(|error| error.to_string())?,
            MlxDtype::Float32,
        )
        .map_err(|error| error.to_string())?;
    Ok((token_ids, final_probs))
}

fn build_bf16_normal(runtime: &MlxRuntime, seed: u64, shape: &[i32]) -> MlxArray {
    let key = runtime.random_key(seed).expect("random key builds");
    let array = runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, 3.0, &key)
        .expect("normal tensor builds");
    runtime
        .evaluate_arrays(&[&array])
        .expect("tensor evaluates");
    array
}

#[test]
#[ignore = "races zero-alloca vocabulary_top_k against MLX argpartition; run via cargo measure vocabulary-top-k-verdict"]
#[serial]
fn should_give_verdict_for_vocabulary_top_k_up_to_64_against_argpartition() {
    let runtime = initialize_runtime();
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory builds");

    for row_count in [1_i32, 7, 16] {
        let logits = build_bf16_normal(
            &runtime,
            2_657 + row_count as u64,
            &[1, row_count, VOCABULARY_SIZE],
        );
        for top_k in [20_u16, 32, 40, 64] {
            let mut baseline = SamplingDistributionRaceJob {
                name: format!("argpartition-r{row_count}-k{top_k}"),
                use_fused: false,
                runtime: &runtime,
                logits: &logits,
                top_k,
            };
            let mut candidate = SamplingDistributionRaceJob {
                name: format!("fused-r{row_count}-k{top_k}"),
                use_fused: true,
                runtime: &runtime,
                logits: &logits,
                top_k,
            };
            let comparison = compare_jobs(
                &mut baseline,
                &mut candidate,
                ReportLocation {
                    title: "Zero-alloca vocabulary_top_k vs MLX argpartition (#2657)",
                    directory: &report_directory,
                    file_base: &format!("vocab-topk-r{row_count}-k{top_k}"),
                },
            )
            .expect("profiler races vocabulary top-k");
            eprintln!(
                "[vocabulary-top-k-verdict] rows={row_count:>2} k={top_k:>2} nodes={}->{} | wall: {} | gpu: {}",
                comparison.baseline.executed_node_count,
                comparison.candidate.executed_node_count,
                metric_text(&comparison.job_wall, "fused"),
                metric_text(&comparison.gpu_span, "fused"),
            );
        }
    }
}
