//! Where one DFlash2 drafter pass spends its GPU time, kernel by kernel, and
//! a paired 12-round A/B verdict comparing composed vs fused grouped dynamic
//! convolution on the real drafter pass (issue #2656).
//!
//! Run with `cargo measure dflash2-drafter-pass-profile`; append
//! `--configuration PATH` naming another target with its drafter.

use std::path::Path;

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{
    JobComparison, MeasuredJob, MetricComparison, ReportLocation, compare_jobs, measure_job,
};
use model_serving::speculative_decoding::dflash_drafter::{
    DFlashDraftTarget, DrafterContextStates, drafted_hidden_rows,
    drafted_hidden_rows_with_composed_convolution,
};
use serial_test::serial;

use super::dflash2_draft_tree_support::{CODE_CELL, prefill};
use super::dflash2_kept_per_round::{JourneyPair, load_pair_verifying_trees_as_served};
use super::dflash2_verify_pass_profile::print_job_summary;

const REPORT_SUBDIRECTORY: &str = "dflash2-drafter-pass-profile";

struct DrafterPass<'pair> {
    name: &'static str,
    use_fused_kernel: bool,
    pair: &'pair JourneyPair,
    block_token_ids: &'pair MlxArray,
    pending_taps: &'pair MlxArray,
}

impl MeasuredJob for DrafterPass<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let runtime = self.pair.target.runtime();
        let configuration = &self.pair.drafter_configuration;
        let mut context_states = DrafterContextStates::new(configuration, 0);
        let target: &dyn DFlashDraftTarget = &*self.pair.target;
        let run_pass = if self.use_fused_kernel {
            drafted_hidden_rows
        } else {
            drafted_hidden_rows_with_composed_convolution
        };
        let hidden = run_pass(
            runtime,
            &self.pair.drafter_weights,
            configuration,
            target,
            &mut context_states,
            self.block_token_ids,
            self.pending_taps,
        )
        .map_err(|drafter_error| drafter_error.to_string())?;
        Ok(vec![hidden])
    }
}

#[test]
#[ignore = "loads a real target and its DFlash2 drafter; run through cargo measure dflash2-drafter-pass-profile"]
#[serial]
fn should_profile_one_dflash2_drafter_pass_kernel_by_kernel() {
    let pair = load_pair_verifying_trees_as_served();
    let (block_token_ids, pending_taps) = prepare_drafter_pass_inputs(&pair);
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory builds");

    profile_single_mode(
        &pair,
        &block_token_ids,
        &pending_taps,
        true,
        &report_directory,
        "drafter_pass",
    );
    profile_single_mode(
        &pair,
        &block_token_ids,
        &pending_taps,
        false,
        &report_directory,
        "drafter_pass_composed",
    );

    let comparison =
        compare_drafter_pass_ab(&pair, &block_token_ids, &pending_taps, &report_directory);
    assert_eq!(
        comparison.largest_output_difference, 0.0,
        "fused grouped dynamic convolution must be bit-identical to composed on the real drafter"
    );
    print_ab_summary(&comparison);
}

fn prepare_drafter_pass_inputs(pair: &JourneyPair) -> (MlxArray, MlxArray) {
    let (round, _decoder_state, first_token_id) = prefill(pair, &CODE_CELL);
    let runtime = pair.target.runtime();
    let configuration = &pair.drafter_configuration;
    let mut block_ids = vec![first_token_id];
    block_ids.extend(std::iter::repeat_n(
        configuration.mask_token_id,
        configuration.proposal_count() as usize,
    ));
    let block_token_ids = runtime
        .array_from_u32(&block_ids, &[1, configuration.block_size])
        .expect("block token ids upload");
    runtime
        .evaluate_arrays(&[&block_token_ids, &round.pending_tap_rows])
        .expect("drafter inputs evaluate");
    (block_token_ids, round.pending_tap_rows)
}

fn profile_single_mode(
    pair: &JourneyPair,
    block_token_ids: &MlxArray,
    pending_taps: &MlxArray,
    use_fused_kernel: bool,
    report_directory: &Path,
    file_base: &'static str,
) {
    let (label, job_name, title) = if use_fused_kernel {
        (
            "fused",
            "drafter_pass_fused",
            "One DFlash2 drafter pass (fused grouped dynamic convolution)",
        )
    } else {
        (
            "composed",
            "drafter_pass_composed",
            "One DFlash2 drafter pass (composed grouped dynamic convolution)",
        )
    };
    let mut job = DrafterPass {
        name: job_name,
        use_fused_kernel,
        pair,
        block_token_ids,
        pending_taps,
    };
    let summary = measure_job(
        &mut job,
        ReportLocation {
            title,
            directory: report_directory,
            file_base,
        },
    )
    .expect("drafter pass profiles");
    print_job_summary(
        &format!("[drafter-pass-profile] {label}:"),
        &summary,
        report_directory,
    );
}

fn compare_drafter_pass_ab(
    pair: &JourneyPair,
    block_token_ids: &MlxArray,
    pending_taps: &MlxArray,
    report_directory: &Path,
) -> JobComparison {
    let build_pass = |name, use_fused_kernel| DrafterPass {
        name,
        use_fused_kernel,
        pair,
        block_token_ids,
        pending_taps,
    };
    let mut composed = build_pass("composed_conv", false);
    let mut fused = build_pass("fused_conv", true);
    compare_jobs(
        &mut composed,
        &mut fused,
        ReportLocation {
            title: "DFlash2 drafter pass: composed vs fused grouped dynamic convolution",
            directory: report_directory,
            file_base: "drafter_pass_ab",
        },
    )
    .expect("drafter pass A/B comparison runs")
}

fn format_metric(metric: &MetricComparison) -> String {
    format!(
        "{:.2} vs {:.2} ms ({:+.1}%, faster in {}/{})",
        metric.candidate_median_microseconds / 1_000.0,
        metric.baseline_median_microseconds / 1_000.0,
        metric.relative_difference * 100.0,
        metric.rounds_candidate_faster,
        metric.round_count,
    )
}

fn print_ab_summary(comparison: &JobComparison) {
    eprintln!(
        "[drafter-pass-ab] real drafter pass (fused vs composed): job {} | GPU {} | host submission {} | max_abs_diff={:.2e}",
        format_metric(&comparison.job_wall),
        format_metric(&comparison.gpu_span),
        format_metric(&comparison.host_submission),
        comparison.largest_output_difference,
    );
}
