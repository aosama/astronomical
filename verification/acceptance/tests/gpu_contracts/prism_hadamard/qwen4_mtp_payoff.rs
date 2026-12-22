//! Qwen 4 MTP draft-step vs. target verify-step (`M = 1..=4`) GPU payoff
//! profiling and zero-readback blocking-wait verification (#3102).
//!
//! Run via:
//! `cargo measure qwen4-mtp-payoff --configuration PATH`

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{MeasuredProcedure, ReportLocation, compare_procedures};
use model_serving::qwen3_5_core::model_math::coarse_draft_lm_head::CoarseDraftLmHead;
use model_serving::qwen3_5_core::model_math::mtp_head_kind::MtpHead;
use model_serving::qwen3_5_text::model::mtp_head::MtpHeadState;
use model_serving::qwen4_exp::mtp_head_weights::load_flash_next_mtp_head_weights;
use model_serving::{
    PerformanceAttribution, Qwen3_5ArtifactValidator, Qwen3_5TextModel, RequestDecoderStateStack,
};
use serial_test::serial;
use test_harness::test_run::TestRunContext;

use super::qwen4_profiling_context::{
    Qwen4ResidencyMode, SyntheticLongContextFixture, coding_fixture_token_ids,
    load_qwen4_profiling_model, prepare_qwen4_decoder_state, profiler_report_directory,
};

const REPORT_SUBDIRECTORY: &str = "qwen4-mtp-payoff";
const SPARSE_CONTEXT_TOKENS: i32 = 16_368;
const VERIFY_ROW_COUNTS: [usize; 4] = [1, 2, 3, 4];

struct TargetVerifyRowsProcedure<'model> {
    procedure_name: String,
    model: &'model Qwen3_5TextModel,
    long_context: &'model SyntheticLongContextFixture,
    token_ids: Vec<u32>,
    pending_decoder_state: Option<RequestDecoderStateStack>,
}

impl MeasuredProcedure for TargetVerifyRowsProcedure<'_> {
    fn name(&self) -> &str {
        &self.procedure_name
    }

    fn prepare(&mut self) -> Result<(), String> {
        let state = prepare_qwen4_decoder_state(self.model, Some(self.long_context), None)?;
        self.pending_decoder_state = Some(state);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let mut decoder_state = self
            .pending_decoder_state
            .take()
            .ok_or_else(|| "target verify procedure ran without prepare()".to_owned())?;
        let mut attribution = PerformanceAttribution::disabled();
        let rope_offset = self.long_context.past_token_count as u32;
        if self.token_ids.len() >= 2 {
            let verified = self
                .model
                .verify_drafted_rows(
                    &self.token_ids,
                    rope_offset,
                    &mut decoder_state,
                    &mut attribution,
                )
                .map_err(|verify_error| verify_error.to_string())?;
            self.model
                .runtime()
                .evaluate_arrays(&[&verified.per_row_logits])
                .map_err(|eval_error| eval_error.to_string())
        } else {
            let logits = self
                .model
                .forward_chunk_with_performance_attribution(
                    &self.token_ids,
                    rope_offset,
                    &mut decoder_state,
                    &mut attribution,
                )
                .map_err(|forward_error| forward_error.to_string())?;
            self.model
                .runtime()
                .evaluate_arrays(&[&logits])
                .map_err(|eval_error| eval_error.to_string())
        }
    }
}

struct MtpHeadStepProcedure<'model> {
    procedure_name: String,
    model: &'model Qwen3_5TextModel,
    token_indices: MlxArray,
    preceding_lanes: MlxArray,
    pending_head_state: Option<MtpHeadState>,
}

impl MeasuredProcedure for MtpHeadStepProcedure<'_> {
    fn name(&self) -> &str {
        &self.procedure_name
    }

    fn prepare(&mut self) -> Result<(), String> {
        let head_state = MtpHeadState::empty(256).map_err(|err| err.to_string())?;
        self.pending_head_state = Some(head_state);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let head = self
            .model
            .mtp_head()
            .ok_or_else(|| "model ships no MTP head".to_owned())?;
        let mut head_state = self
            .pending_head_state
            .take()
            .ok_or_else(|| "MTP head procedure ran without prepare()".to_owned())?;
        let mut attribution = PerformanceAttribution::disabled();
        let head_output = self
            .model
            .forward_mtp_head(
                head,
                &self.token_indices,
                &self.preceding_lanes,
                &mut head_state,
                &mut attribution,
            )
            .map_err(|head_error| head_error.to_string())?;
        let mut eval_arrays = Vec::with_capacity(8);
        head_state.append_evaluation_arrays(&mut eval_arrays);
        eval_arrays.push(&head_output.logits);
        eval_arrays.push(&head_output.states);
        if let Some(candidates) = head_output.candidate_token_ids.as_ref() {
            eval_arrays.push(candidates);
        }
        self.model
            .runtime()
            .evaluate_arrays(&eval_arrays)
            .map_err(|eval_error| eval_error.to_string())
    }
}

#[test]
#[ignore = "loads a real Qwen 4 model on the GPU to profile MTP draft vs. target verify payoff"]
#[serial]
fn should_profile_qwen4_mtp_draft_and_verify_payoff() {
    let mut loaded = load_qwen4_profiling_model();
    attach_mtp_head_and_coarse_head(&mut loaded.model, loaded.residency_mode);
    let model = &loaded.model;
    let long_context = SyntheticLongContextFixture::build(model, SPARSE_CONTEXT_TOKENS);
    let report_dir = profiler_report_directory(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_dir).expect("profiler report directory creates");

    log_mtp_accelerator_audit(model, loaded.residency_mode);
    let verify_ms_by_rows =
        profile_target_verify_ladder(model, &long_context, loaded.residency_mode, &report_dir);
    if model.mtp_head().is_some() {
        let draft_step_ms = profile_mtp_head_step(model, &report_dir);
        print_mtp_payoff_table(verify_ms_by_rows, draft_step_ms);
    }
}

fn attach_mtp_head_and_coarse_head(
    model: &mut Qwen3_5TextModel,
    residency_mode: Qwen4ResidencyMode,
) {
    let model_directory = TestRunContext::current().required_model_directory();
    let validated_artifact = Qwen3_5ArtifactValidator::new()
        .validate(&model_directory, 512)
        .expect("Qwen 4 artifact validates for MTP head load");
    if let Ok(Some(head_weights)) =
        load_flash_next_mtp_head_weights(model.runtime(), &validated_artifact, &model_directory)
    {
        model.base.optional_accelerators.mtp_head =
            Some(MtpHead::FlashNext(Box::new(head_weights)));
    }
    if model.mtp_head().is_some()
        && let Ok(Some(coarse_head)) =
            CoarseDraftLmHead::build(model.runtime(), &model.weights.language_model_head_weights)
    {
        model.base.optional_accelerators.coarse_draft_lm_head = Some(Box::new(coarse_head));
    }
    // Only streamed profiling opens the memory governor because
    // `load_qwen4_profiling_model` skips the load-time working-buffer probe;
    // resident models keep all layers in memory without governor eviction.
    if matches!(residency_mode, Qwen4ResidencyMode::StreamedExperts) {
        model.open_memory_governor();
        model.govern_reply_start();
    }
}

fn log_mtp_accelerator_audit(model: &Qwen3_5TextModel, residency_mode: Qwen4ResidencyMode) {
    use model_serving::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
    let accelerators = &model.base.optional_accelerators;
    println!(
        "[qwen4-mtp-payoff] residency={residency_mode:?} mtp_head={} auto_drafts={} hc_decode={} fused_moe={} coarse_draft_lm_head={}",
        model.mtp_head().is_some(),
        model.mtp_draft_token_count(),
        model.base.hc_decode_kernels().is_some(),
        accelerators.fused_moe_decode_kernels.is_some(),
        accelerators.coarse_draft_lm_head.is_some(),
    );
}

fn profile_target_verify_ladder(
    model: &Qwen3_5TextModel,
    long_context: &SyntheticLongContextFixture,
    residency_mode: Qwen4ResidencyMode,
    report_dir: &std::path::Path,
) -> [f64; 4] {
    let mut verify_ms_by_rows = [0.0_f64; 4];
    for (row_slot_index, &row_count) in VERIFY_ROW_COUNTS.iter().enumerate() {
        let mut baseline_q1 = TargetVerifyRowsProcedure {
            procedure_name: "target-q1-ref".to_owned(),
            model,
            long_context,
            token_ids: coding_fixture_token_ids(1),
            pending_decoder_state: None,
        };
        let mut candidate_qm = TargetVerifyRowsProcedure {
            procedure_name: format!("target-q{row_count}"),
            model,
            long_context,
            token_ids: coding_fixture_token_ids(row_count),
            pending_decoder_state: None,
        };
        let comparison = compare_procedures(
            &mut baseline_q1,
            &mut candidate_qm,
            ReportLocation {
                title: &format!("qwen4-verify-q{row_count}"),
                directory: report_dir,
                file_base: &format!("verify-q{row_count}"),
            },
        )
        .expect("target verify procedure comparison succeeds");
        let candidate_ms = comparison.duration.candidate_median_microseconds / 1_000.0;
        verify_ms_by_rows[row_slot_index] = candidate_ms;
        println!(
            "[qwen4-mtp-payoff] target_rows={} wall_ms={:.2} gpu_busy_ms={:.2} gpu_idle_ms={:.2} blocking_waits={:.0} launches={}",
            row_count,
            candidate_ms,
            comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
            comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
            comparison.candidate.median_blocking_wait_count,
            comparison.candidate.kernel_launch_count,
        );
        // Resident Qwen 4 passes host token IDs directly into forward entry
        // points so verification completes in one final logits synchronization.
        if matches!(residency_mode, Qwen4ResidencyMode::ResidentWholeModel) {
            assert_eq!(
                comparison.candidate.median_blocking_wait_count.round() as u64,
                1,
                "resident Qwen 4 verify should complete in 1 blocking GPU wait with zero token-ID readback wait"
            );
        }
    }
    verify_ms_by_rows
}

fn profile_mtp_head_step(model: &Qwen3_5TextModel, report_dir: &std::path::Path) -> f64 {
    let runtime = model.runtime();
    let architecture = model
        .config
        .qwen4_exp_architecture()
        .expect("Qwen 4 architecture required");
    let lane_width = (model.config.hidden_size() * architecture.residual_lane_count) as i32;
    let first_token = coding_fixture_token_ids(1)[0] as i32;
    let token_indices = runtime
        .array_from_i32(&[first_token], &[1, 1])
        .expect("token index array");
    let preceding_lanes = runtime
        .zeros(&[1, 1, lane_width], mlx_bridge::MlxDtype::BFloat16)
        .expect("preceding lanes array");
    runtime
        .evaluate_arrays(&[&token_indices, &preceding_lanes])
        .expect("MTP head inputs evaluate");

    let mut baseline_mtp_head = MtpHeadStepProcedure {
        procedure_name: "mtp-head-q1-a".to_owned(),
        model,
        token_indices: token_indices.retain().expect("retain token_indices"),
        preceding_lanes: preceding_lanes.retain().expect("retain lanes"),
        pending_head_state: None,
    };
    let mut candidate_mtp_head = MtpHeadStepProcedure {
        procedure_name: "mtp-head-q1-b".to_owned(),
        model,
        token_indices,
        preceding_lanes,
        pending_head_state: None,
    };
    let comparison = compare_procedures(
        &mut baseline_mtp_head,
        &mut candidate_mtp_head,
        ReportLocation {
            title: "qwen4-mtp-head-q1",
            directory: report_dir,
            file_base: "mtp-head-q1",
        },
    )
    .expect("MTP head procedure comparison succeeds");
    let head_ms = comparison.duration.candidate_median_microseconds / 1_000.0;
    println!(
        "[qwen4-mtp-payoff] mtp_head_q1 wall_ms={:.2} gpu_busy_ms={:.2} gpu_idle_ms={:.2} blocking_waits={:.0} launches={}",
        head_ms,
        comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
        comparison.candidate.median_blocking_wait_count,
        comparison.candidate.kernel_launch_count,
    );
    head_ms
}

fn print_mtp_payoff_table(verify_ms_by_rows: [f64; 4], head_step_ms: f64) {
    let plain_ms = verify_ms_by_rows[0];
    for draft_depth in 1..=3 {
        let sequential_head_ms = ((draft_depth - 1) as f64) * head_step_ms;
        let round_ms = verify_ms_by_rows[draft_depth] + sequential_head_ms;
        let breakeven_tokens_per_round = round_ms / plain_ms.max(1e-6);
        println!(
            "[qwen4-mtp-payoff] depth={} verify_rows={} verify_ms={:.2} seq_head_ms={:.2} total_round_ms={:.2} breakeven_tokens_per_round={:.2}",
            draft_depth,
            draft_depth + 1,
            verify_ms_by_rows[draft_depth],
            sequential_head_ms,
            round_ms,
            breakeven_tokens_per_round,
        );
    }
}
