//! Qwen 4 DFlash2 branching draft-tree exactness, rewind parity, and GPU payoff
//! profiling across verify budgets (`M = 1, 4, 6, 8` rows, #3157).
//!
//! Run via:
//! `cargo measure qwen4-dflash2-payoff --configuration PATH`

use std::path::Path;

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{MeasuredProcedure, ReportLocation, compare_procedures};
use model_serving::DraftTreeTarget;
use model_serving::qwen3_5_core::draft_tree_decode::draft_round_target::{
    DraftRoundTarget, RoundTree,
};
use model_serving::qwen3_5_core::draft_tree_decode::engine_draft_runtime::{
    Qwen3_5DraftRuntimeLoadOutcome, Qwen3_5SpeculativeDraftRuntime,
};
use model_serving::qwen3_5_core::draft_tree_decode::speculation_session_admission::VerificationTokenChoice;
use model_serving::speculative_decoding::dflash_drafter::{
    DrafterContextStates, drafted_hidden_rows,
};
use model_serving::speculative_decoding::tree_rows::TreeRows;
use model_serving::{PerformanceAttribution, Qwen3_5TextModel, RequestDecoderStateStack};
use serial_test::serial;

use super::qwen4_profiling_context::{
    SyntheticLongContextFixture, coding_fixture_token_ids, load_qwen4_profiling_model,
    prepare_qwen4_decoder_state, profiler_report_directory,
};
use super::support::pack_directory;

const REPORT_SUBDIRECTORY: &str = "qwen4-dflash2-payoff";
const SHORT_PROMPT_TOKEN_COUNT: usize = 256;
const SPARSE_BRANCHING_CONTEXT_TOKENS: usize = 2_503;
const PROFILE_CONTEXT_TOKENS: i32 = 1_024;
const VERIFY_ROW_COUNTS: [usize; 4] = [1, 4, 6, 8];
const BUDGET_SWEEP: [usize; 3] = [3, 5, 7];

#[test]
#[ignore = "loads a real Qwen 4 model and paired DFlash2 drafter on the GPU"]
#[serial]
fn should_profile_qwen4_dflash2_acceptance_parity_and_payoff() {
    let mut loaded = load_qwen4_profiling_model();
    if loaded.model.config.qwen4_exp_architecture().is_none() {
        println!("[qwen4-dflash2-payoff] skipping non-Qwen4 pack");
        return;
    }
    let model_directory = pack_directory();
    let draft_runtime = load_paired_dflash2_runtime(
        &mut loaded.model,
        loaded.active_memory_limit_bytes as usize,
        &model_directory,
    );
    let model = &loaded.model;
    let prompt_token_ids = coding_fixture_token_ids(SHORT_PROMPT_TOKEN_COUNT);
    println!(
        "[qwen4-dflash2-payoff] residency={:?} prompt_tokens={} taps={:?} block_size={}",
        loaded.residency_mode,
        prompt_token_ids.len(),
        draft_runtime.drafter_configuration.target_tap_layer_ids,
        draft_runtime.drafter_configuration.block_size,
    );

    verify_round_tree_rewind_matrix(model, &draft_runtime, &prompt_token_ids);
    verify_sparse_context_branching_tree_exactness(model, &draft_runtime);
    run_profiler_payoff_ladder(model, &draft_runtime);
}

pub(super) fn load_paired_dflash2_runtime(
    model: &mut Qwen3_5TextModel,
    active_memory_limit_bytes: usize,
    model_directory: &Path,
) -> Qwen3_5SpeculativeDraftRuntime {
    let outcome = Qwen3_5SpeculativeDraftRuntime::load_for_target(
        model,
        active_memory_limit_bytes,
        model_directory,
        &mut PerformanceAttribution::disabled(),
    )
    .expect("DFlash2 drafter load succeeds");
    match outcome {
        Qwen3_5DraftRuntimeLoadOutcome::Loaded(runtime) => *runtime,
        Qwen3_5DraftRuntimeLoadOutcome::NoPairedDrafter => {
            panic!(
                "no paired DFlash2 drafter found beside {}",
                model_directory.display()
            )
        }
        Qwen3_5DraftRuntimeLoadOutcome::KernelsUnavailable => {
            panic!("GPU kernels unavailable for DFlash2 drafter")
        }
    }
}

fn verify_round_tree_rewind_matrix(
    model: &Qwen3_5TextModel,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    prompt_token_ids: &[u32],
) {
    let probe_tokens = coding_fixture_token_ids(16);
    let chain_tokens = &probe_tokens[..8];
    let tap_layer_ids = &draft_runtime.drafter_configuration.target_tap_layer_ids;
    // Minimal warmup pass before exactness and profiler measurements.
    let _ = direct_step_logits(model, prompt_token_ids, &chain_tokens[..1], probe_tokens[8]);
    for kept_count in 1..=chain_tokens.len() {
        let rewound_logits = rewound_step_logits(
            model,
            prompt_token_ids,
            chain_tokens,
            tap_layer_ids,
            kept_count,
            probe_tokens[8],
        );
        let direct_logits = direct_step_logits(
            model,
            prompt_token_ids,
            &chain_tokens[..kept_count],
            probe_tokens[8],
        );
        let (rewound_argmax, direct_argmax, mean_diff, max_diff, _) =
            compare_logit_vectors(model, &rewound_logits, &direct_logits);
        println!(
            "[qwen4-dflash2-payoff] rewind kept={kept_count}/8 argmax={rewound_argmax}/{direct_argmax} mean_diff={mean_diff:.4} max_diff={max_diff:.4}"
        );
        assert_eq!(rewound_argmax, direct_argmax);
        assert!(
            mean_diff < 0.75,
            "kept={kept_count}/8 diverged from direct forward: mean_diff={mean_diff}"
        );
    }
}

fn verify_sparse_context_branching_tree_exactness(
    model: &Qwen3_5TextModel,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
) {
    // 2,503 tokens sits strictly past indexer_budget=2,048 with past_tail_len=3
    // so row 0 completes block 625 and deeper branches cross another boundary.
    let sparse_prompt_tokens = coding_fixture_token_ids(SPARSE_BRANCHING_CONTEXT_TOKENS);
    let candidate_tokens = coding_fixture_token_ids(20);
    let tree_rows = TreeRows {
        token_ids: candidate_tokens[..6].to_vec(),
        parent_rows: vec![None, Some(0), Some(0), Some(1), Some(2), Some(3)],
        depths: vec![0, 1, 1, 2, 2, 3],
    };
    let tap_layer_ids = &draft_runtime.drafter_configuration.target_tap_layer_ids;
    let branches: [(&str, &[usize]); 2] = [("branch_A", &[0, 1, 3, 5]), ("branch_B", &[0, 2, 4])];
    for (branch_label, kept_rows) in branches {
        assert_sparse_branch_matches_direct(
            model,
            &sparse_prompt_tokens,
            &tree_rows,
            tap_layer_ids,
            branch_label,
            kept_rows,
            candidate_tokens[10],
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_sparse_branch_matches_direct(
    model: &Qwen3_5TextModel,
    sparse_prompt_tokens: &[u32],
    tree_rows: &TreeRows,
    tap_layer_ids: &[i32],
    branch_label: &str,
    kept_rows: &[usize],
    follow_up_token_id: u32,
) {
    let mut decoder_state =
        prepare_qwen4_decoder_state(model, None, None).expect("Qwen 4 decoder state prepares");
    let _ = model
        .forward_chunk_with_performance_attribution(
            sparse_prompt_tokens,
            0,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("sparse prefill runs");
    let verified = model
        .verify_round_tree(
            RoundTree {
                tree_rows,
                anchor_position: sparse_prompt_tokens.len() as u32,
                tap_layer_ids,
                target_token_choice: VerificationTokenChoice::HighestLogit,
                retain_raw_logits_for_constraints: false,
            },
            &mut decoder_state,
        )
        .expect("sparse branching tree verifies");
    model
        .commit_round_tree(&mut decoder_state, verified.commit, kept_rows)
        .expect("sparse branching tree commits");
    let tree_next_logits = model
        .forward_chunk_with_performance_attribution(
            &[follow_up_token_id],
            (sparse_prompt_tokens.len() + kept_rows.len()) as u32,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("follow-up step runs");
    let branch_token_ids: Vec<u32> = kept_rows
        .iter()
        .map(|&row| tree_rows.token_ids[row])
        .collect();
    let direct_logits = direct_step_logits(
        model,
        sparse_prompt_tokens,
        &branch_token_ids,
        follow_up_token_id,
    );
    let (tree_argmax, direct_argmax, mean_diff, max_diff, top1_margin) =
        compare_logit_vectors(model, &tree_next_logits, &direct_logits);
    println!(
        "[qwen4-dflash2-payoff] sparse_branching {branch_label} (ctx=2503) argmax={tree_argmax}/{direct_argmax} top1_margin={top1_margin:.4} mean_diff={mean_diff:.4} max_diff={max_diff:.4}"
    );
    // 6-row `verify_round_tree` vs 3-row `direct_step_logits` triggers different
    // MLX `GatherQMM` BF16 accumulation across 40 mixed 4-bit/5-bit MoE layers,
    // which can flip a near-tied top-2 pair within `max_diff`.
    assert!(
        tree_argmax == direct_argmax || top1_margin <= max_diff,
        "sparse branching tree {branch_label} top-1 margin {top1_margin} exceeded max_diff {max_diff}"
    );
    assert!(
        mean_diff < 0.75,
        "sparse branching tree {branch_label} diverged: mean_diff={mean_diff}"
    );
}

fn rewound_step_logits(
    model: &Qwen3_5TextModel,
    prompt_token_ids: &[u32],
    chain_tokens: &[u32],
    tap_layer_ids: &[i32],
    kept_count: usize,
    next_token_id: u32,
) -> MlxArray {
    let mut decoder_state =
        prepare_qwen4_decoder_state(model, None, None).expect("decoder state prepares");
    let _ = model
        .forward_chunk_with_performance_attribution(
            prompt_token_ids,
            0,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("prefill");
    let offset = prompt_token_ids.len() as u32;
    let tree_rows = TreeRows::from_linear_chain(chain_tokens[0], &chain_tokens[1..]);
    let verified = model
        .verify_round_tree(
            RoundTree {
                tree_rows: &tree_rows,
                anchor_position: offset,
                tap_layer_ids,
                target_token_choice: VerificationTokenChoice::HighestLogit,
                retain_raw_logits_for_constraints: false,
            },
            &mut decoder_state,
        )
        .expect("8-row verify");
    assert_eq!(verified.hidden_state_taps.len(), tap_layer_ids.len());
    let kept_indices: Vec<usize> = (0..kept_count).collect();
    model
        .commit_round_tree(&mut decoder_state, verified.commit, &kept_indices)
        .expect("commit rewinds");
    model
        .forward_chunk_with_performance_attribution(
            &[next_token_id],
            offset + kept_count as u32,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("step after commit")
}

fn direct_step_logits(
    model: &Qwen3_5TextModel,
    prompt_token_ids: &[u32],
    kept_token_ids: &[u32],
    next_token_id: u32,
) -> MlxArray {
    let mut decoder_state =
        prepare_qwen4_decoder_state(model, None, None).expect("direct decoder state prepares");
    let _ = model
        .forward_chunk_with_performance_attribution(
            prompt_token_ids,
            0,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("direct prefill");
    let offset = prompt_token_ids.len() as u32;
    let _ = model
        .forward_chunk_with_performance_attribution(
            kept_token_ids,
            offset,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("direct kept rows");
    model
        .forward_chunk_with_performance_attribution(
            &[next_token_id],
            offset + kept_token_ids.len() as u32,
            &mut decoder_state,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("direct step")
}

fn compare_logit_vectors(
    model: &Qwen3_5TextModel,
    candidate_logits: &MlxArray,
    reference_logits: &MlxArray,
) -> (usize, usize, f32, f32, f32) {
    let candidate_f32 = model
        .runtime()
        .astype(candidate_logits, mlx_bridge::MlxDtype::Float32)
        .expect("candidate f32");
    let reference_f32 = model
        .runtime()
        .astype(reference_logits, mlx_bridge::MlxDtype::Float32)
        .expect("reference f32");
    model
        .runtime()
        .evaluate_arrays(&[&candidate_f32, &reference_f32])
        .expect("evaluate logits");
    let candidate_logits_f32 = candidate_f32.to_vec_f32().expect("candidate values");
    let reference_logits_f32 = reference_f32.to_vec_f32().expect("reference values");
    assert!(
        !candidate_logits_f32.is_empty(),
        "candidate logits must not be empty"
    );
    assert_eq!(
        candidate_logits_f32.len(),
        reference_logits_f32.len(),
        "candidate and reference logits must have matching lengths"
    );
    for (token_index, (&candidate_logit, &reference_logit)) in candidate_logits_f32
        .iter()
        .zip(reference_logits_f32.iter())
        .enumerate()
    {
        assert!(
            candidate_logit.is_finite() && reference_logit.is_finite(),
            "non-finite logit at index {token_index}: candidate={candidate_logit}, reference={reference_logit}"
        );
    }
    let max_diff = candidate_logits_f32
        .iter()
        .zip(reference_logits_f32.iter())
        .map(|(candidate_logit, reference_logit)| (candidate_logit - reference_logit).abs())
        .fold(0.0_f32, f32::max);
    let mean_diff = candidate_logits_f32
        .iter()
        .zip(reference_logits_f32.iter())
        .map(|(candidate_logit, reference_logit)| (candidate_logit - reference_logit).abs())
        .sum::<f32>()
        / candidate_logits_f32.len() as f32;
    let candidate_argmax = argmax_index(&candidate_logits_f32);
    let reference_argmax = argmax_index(&reference_logits_f32);
    let top1_margin =
        (reference_logits_f32[reference_argmax] - reference_logits_f32[candidate_argmax]).abs();
    (
        candidate_argmax,
        reference_argmax,
        mean_diff,
        max_diff,
        top1_margin,
    )
}

fn argmax_index(logits: &[f32]) -> usize {
    assert!(!logits.is_empty(), "argmax_index requires non-empty logits");
    assert!(
        logits.iter().all(|logit| !logit.is_nan()),
        "argmax_index received NaN logit"
    );
    // Match MLX/NumPy `argmax` tie-breaking (lowest index wins on exact ties)
    // rather than `Iterator::max_by`'s default last-index tie-breaker, which
    // flips when an 8-row `qmm_nax` vs 2-row `qmv` 1-ULP difference lands on
    // an exact BF16 top-2 tie.
    logits
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1).then_with(|| right.0.cmp(&left.0)))
        .map(|(token_index, _)| token_index)
        .expect("non-empty logits must have a maximum")
}

fn build_branching_fixture_tree(row_count: usize) -> TreeRows {
    let token_ids = coding_fixture_token_ids(row_count.max(1));
    if row_count <= 2 {
        return TreeRows::from_linear_chain(token_ids[0], &token_ids[1..row_count]);
    }
    let mut parent_rows = Vec::with_capacity(row_count);
    let mut depths = Vec::with_capacity(row_count);
    parent_rows.push(None);
    depths.push(0);
    for child_row in 1..row_count {
        let parent_row = (child_row - 1) / 2;
        parent_rows.push(Some(parent_row));
        depths.push(depths[parent_row] + 1);
    }
    TreeRows {
        token_ids: token_ids[..row_count].to_vec(),
        parent_rows,
        depths,
    }
}

struct BranchingTreeVerifyProcedure<'a> {
    procedure_name: String,
    model: &'a Qwen3_5TextModel,
    long_context: &'a SyntheticLongContextFixture,
    tree_rows: TreeRows,
    tap_layer_ids: Vec<i32>,
    pending_state: Option<RequestDecoderStateStack>,
}

impl MeasuredProcedure for BranchingTreeVerifyProcedure<'_> {
    fn name(&self) -> &str {
        &self.procedure_name
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.pending_state = Some(prepare_qwen4_decoder_state(
            self.model,
            Some(self.long_context),
            None,
        )?);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let mut decoder_state = self
            .pending_state
            .take()
            .ok_or_else(|| "verify procedure ran without prepare".to_owned())?;
        let offset = self.long_context.past_token_count as u32;
        if self.tree_rows.row_count() == 1 {
            let logits = self
                .model
                .forward_chunk_with_performance_attribution(
                    &self.tree_rows.token_ids,
                    offset,
                    &mut decoder_state,
                    &mut PerformanceAttribution::disabled(),
                )
                .map_err(|execution_error| execution_error.to_string())?;
            return self
                .model
                .runtime()
                .evaluate_arrays(&[&logits])
                .map_err(|runtime_error| runtime_error.to_string());
        }
        let verified = self
            .model
            .verify_round_tree(
                RoundTree {
                    tree_rows: &self.tree_rows,
                    anchor_position: offset,
                    tap_layer_ids: &self.tap_layer_ids,
                    target_token_choice: VerificationTokenChoice::HighestLogit,
                    retain_raw_logits_for_constraints: false,
                },
                &mut decoder_state,
            )
            .map_err(|execution_error| execution_error.to_string())?;
        let _ = verified.hidden_state_taps;
        Ok(())
    }
}

struct DrafterForwardProcedure<'a> {
    procedure_name: String,
    model: &'a Qwen3_5TextModel,
    draft_runtime: &'a Qwen3_5SpeculativeDraftRuntime,
    block_ids: MlxArray,
    tap_rows: MlxArray,
    context_states: Option<DrafterContextStates>,
}

impl MeasuredProcedure for DrafterForwardProcedure<'_> {
    fn name(&self) -> &str {
        &self.procedure_name
    }

    fn prepare(&mut self) -> Result<(), String> {
        self.context_states = Some(DrafterContextStates::new(
            &self.draft_runtime.drafter_configuration,
            0,
        ));
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let mut context_states = self
            .context_states
            .take()
            .ok_or_else(|| "drafter procedure ran without prepare".to_owned())?;
        let hidden_rows = drafted_hidden_rows(
            self.model.runtime(),
            &self.draft_runtime.drafter_weights,
            &self.draft_runtime.drafter_configuration,
            self.model.draft_tree_model_base(),
            &mut context_states,
            &self.block_ids,
            &self.tap_rows,
        )
        .map_err(|execution_error| execution_error.to_string())?;
        self.model
            .runtime()
            .evaluate_arrays(&[&hidden_rows])
            .map_err(|runtime_error| runtime_error.to_string())
    }
}

fn run_profiler_payoff_ladder(
    model: &Qwen3_5TextModel,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
) {
    let long_context = SyntheticLongContextFixture::build(model, PROFILE_CONTEXT_TOKENS);
    let report_directory = profiler_report_directory(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory creates");
    let tap_layer_ids = draft_runtime
        .drafter_configuration
        .target_tap_layer_ids
        .clone();
    let mut verify_milliseconds_by_slot = [0.0_f64; 4];
    for (slot_index, &row_count) in VERIFY_ROW_COUNTS.iter().enumerate() {
        verify_milliseconds_by_slot[slot_index] = profile_single_verify_row_count(
            model,
            &long_context,
            &tap_layer_ids,
            &report_directory,
            row_count,
        );
    }
    let drafter_milliseconds = profile_drafter_forward(model, draft_runtime, &report_directory);
    let plain_milliseconds = verify_milliseconds_by_slot[0];
    for (budget_index, &node_budget) in BUDGET_SWEEP.iter().enumerate() {
        let verify_milliseconds = verify_milliseconds_by_slot[budget_index + 1];
        let round_milliseconds = verify_milliseconds + drafter_milliseconds;
        println!(
            "[qwen4-dflash2-payoff] budget={} rows={} verify_ms={:.2} drafter_ms={:.2} round_ms={:.2} breakeven_al={:.2}",
            node_budget,
            node_budget + 1,
            verify_milliseconds,
            drafter_milliseconds,
            round_milliseconds,
            round_milliseconds / plain_milliseconds.max(1e-6),
        );
    }
}

fn profile_single_verify_row_count(
    model: &Qwen3_5TextModel,
    long_context: &SyntheticLongContextFixture,
    tap_layer_ids: &[i32],
    report_directory: &Path,
    row_count: usize,
) -> f64 {
    let mut baseline_procedure = BranchingTreeVerifyProcedure {
        procedure_name: "target-q1".to_owned(),
        model,
        long_context,
        tree_rows: build_branching_fixture_tree(1),
        tap_layer_ids: tap_layer_ids.to_vec(),
        pending_state: None,
    };
    let mut candidate_procedure = BranchingTreeVerifyProcedure {
        procedure_name: format!("dflash2-verify-q{row_count}"),
        model,
        long_context,
        tree_rows: build_branching_fixture_tree(row_count),
        tap_layer_ids: tap_layer_ids.to_vec(),
        pending_state: None,
    };
    let comparison = compare_procedures(
        &mut baseline_procedure,
        &mut candidate_procedure,
        ReportLocation {
            title: &format!("qwen4-dflash2-verify-q{row_count}"),
            directory: report_directory,
            file_base: &format!("verify-q{row_count}"),
        },
    )
    .expect("verify comparison succeeds");
    let verify_milliseconds = comparison.duration.candidate_median_microseconds / 1_000.0;
    println!(
        "[qwen4-dflash2-payoff] profile_verify rows={} wall_ms={:.2} gpu_busy_ms={:.2} gpu_idle_ms={:.2} blocking_waits={:.0} launches={}",
        row_count,
        verify_milliseconds,
        comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
        comparison.candidate.median_blocking_wait_count,
        comparison.candidate.kernel_launch_count,
    );
    verify_milliseconds
}

fn profile_drafter_forward(
    model: &Qwen3_5TextModel,
    draft_runtime: &Qwen3_5SpeculativeDraftRuntime,
    report_directory: &Path,
) -> f64 {
    let runtime = model.runtime();
    let drafter_configuration = &draft_runtime.drafter_configuration;
    let mut block_token_ids =
        vec![drafter_configuration.mask_token_id; drafter_configuration.block_size as usize];
    block_token_ids[0] = coding_fixture_token_ids(1)[0];
    let block_token_array = runtime
        .array_from_u32(&block_token_ids, &[1, drafter_configuration.block_size])
        .expect("block token ids allocate");
    let tap_rows_array = runtime
        .zeros(
            &[1, 4, drafter_configuration.tap_width()],
            mlx_bridge::MlxDtype::BFloat16,
        )
        .expect("tap zero tensor allocates");
    runtime
        .evaluate_arrays(&[&block_token_array, &tap_rows_array])
        .expect("evaluate drafter inputs");
    let mut baseline_procedure = DrafterForwardProcedure {
        procedure_name: "drafter-b8-a".to_owned(),
        model,
        draft_runtime,
        block_ids: block_token_array.retain().expect("retain"),
        tap_rows: tap_rows_array.retain().expect("retain"),
        context_states: None,
    };
    let mut candidate_procedure = DrafterForwardProcedure {
        procedure_name: "drafter-b8-b".to_owned(),
        model,
        draft_runtime,
        block_ids: block_token_array,
        tap_rows: tap_rows_array,
        context_states: None,
    };
    let comparison = compare_procedures(
        &mut baseline_procedure,
        &mut candidate_procedure,
        ReportLocation {
            title: "qwen4-dflash2-drafter-b8",
            directory: report_directory,
            file_base: "drafter-b8",
        },
    )
    .expect("drafter comparison succeeds");
    let drafter_milliseconds = comparison.duration.candidate_median_microseconds / 1_000.0;
    println!(
        "[qwen4-dflash2-payoff] profile_drafter block=8 wall_ms={:.2} gpu_busy_ms={:.2} gpu_idle_ms={:.2} blocking_waits={:.0} launches={}",
        drafter_milliseconds,
        comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
        comparison.candidate.median_blocking_wait_count,
        comparison.candidate.kernel_launch_count,
    );
    drafter_milliseconds
}

#[test]
fn should_break_argmax_ties_toward_lowest_index_and_handle_negatives() {
    assert_eq!(argmax_index(&[1.0, 19.125, 19.125, 2.0]), 1);
    assert_eq!(argmax_index(&[-5.0, -2.5, -2.5, -10.0]), 1);
    assert_eq!(argmax_index(&[0.0]), 0);
}

#[test]
#[should_panic(expected = "NaN")]
fn should_reject_nan_logits_in_argmax_index() {
    let _ = argmax_index(&[1.0, f32::NAN, 2.0]);
}
