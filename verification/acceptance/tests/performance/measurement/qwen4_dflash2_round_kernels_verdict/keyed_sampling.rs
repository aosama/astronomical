//! Paired 12-round verdicts for `#3645` Option 3: GPU
//! `vocabulary_top_k_keyed_sample` vs `sampling_distribution_rows` + host
//! `keyed_sample` (unconstrained `TopKTopP`) and vs host
//! `SequentialLogitConstraints::verify_tree_rows_from_mlx_logits` (with
//! ancestor-aware `repetition_penalty = 1.15` over `2,000` seen tokens).

use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredProcedure, ReportLocation, compare_procedures};
use model_primitives::gpu_token_sampling::{
    AncestorRepetitionPenalty, KeyedTopKSampleRequest, build_seen_token_bitset,
    compute_row_ancestor_masks, sampling_distribution_rows, vocabulary_top_k_keyed_sample,
};
use model_serving::ThinkingBudgetState;
use model_serving::qwen3_5_core::draft_tree_decode::sequential_constrained_verification::SequentialLogitConstraints;
use model_serving::qwen3_5_core::draft_tree_decode::speculation_session_admission::VerificationTokenChoice;
use model_serving::speculative_decoding::keyed_sampling::keyed_sample;
use model_serving::speculative_decoding::tree_rows::TreeRows;
use model_serving::speculative_decoding::verification_decision::TargetDistribution;
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::super::grouped_dynamic_convolution_verdict::random_bf16;
use super::super::k_row_verify_cost::initialize_runtime;
use super::super::verdict_text::metric_text;
use super::conv_and_shortlist::prepare_report_directory;

const FULL_VOCABULARY_WIDTH: i32 = 248_320;
const VERIFY_ROWS: i32 = 8;
const VERIFY_TOP_K: u16 = 20;
const VERIFY_TOP_P_THOUSANDTHS: u16 = 950;
const VERIFY_TEMP_THOUSANDTHS: u16 = 1_000;
const REPETITION_PENALTY_THOUSANDTHS: u16 = 1_150;
const SEEN_TOKEN_COUNT: usize = 2_000;
const KEYED_SEED: u64 = 0x517C_C1B7_2722_0A95;

struct UnconstrainedSamplingProcedure<'fixture> {
    name: &'static str,
    use_gpu_keyed: bool,
    runtime: &'fixture MlxRuntime,
    logits: &'fixture MlxArray,
    row_next_positions: &'fixture [u32],
    last_picks: Vec<u32>,
}

fn keyed_sample_request<'a>(
    row_next_positions: &'a [u32],
    repetition_penalty: Option<&'a AncestorRepetitionPenalty<'a>>,
) -> KeyedTopKSampleRequest<'a> {
    KeyedTopKSampleRequest {
        kept_count: i32::from(VERIFY_TOP_K),
        temperature_thousandths: VERIFY_TEMP_THOUSANDTHS,
        top_p_thousandths: VERIFY_TOP_P_THOUSANDTHS,
        keyed_seed: KEYED_SEED,
        row_next_positions,
        repetition_penalty,
    }
}

impl MeasuredProcedure for UnconstrainedSamplingProcedure<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn prepare(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        if self.use_gpu_keyed {
            let picked = vocabulary_top_k_keyed_sample(
                self.runtime,
                self.logits,
                &keyed_sample_request(self.row_next_positions, None),
            )
            .map_err(|err| err.to_string())?;
            self.runtime
                .evaluate_arrays(&[&picked])
                .map_err(|err| err.to_string())?;
            self.last_picks = picked.to_vec_u32().map_err(|err| err.to_string())?;
            return Ok(());
        }
        let (ids, probs) = sampling_distribution_rows(
            self.runtime,
            self.logits,
            VERIFY_TEMP_THOUSANDTHS,
            VERIFY_TOP_P_THOUSANDTHS,
            VERIFY_TOP_K,
        )
        .map_err(|err| err.to_string())?;
        self.runtime
            .evaluate_arrays(&[&ids, &probs])
            .map_err(|err| err.to_string())?;
        let kept_ids = ids.to_vec_u32().map_err(|err| err.to_string())?;
        let kept_probs = probs.to_vec_f32().map_err(|err| err.to_string())?;
        let k = usize::from(VERIFY_TOP_K);
        self.last_picks.clear();
        for (row_index, &next_pos) in self.row_next_positions.iter().enumerate() {
            let range = row_index * k..(row_index + 1) * k;
            let dist = TargetDistribution {
                token_ids: &kept_ids[range.clone()],
                probabilities: &kept_probs[range],
            };
            let pick = keyed_sample(KEYED_SEED, u64::from(next_pos), &dist)
                .ok_or("empty target distribution")?;
            self.last_picks.push(pick);
        }
        Ok(())
    }
}

struct PenalizedSamplingProcedure<'fixture> {
    name: &'static str,
    use_gpu_penalized: bool,
    runtime: &'fixture MlxRuntime,
    logits: &'fixture MlxArray,
    tree_rows: &'fixture TreeRows,
    seen_token_ids: &'fixture [u32],
    row_next_positions: &'fixture [u32],
    tree_token_ids_gpu: &'fixture MlxArray,
    row_ancestor_masks_gpu: &'fixture MlxArray,
    last_kept: (Vec<usize>, u32),
}

impl MeasuredProcedure for PenalizedSamplingProcedure<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn prepare(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let choice = VerificationTokenChoice::TopKTopP {
            temperature_thousandths: VERIFY_TEMP_THOUSANDTHS,
            top_k: VERIFY_TOP_K,
            top_p_thousandths: VERIFY_TOP_P_THOUSANDTHS,
        };
        if self.use_gpu_penalized {
            let seen_bitset = build_seen_token_bitset(
                self.runtime,
                FULL_VOCABULARY_WIDTH as usize,
                self.seen_token_ids,
            )
            .map_err(|err| err.to_string())?;
            let penalty = AncestorRepetitionPenalty {
                seen_bitset: &seen_bitset,
                tree_token_ids: self.tree_token_ids_gpu,
                row_ancestor_masks: self.row_ancestor_masks_gpu,
                repetition_penalty_thousandths: REPETITION_PENALTY_THOUSANDTHS,
            };
            let picked = vocabulary_top_k_keyed_sample(
                self.runtime,
                self.logits,
                &keyed_sample_request(self.row_next_positions, Some(&penalty)),
            )
            .map_err(|err| err.to_string())?;
            self.runtime
                .evaluate_arrays(&[&picked])
                .map_err(|err| err.to_string())?;
            let picks = picked.to_vec_u32().map_err(|err| err.to_string())?;
            let kept = self.tree_rows.kept_chain(&picks);
            self.last_kept = (kept.rows, kept.next_token_id);
            return Ok(());
        }
        let logits_f32 = self
            .runtime
            .astype(self.logits, MlxDtype::Float32)
            .map_err(|err| err.to_string())?;
        self.runtime
            .evaluate_arrays(&[&logits_f32])
            .map_err(|err| err.to_string())?;
        let mut constraints = SequentialLogitConstraints {
            repetition_penalty_thousandths: REPETITION_PENALTY_THOUSANDTHS,
            penalized_token_ids: self.seen_token_ids.to_vec(),
            structured_generation: None,
            thinking_budget_state: ThinkingBudgetState::new(false, None, Vec::new(), Vec::new())
                .map_err(|err| err.to_string())?,
        };
        let kept = constraints
            .verify_tree_rows_from_mlx_logits(
                self.runtime,
                self.tree_rows,
                512,
                &logits_f32,
                choice,
                KEYED_SEED,
            )
            .map_err(|err| err.to_string())?;
        self.last_kept = (kept.rows, kept.next_token_id);
        Ok(())
    }
}

#[test]
#[ignore = "GPU profiler verdict; run via cargo measure qwen4-dflash2-round-kernels-verdict"]
#[serial]
fn should_give_verdict_on_qwen4_dflash2_gpu_keyed_sampling_and_penalty() {
    let runtime = initialize_runtime();
    let report_directory = prepare_report_directory();
    let logits = random_bf16(
        &runtime,
        &[1, VERIFY_ROWS, FULL_VOCABULARY_WIDTH],
        3.0,
        36_453,
    );
    runtime.evaluate_arrays(&[&logits]).expect("eval logits");
    let tree_rows = TreeRows::from_linear_chain(101, &[202, 303, 404, 505, 606, 707, 808]);
    let row_next_positions: Vec<u32> = tree_rows
        .positions(512)
        .into_iter()
        .map(|pos| (pos + 1) as u32)
        .collect();

    compare_unconstrained_sampling(&runtime, &logits, &row_next_positions, &report_directory);
    compare_penalized_sampling(
        &runtime,
        &logits,
        &tree_rows,
        &row_next_positions,
        "opt3b_penalized_1row_mismatch",
        &report_directory,
    );
    // Realistic DFlash2 round: 5 draft tokens accepted so host sequential
    // verification must walk 6 rows of 248,320 logits.
    let accepted_logits = build_five_accepted_logits(&runtime, &logits, &tree_rows);
    compare_penalized_sampling(
        &runtime,
        &accepted_logits,
        &tree_rows,
        &row_next_positions,
        "opt3b_penalized_5row_accepted",
        &report_directory,
    );
}

fn build_five_accepted_logits(
    runtime: &MlxRuntime,
    base_logits: &MlxArray,
    tree_rows: &TreeRows,
) -> MlxArray {
    let mut values = runtime
        .astype(base_logits, MlxDtype::Float32)
        .expect("f32")
        .to_vec_f32()
        .expect("vec");
    let vocab = FULL_VOCABULARY_WIDTH as usize;
    for row in 0..5 {
        let next_tok = tree_rows.token_ids[row + 1] as usize;
        values[row * vocab + next_tok] = 40.0_f32;
    }
    let f32_arr = runtime
        .array_from_f32(&values, &[1, VERIFY_ROWS, FULL_VOCABULARY_WIDTH])
        .expect("accepted f32");
    let bf16_arr = runtime.astype(&f32_arr, MlxDtype::BFloat16).expect("bf16");
    runtime
        .evaluate_arrays(&[&bf16_arr])
        .expect("eval accepted");
    bf16_arr
}

fn compare_unconstrained_sampling(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    row_next_positions: &[u32],
    report_directory: &Path,
) {
    let make_proc = |name, use_gpu_keyed| UnconstrainedSamplingProcedure {
        name,
        use_gpu_keyed,
        runtime,
        logits,
        row_next_positions,
        last_picks: Vec::new(),
    };
    let mut baseline = make_proc("sampling_dist_rows_plus_host", false);
    let mut candidate = make_proc("gpu_vocabulary_top_k_keyed_sample", true);
    let comparison = compare_procedures(
        &mut baseline,
        &mut candidate,
        ReportLocation {
            title: "Unconstrained TopKTopP verify sampling (#3645 Option 3A)",
            directory: report_directory,
            file_base: "opt3a_unconstrained_top_k_top_p",
        },
    )
    .expect("Option 3A comparison succeeds");
    assert_eq!(
        baseline.last_picks, candidate.last_picks,
        "GPU keyed Gumbel-max must match host keyed_sample on unconstrained TopKTopP"
    );
    eprintln!(
        "[qwen4-dflash2-verdict] opt3a_unconstrained_r8_v248k launches={}->{} | wall {} | GPU busy {}",
        comparison.baseline.kernel_launch_count,
        comparison.candidate.kernel_launch_count,
        metric_text(&comparison.duration, "gpu_keyed"),
        metric_text(&comparison.gpu_busy, "gpu_keyed"),
    );
}

fn compare_penalized_sampling(
    runtime: &MlxRuntime,
    logits: &MlxArray,
    tree_rows: &TreeRows,
    row_next_positions: &[u32],
    file_base: &str,
    report_directory: &Path,
) {
    let mut seen_token_ids: Vec<u32> = (0..SEEN_TOKEN_COUNT as u32)
        .map(|i| (i * 113 + 7) % FULL_VOCABULARY_WIDTH as u32)
        .collect();
    seen_token_ids.sort_unstable();
    seen_token_ids.dedup();
    let ancestor_masks =
        compute_row_ancestor_masks(&tree_rows.parent_rows).expect("ancestor masks");
    let tree_token_ids_gpu = runtime
        .array_from_u32(&tree_rows.token_ids, &[VERIFY_ROWS])
        .expect("tree token ids");
    let row_ancestor_masks_gpu = runtime
        .array_from_u32(&ancestor_masks, &[VERIFY_ROWS])
        .expect("ancestor masks gpu");
    runtime
        .evaluate_arrays(&[&tree_token_ids_gpu, &row_ancestor_masks_gpu])
        .expect("eval tree penalty arrays");

    let make_proc = |name, use_gpu_penalized| PenalizedSamplingProcedure {
        name,
        use_gpu_penalized,
        runtime,
        logits,
        tree_rows,
        seen_token_ids: &seen_token_ids,
        row_next_positions,
        tree_token_ids_gpu: &tree_token_ids_gpu,
        row_ancestor_masks_gpu: &row_ancestor_masks_gpu,
        last_kept: (Vec::new(), 0),
    };
    let mut baseline = make_proc("host_raw_logits_repetition_penalty", false);
    let mut candidate = make_proc("gpu_ancestor_penalized_keyed_sample", true);
    let comparison = compare_procedures(
        &mut baseline,
        &mut candidate,
        ReportLocation {
            title: "Repetition-penalized TopKTopP verify sampling (#3645 Option 3B)",
            directory: report_directory,
            file_base,
        },
    )
    .expect("Option 3B comparison succeeds");
    assert_eq!(
        baseline.last_kept, candidate.last_kept,
        "GPU ancestor-aware repetition penalty must match host sequential oracle"
    );
    eprintln!(
        "[qwen4-dflash2-verdict] {file_base} kept_rows={} launches={}->{} | wall {} | GPU busy {}",
        candidate.last_kept.0.len(),
        comparison.baseline.kernel_launch_count,
        comparison.candidate.kernel_launch_count,
        metric_text(&comparison.duration, "gpu_penalized"),
        metric_text(&comparison.gpu_busy, "gpu_penalized"),
    );
}
