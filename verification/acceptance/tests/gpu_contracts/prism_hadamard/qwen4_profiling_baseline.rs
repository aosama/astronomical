//! Qwen 4 / Flash-Next Phase 1 profiling baseline, kernel coverage audit,
//! long-context sparse-attention roofline breakdown, and paired A/B TPS
//! comparisons (#3100).
//!
//! Measurements run on the configured Qwen 4 pack (`model_directory`, plus
//! optional `paging_experiment.maximum_mlx_memory_gigabytes`) using the
//! repository coding fixture (`synthetic_coding_fixture.txt`):
//! - `cargo measure qwen4-profiling-baseline --configuration PATH`
//! - `cargo measure qwen4-prefill-ab-tps --configuration PATH`
//! - `cargo measure qwen4-decode-ab-tps --configuration PATH`

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{
    MeasuredJob, MeasuredProcedure, ProcedureComparison, ReportLocation, compare_procedures,
    measure_job_with_work_declarations,
};
use model_serving::qwen3_5_core::model_math::fused_moe_decode::FusedMoeDecodeKernels;
use model_serving::qwen4_exp::hc_decode_kernels::HcDecodeKernels;
use model_serving::qwen4_exp::lane_mixing_kernels::LaneMixingKernels;
use model_serving::qwen4_exp::sparse_attention_kernels::SparseAttentionKernels;
use model_serving::{
    PerformanceAttribution, Qwen3_5TextModel, Qwen4ExpModelBaseExt as _, RequestDecoderStateStack,
};
use serial_test::serial;

use super::qwen4_profiling_context::{
    Qwen4ResidencyMode, SyntheticLongContextFixture, coding_fixture_token_ids,
    evaluated_lane_inputs, forward_one_profiled_decoder_layer, load_qwen4_profiling_model,
    prepare_qwen4_decoder_state, print_kernel_coverage_audit, print_top_roofline_nodes,
    profiler_report_directory,
};
use super::qwen4_work_declarations::qwen4_layer_work_declarations;
use super::support::PREFILL_CHUNK_TOKENS;

const REPORT_SUBDIRECTORY: &str = "qwen4-profiling-baseline";
/// Past-budget context length (4,092 compressed blocks vs. 512 kept blocks),
/// chosen 16 tokens below a 256-token KV-slab growth boundary so steady-state
/// `Q = 1..=16` decode and verify rounds do not trigger a once-per-256-token
/// slab reallocation (`Concatenate` + `SliceUpdate`) on every profiled pass.
const SPARSE_CONTEXT_TOKENS: i32 = 16_368;
const DECODE_SINGLE_ROW_TOKENS: usize = 1;
const VERIFY_MULTI_ROW_TOKENS: usize = 3;
const TOP_ROOFLINE_NODE_COUNT: usize = 10;

/// Single-layer Qwen 4 profiler job supporting both causal (`past = 0`) and
/// pre-populated long-context sparse (`past = 16,368`) execution.
struct Qwen4LayerProfileJob<'model> {
    job_name: String,
    model: &'model Qwen3_5TextModel,
    layer_index: usize,
    lane_inputs: &'model MlxArray,
    token_ids: &'model [u32],
    long_context: Option<&'model SyntheticLongContextFixture>,
}

impl MeasuredJob for Qwen4LayerProfileJob<'_> {
    fn name(&self) -> &str {
        &self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut decoder_state =
            prepare_qwen4_decoder_state(self.model, self.long_context, Some(self.layer_index))?;
        self.model
            .flash_next()
            .record_qwen4_exp_forward_tokens(&mut decoder_state, self.token_ids.to_vec())
            .map_err(|token_error| token_error.to_string())?;
        let rope_offset = self.long_context.map_or(0, |long_context_fixture| {
            long_context_fixture.past_token_count
        });
        let layer_output = forward_one_profiled_decoder_layer(
            self.model,
            &mut decoder_state,
            self.layer_index,
            self.lane_inputs,
            self.token_ids.len() as i32,
            rope_offset,
        )
        .map_err(|forward_error| forward_error.to_string())?;
        Ok(vec![layer_output])
    }
}

/// Which Qwen 4 kernel stack to run in a whole-model A/B comparison procedure.
#[derive(Clone, Copy)]
enum Qwen4KernelMode {
    /// Composed MLX operations only (all custom Qwen 4 Metal kernels parked).
    ComposedMlx,
    /// Full custom Metal stack using the pre-NAX scalar sparse prefill SDPA.
    CustomScalarSparsePrefill,
    /// Full custom Metal stack with NAX sparse SDPA and sequential Gated DeltaNet.
    CustomNaxSparseSequentialGdn,
    /// Full custom Metal stack with NAX sparse SDPA and chunkwise NAX GDN, float32 indexer.
    CustomNaxWithoutIndexer,
    /// Full custom Metal stack with NAX sparse SDPA, chunkwise NAX GDN, and NAX prefill indexer.
    CustomNaxAllPrefill,
}

/// Temporarily parked Qwen 4 custom Metal kernels so A/B `compare_procedures`
/// can toggle between the composed MLX baseline (A), the scalar-sparse custom
/// stack, sequential GDN, and the full M5 NAX custom stack (B) on the same loaded model.
#[derive(Default)]
struct ParkedQwen4Kernels {
    lane_mixing: Option<LaneMixingKernels>,
    hc_decode: Option<HcDecodeKernels>,
    sparse_attention: Option<SparseAttentionKernels>,
    fused_moe_decode: Option<FusedMoeDecodeKernels>,
}

impl ParkedQwen4Kernels {
    fn apply_kernel_mode(&mut self, model: &mut Qwen3_5TextModel, mode: Qwen4KernelMode) {
        use model_serving::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
        let custom_kernels_enabled = !matches!(mode, Qwen4KernelMode::ComposedMlx);
        self.set_custom_kernels_enabled(model, custom_kernels_enabled);
        if let Some(sparse_kernels) = model
            .base
            .flash_next_accelerators_mut()
            .and_then(|flash_next| flash_next.sparse_attention_kernels.as_mut())
        {
            sparse_kernels.prefill.set_nax_prefill_enabled(matches!(
                mode,
                Qwen4KernelMode::CustomNaxSparseSequentialGdn
                    | Qwen4KernelMode::CustomNaxWithoutIndexer
                    | Qwen4KernelMode::CustomNaxAllPrefill
            ));
            sparse_kernels
                .prefill
                .set_nax_indexer_enabled(matches!(mode, Qwen4KernelMode::CustomNaxAllPrefill));
        }
        let accelerators = &mut model.base.optional_accelerators;
        if let Some(chunkwise_gdn) = accelerators.gated_delta_chunkwise_nax_kernels.as_mut() {
            chunkwise_gdn.set_enabled(matches!(
                mode,
                Qwen4KernelMode::CustomNaxWithoutIndexer | Qwen4KernelMode::CustomNaxAllPrefill
            ));
        }
    }

    fn set_custom_kernels_enabled(
        &mut self,
        model: &mut Qwen3_5TextModel,
        custom_kernels_enabled: bool,
    ) {
        use model_serving::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
        model
            .base
            .optional_accelerators
            .sorted_expert_matmul_paused_for_measurement
            .set(!custom_kernels_enabled);
        if custom_kernels_enabled {
            if self.lane_mixing.is_some()
                || self.hc_decode.is_some()
                || self.sparse_attention.is_some()
            {
                let flash_next = model.base.ensure_flash_next_accelerators_mut();
                if self.lane_mixing.is_some() {
                    flash_next.lane_mixing_kernels = self.lane_mixing.take();
                }
                if self.hc_decode.is_some() {
                    flash_next.hc_decode_kernels = self.hc_decode.take();
                }
                if self.sparse_attention.is_some() {
                    flash_next.sparse_attention_kernels = self.sparse_attention.take();
                }
            }
            if self.fused_moe_decode.is_some() {
                model.base.optional_accelerators.fused_moe_decode_kernels =
                    self.fused_moe_decode.take();
            }
        } else {
            if let Some(flash_next) = model.base.flash_next_accelerators_mut() {
                if flash_next.lane_mixing_kernels.is_some() {
                    self.lane_mixing = flash_next.lane_mixing_kernels.take();
                }
                if flash_next.hc_decode_kernels.is_some() {
                    self.hc_decode = flash_next.hc_decode_kernels.take();
                }
                if flash_next.sparse_attention_kernels.is_some() {
                    self.sparse_attention = flash_next.sparse_attention_kernels.take();
                }
            }
            if model
                .base
                .optional_accelerators
                .fused_moe_decode_kernels
                .is_some()
            {
                self.fused_moe_decode = model
                    .base
                    .optional_accelerators
                    .fused_moe_decode_kernels
                    .take();
            }
        }
    }
}

/// Whole-model forward procedure for paired A/B TPS comparisons via
/// `mlx-performance-profiler`'s `compare_procedures`.
struct Qwen4WholeForwardProcedure<'shared> {
    procedure_name: String,
    model_cell: &'shared RefCell<Qwen3_5TextModel>,
    parked_kernels: &'shared RefCell<ParkedQwen4Kernels>,
    kernel_mode: Qwen4KernelMode,
    uses_drafted_verify: bool,
    token_ids: &'shared [u32],
    long_context: Option<&'shared SyntheticLongContextFixture>,
    decoder_state: Option<RequestDecoderStateStack>,
}

impl MeasuredProcedure for Qwen4WholeForwardProcedure<'_> {
    fn name(&self) -> &str {
        &self.procedure_name
    }

    fn prepare(&mut self) -> Result<(), String> {
        // Release the previous round's KV slabs before allocating the next
        // round's state so tight streamed memory limits never hold two full
        // long-context `astro_decoder_state_cache` copies simultaneously.
        self.decoder_state = None;
        let mut model = self.model_cell.borrow_mut();
        self.parked_kernels
            .borrow_mut()
            .apply_kernel_mode(&mut model, self.kernel_mode);
        self.decoder_state = Some(prepare_qwen4_decoder_state(
            &model,
            self.long_context,
            None,
        )?);
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        let model = self.model_cell.borrow();
        let decoder_state = self
            .decoder_state
            .as_mut()
            .ok_or_else(|| "decoder state not prepared".to_owned())?;
        let rope_offset = self.long_context.map_or(0, |long_context_fixture| {
            long_context_fixture.past_token_count as u32
        });
        let run_result = if self.uses_drafted_verify {
            let mut attribution = PerformanceAttribution::disabled();
            let verified = model
                .verify_drafted_rows(self.token_ids, rope_offset, decoder_state, &mut attribution)
                .map_err(|verify_error| verify_error.to_string())?;
            model
                .runtime()
                .evaluate_arrays(&[&verified.per_row_logits])
                .map_err(|eval_error| eval_error.to_string())
        } else {
            let logits = model
                .forward_chunk(self.token_ids, rope_offset, decoder_state)
                .map_err(|forward_error| forward_error.to_string())?;
            model
                .runtime()
                .evaluate_arrays(&[&logits])
                .map_err(|eval_error| eval_error.to_string())
        };
        self.decoder_state = None;
        run_result
    }
}

#[test]
#[serial]
#[ignore = "loads an installed Qwen 4 pack on the GPU; run via `cargo measure qwen4-profiling-baseline --configuration PATH`"]
fn should_audit_qwen4_custom_metal_kernels_and_long_context_rooflines() {
    let loaded = load_qwen4_profiling_model();
    print_kernel_coverage_audit(&loaded);
    let model = &loaded.model;
    let report_directory = report_directory();
    std::fs::create_dir_all(&report_directory).expect("report directory creates");

    let prefill_tokens = coding_fixture_token_ids(PREFILL_CHUNK_TOKENS);
    let prefill_lanes = evaluated_lane_inputs(model, &prefill_tokens);
    let decode_tokens = &prefill_tokens[..DECODE_SINGLE_ROW_TOKENS];
    let decode_lanes = evaluated_lane_inputs(model, decode_tokens);
    let verify_tokens = &prefill_tokens[..VERIFY_MULTI_ROW_TOKENS];
    let verify_lanes = evaluated_lane_inputs(model, verify_tokens);
    let sparse_context = SyntheticLongContextFixture::build(model, SPARSE_CONTEXT_TOKENS);

    let (linear_layer_index, full_layer_index) = representative_layer_indices(model);
    let single_layer_cases = [
        (
            linear_layer_index,
            (&prefill_lanes, prefill_tokens.as_slice()),
            None,
            "prefill-linear-causal-2048",
        ),
        (
            full_layer_index,
            (&prefill_lanes, prefill_tokens.as_slice()),
            None,
            "prefill-full-causal-2048",
        ),
        (
            full_layer_index,
            (&prefill_lanes, prefill_tokens.as_slice()),
            Some(&sparse_context),
            "prefill-full-sparse16k-2048",
        ),
        (
            linear_layer_index,
            (&decode_lanes, decode_tokens),
            Some(&sparse_context),
            "decode-linear-sparse16k-q1",
        ),
        (
            full_layer_index,
            (&decode_lanes, decode_tokens),
            Some(&sparse_context),
            "decode-full-sparse16k-q1",
        ),
        (
            full_layer_index,
            (&verify_lanes, verify_tokens),
            Some(&sparse_context),
            "verify-full-sparse16k-q3",
        ),
    ];
    for (layer_index, inputs, long_context, file_base) in single_layer_cases {
        profile_single_layer(
            model,
            layer_index,
            inputs,
            long_context,
            file_base,
            &report_directory,
        );
    }
}

#[test]
#[serial]
#[ignore = "loads an installed Qwen 4 pack on the GPU; run via `cargo measure qwen4-prefill-ab-tps --configuration PATH`"]
fn should_compare_qwen4_prefill_tps_baseline_vs_custom_kernels() {
    let loaded = load_qwen4_profiling_model();
    print_kernel_coverage_audit(&loaded);
    let prefill_tokens = coding_fixture_token_ids(PREFILL_CHUNK_TOKENS);
    let sparse_context = SyntheticLongContextFixture::build(&loaded.model, SPARSE_CONTEXT_TOKENS);
    let report_directory = report_directory();
    std::fs::create_dir_all(&report_directory).expect("report directory creates");

    let model_cell = RefCell::new(loaded.model);
    let parked_kernels = RefCell::new(ParkedQwen4Kernels::default());
    run_ab_tps_comparison(
        &model_cell,
        &parked_kernels,
        AbTpsScenario {
            label: "prefill-causal-2048",
            token_ids: &prefill_tokens,
            long_context: None,
            uses_drafted_verify: false,
        },
        &report_directory,
    );
    run_ab_tps_comparison(
        &model_cell,
        &parked_kernels,
        AbTpsScenario {
            label: "prefill-sparse16k-2048",
            token_ids: &prefill_tokens,
            long_context: Some(&sparse_context),
            uses_drafted_verify: false,
        },
        &report_directory,
    );
    // Direct paired A/B isolating scalar vs. M5 NAX sparse prefill SDPA and
    // sequential vs. chunkwise M5 NAX Gated DeltaNet with all other kernels identical.
    for (label, long_context, baseline_arm, candidate_arm) in [
        (
            "prefill-sparse16k-2048-scalar-vs-nax",
            Some(&sparse_context),
            (
                "A-scalar-sparse-sdpa",
                Qwen4KernelMode::CustomScalarSparsePrefill,
            ),
            (
                "B-nax-sparse-sdpa",
                Qwen4KernelMode::CustomNaxSparseSequentialGdn,
            ),
        ),
        (
            "prefill-causal-2048-gdn-seq-vs-chunkwise-nax",
            None,
            ("A-seq-gdn", Qwen4KernelMode::CustomNaxSparseSequentialGdn),
            ("B-chunkwise-nax-gdn", Qwen4KernelMode::CustomNaxAllPrefill),
        ),
        (
            "prefill-sparse16k-2048-gdn-seq-vs-chunkwise-nax",
            Some(&sparse_context),
            ("A-seq-gdn", Qwen4KernelMode::CustomNaxSparseSequentialGdn),
            (
                "B-chunkwise-nax-gdn",
                Qwen4KernelMode::CustomNaxWithoutIndexer,
            ),
        ),
        (
            "prefill-sparse16k-2048-indexer-f32-vs-nax",
            Some(&sparse_context),
            ("A-f32-indexer", Qwen4KernelMode::CustomNaxWithoutIndexer),
            ("B-nax-indexer", Qwen4KernelMode::CustomNaxAllPrefill),
        ),
    ] {
        run_ab_tps_comparison_with_modes(
            &model_cell,
            &parked_kernels,
            AbTpsScenario {
                label,
                token_ids: &prefill_tokens,
                long_context,
                uses_drafted_verify: false,
            },
            baseline_arm,
            candidate_arm,
            &report_directory,
        );
    }
}

#[test]
#[serial]
#[ignore = "loads an installed Qwen 4 pack on the GPU; run via `cargo measure qwen4-decode-ab-tps --configuration PATH`"]
fn should_compare_qwen4_decode_tps_baseline_vs_custom_kernels() {
    let loaded = load_qwen4_profiling_model();
    print_kernel_coverage_audit(&loaded);
    let coding_tokens = coding_fixture_token_ids(VERIFY_MULTI_ROW_TOKENS);
    let sparse_context = SyntheticLongContextFixture::build(&loaded.model, SPARSE_CONTEXT_TOKENS);
    let report_directory = report_directory();
    std::fs::create_dir_all(&report_directory).expect("report directory creates");

    let loaded_residency_is_streamed = loaded.residency_mode == Qwen4ResidencyMode::StreamedExperts;
    let model_cell = RefCell::new(loaded.model);
    let parked_kernels = RefCell::new(ParkedQwen4Kernels::default());
    run_ab_tps_comparison(
        &model_cell,
        &parked_kernels,
        AbTpsScenario {
            label: "decode-sparse16k-q1",
            token_ids: &coding_tokens[..DECODE_SINGLE_ROW_TOKENS],
            long_context: Some(&sparse_context),
            uses_drafted_verify: false,
        },
        &report_directory,
    );
    // On streamed models, reclaim `astro_expert_cache` tables before the 3-row
    // verify comparison so verify activations and boundary checkpoints fit
    // cleanly under the configured memory limit.
    if loaded_residency_is_streamed
        && let Some(astro_expert_cache) = model_cell.borrow().astro_expert_cache.as_ref()
    {
        astro_expert_cache.borrow_mut().set_capacity(0);
    }
    let _ = model_cell
        .borrow()
        .runtime()
        .synchronize_gpu_stream_and_clear_mlx_buffer_cache();
    run_ab_tps_comparison(
        &model_cell,
        &parked_kernels,
        AbTpsScenario {
            label: "verify-sparse16k-q3",
            token_ids: &coding_tokens[..VERIFY_MULTI_ROW_TOKENS],
            long_context: Some(&sparse_context),
            uses_drafted_verify: true,
        },
        &report_directory,
    );
}

fn profile_single_layer(
    model: &Qwen3_5TextModel,
    layer_index: usize,
    inputs: (&MlxArray, &[u32]),
    long_context: Option<&SyntheticLongContextFixture>,
    file_base: &str,
    report_directory: &Path,
) {
    let (lane_inputs, token_ids) = inputs;
    let past_tokens = long_context.map_or(0, |long_context_fixture| {
        long_context_fixture.past_token_count as usize
    });
    let declarations = qwen4_layer_work_declarations(&model.config, token_ids.len(), past_tokens);
    let mut layer_job = Qwen4LayerProfileJob {
        job_name: file_base.to_owned(),
        model,
        layer_index,
        lane_inputs,
        token_ids,
        long_context,
    };
    let summary = measure_job_with_work_declarations(
        &mut layer_job,
        ReportLocation {
            title: file_base,
            directory: report_directory,
            file_base,
        },
        &declarations,
    )
    .expect("profiler measures Qwen 4 single-layer job");
    println!(
        "[qwen4-baseline] job={file_base} layer={layer_index} tokens={} past={} wall_median_ms={:.3} gpu_ms={:.3} nodes={}",
        token_ids.len(),
        past_tokens,
        summary.job_wall_median_microseconds / 1_000.0,
        summary.gpu_execution_microseconds / 1_000.0,
        summary.executed_node_count,
    );
    print_top_roofline_nodes(
        &report_directory.join(format!("{file_base}.json")),
        file_base,
        TOP_ROOFLINE_NODE_COUNT,
    );
}

/// Paired A/B TPS measurement scenario inputs.
struct AbTpsScenario<'scenario> {
    label: &'scenario str,
    token_ids: &'scenario [u32],
    long_context: Option<&'scenario SyntheticLongContextFixture>,
    uses_drafted_verify: bool,
}

fn build_whole_forward_procedure<'shared>(
    procedure_name: String,
    model_cell: &'shared RefCell<Qwen3_5TextModel>,
    parked_kernels: &'shared RefCell<ParkedQwen4Kernels>,
    scenario: &AbTpsScenario<'shared>,
    kernel_mode: Qwen4KernelMode,
) -> Qwen4WholeForwardProcedure<'shared> {
    Qwen4WholeForwardProcedure {
        procedure_name,
        model_cell,
        parked_kernels,
        kernel_mode,
        uses_drafted_verify: scenario.uses_drafted_verify,
        token_ids: scenario.token_ids,
        long_context: scenario.long_context,
        decoder_state: None,
    }
}

fn run_ab_tps_comparison(
    model_cell: &RefCell<Qwen3_5TextModel>,
    parked_kernels: &RefCell<ParkedQwen4Kernels>,
    scenario: AbTpsScenario<'_>,
    report_directory: &Path,
) {
    run_ab_tps_comparison_with_modes(
        model_cell,
        parked_kernels,
        scenario,
        ("A-composed", Qwen4KernelMode::ComposedMlx),
        ("B-custom-metal", Qwen4KernelMode::CustomNaxAllPrefill),
        report_directory,
    );
}

fn run_ab_tps_comparison_with_modes(
    model_cell: &RefCell<Qwen3_5TextModel>,
    parked_kernels: &RefCell<ParkedQwen4Kernels>,
    scenario: AbTpsScenario<'_>,
    baseline_arm: (&str, Qwen4KernelMode),
    candidate_arm: (&str, Qwen4KernelMode),
    report_directory: &Path,
) {
    let mut baseline = build_whole_forward_procedure(
        format!("{}-{}", scenario.label, baseline_arm.0),
        model_cell,
        parked_kernels,
        &scenario,
        baseline_arm.1,
    );
    let mut candidate = build_whole_forward_procedure(
        format!("{}-{}", scenario.label, candidate_arm.0),
        model_cell,
        parked_kernels,
        &scenario,
        candidate_arm.1,
    );
    let comparison = compare_procedures(
        &mut baseline,
        &mut candidate,
        ReportLocation {
            title: scenario.label,
            directory: report_directory,
            file_base: &format!("ab-{}", scenario.label),
        },
    )
    .expect("profiler compares paired Qwen 4 whole-model procedures");
    print_ab_tps_summary(scenario.label, scenario.token_ids.len(), &comparison);
}

fn print_ab_tps_summary(
    scenario_label: &str,
    token_count: usize,
    comparison: &ProcedureComparison,
) {
    let baseline_ms = comparison.duration.baseline_median_microseconds / 1_000.0;
    let candidate_ms = comparison.duration.candidate_median_microseconds / 1_000.0;
    let baseline_tps =
        (token_count as f64) / (comparison.duration.baseline_median_microseconds / 1_000_000.0);
    let candidate_tps =
        (token_count as f64) / (comparison.duration.candidate_median_microseconds / 1_000_000.0);
    let tps_gain_pct = 100.0 * (candidate_tps - baseline_tps) / baseline_tps;
    println!(
        "[qwen4-ab-tps] scenario={scenario_label} tokens={token_count} A_ms={baseline_ms:.2} B_ms={candidate_ms:.2} A_tps={baseline_tps:.2} B_tps={candidate_tps:.2} tps_delta={tps_gain_pct:+.1}% verdict={:?} rounds={}/{} A_gpu_busy_ms={:.2} B_gpu_busy_ms={:.2} A_gpu_idle_ms={:.2} B_gpu_idle_ms={:.2} A_waits={:.0} B_waits={:.0} A_launches={} B_launches={}",
        comparison.duration.verdict,
        comparison.duration.rounds_candidate_faster,
        comparison.duration.round_count,
        comparison.gpu_busy.baseline_median_microseconds / 1_000.0,
        comparison.gpu_busy.candidate_median_microseconds / 1_000.0,
        comparison.gpu_idle.baseline_median_microseconds / 1_000.0,
        comparison.gpu_idle.candidate_median_microseconds / 1_000.0,
        comparison.baseline.median_blocking_wait_count,
        comparison.candidate.median_blocking_wait_count,
        comparison.baseline.kernel_launch_count,
        comparison.candidate.kernel_launch_count,
    );
}

fn representative_layer_indices(model: &Qwen3_5TextModel) -> (usize, usize) {
    let full_layer_index = model
        .config
        .full_attention_decoder_layer_indexes()
        .into_iter()
        .next()
        .expect("Qwen 4 model has at least one full-attention layer");
    // Choose a linear-attention layer after Layer 1 (the n-gram layer) so the
    // baseline separates ordinary GDN layers from Layer 1's n-gram reads.
    let linear_layer_index = (0..model.config.layer_count() as usize)
        .find(|&layer_index| {
            layer_index >= 2 && !model.config.decoder_layer_is_full_attention(layer_index)
        })
        .unwrap_or(0);
    (linear_layer_index, full_layer_index)
}

fn report_directory() -> PathBuf {
    profiler_report_directory(REPORT_SUBDIRECTORY)
}
