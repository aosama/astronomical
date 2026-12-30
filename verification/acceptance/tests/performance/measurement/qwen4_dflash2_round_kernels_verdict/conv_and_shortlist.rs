//! Paired 12-round verdicts for `#3645` Option 4 (fused Stage-1 grouped
//! dynamic conv + residual add + post-sublayer RMSNorm) and Option 2 (direct
//! zero-concat shortlist top-K + single-pass dynamic-ring merge).

use std::path::{Path, PathBuf};

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_primitives::gpu_token_sampling::{
    shortlist_logits_top_k_with_dynamic_merge, vocabulary_top_k_with_values,
};
use model_primitives::grouped_dynamic_convolution::{
    DFlashConvResidualRmsNormInputs, GroupedDynamicConvolutionInputs,
    GroupedDynamicConvolutionKernel, dflash_conv_residual_rms_norm, grouped_dynamic_convolution,
};
use model_serving::row_batched_matmul::{
    RegisterOrderedWeight, RowBatchedMatmulKernels, register_ordered_matmul,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::super::grouped_dynamic_convolution_verdict::random_bf16;
use super::super::k_row_verify_cost::initialize_runtime;
use super::super::verdict_text::metric_text;

const REPORT_SUBDIRECTORY: &str = "qwen4-dflash2-round-kernels-verdict";
const DRAFTER_SUBLAYER_COUNT: usize = 10;
const DRAFTER_BLOCK_ROWS: i32 = 16;
const KERNEL_SIZE: i32 = 2;
const GROUP_SIZE: i32 = 16;
const RMS_EPSILON: f32 = 1e-6;
const PROPOSAL_ROWS: i32 = 15;
const SHORTLIST_TOP_K: i32 = 16;
const QWEN4_HIDDEN_WIDTH: i32 = 2_048;
const DYNAMIC_RING_CAPACITY: i32 = 1_024;
const DYNAMIC_ACTIVE_COUNT: i32 = 512;

pub(super) fn prepare_report_directory() -> PathBuf {
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory builds");
    report_directory
}

// ---------------------------------------------------------------------------
// Option 4: Fused Stage-1 conv + residual + RMSNorm (5 layers x 2 sublayers)
// ---------------------------------------------------------------------------

struct SublayerExitFixture {
    rows: MlxArray,
    predicted_kernels: MlxArray,
    base_kernel: MlxArray,
    residual: MlxArray,
    norm_weight: MlxArray,
}

struct DrafterExitPass<'fixture> {
    name: &'static str,
    use_fused: bool,
    runtime: &'fixture MlxRuntime,
    kernel: &'fixture GroupedDynamicConvolutionKernel,
    rms_epsilon: &'fixture MlxArray,
    exits: &'fixture [SublayerExitFixture],
}

impl MeasuredJob for DrafterExitPass<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.exits.len() * 2 - 1);
        let last_index = self.exits.len() - 1;
        for (exit_index, exit) in self.exits.iter().enumerate() {
            let is_final = exit_index == last_index;
            if self.use_fused {
                let fused = dflash_conv_residual_rms_norm(
                    self.runtime,
                    self.kernel,
                    &DFlashConvResidualRmsNormInputs {
                        rows: &exit.rows,
                        predicted_kernels: &exit.predicted_kernels,
                        base_kernel: &exit.base_kernel,
                        residual: &exit.residual,
                        norm_weight: &exit.norm_weight,
                        rms_epsilon: self.rms_epsilon,
                        kernel_size: KERNEL_SIZE,
                        group_size: GROUP_SIZE,
                        emit_residual: !is_final,
                        skip_anchor_row: is_final,
                    },
                )
                .map_err(|err| err.to_string())?;
                if let Some(res) = fused.residual_out {
                    outputs.push(res);
                }
                outputs.push(fused.normalized_out);
            } else {
                append_unfused_exit_outputs(
                    self.runtime,
                    self.kernel,
                    exit,
                    is_final,
                    &mut outputs,
                )?;
            }
        }
        Ok(outputs)
    }
}

fn append_unfused_exit_outputs(
    runtime: &MlxRuntime,
    kernel: &GroupedDynamicConvolutionKernel,
    exit: &SublayerExitFixture,
    is_final: bool,
    outputs: &mut Vec<MlxArray>,
) -> Result<(), String> {
    let convolved = grouped_dynamic_convolution(
        runtime,
        kernel,
        &GroupedDynamicConvolutionInputs {
            rows: &exit.rows,
            predicted_kernels: &exit.predicted_kernels,
            base_kernel: &exit.base_kernel,
            stage: 1,
            kernel_size: KERNEL_SIZE,
            group_size: GROUP_SIZE,
        },
    )
    .map_err(|err| err.to_string())?;
    let after = runtime
        .add(&exit.residual, &convolved)
        .map_err(|err| err.to_string())?;
    let normalized = runtime
        .rms_norm(&after, &exit.norm_weight, RMS_EPSILON)
        .map_err(|err| err.to_string())?;
    if is_final {
        let shape = normalized.shape();
        let sliced = runtime
            .slice(
                &normalized,
                &[0, 1, 0],
                &[1, shape[1], shape[2]],
                &[1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        outputs.push(sliced);
    } else {
        outputs.push(after);
        outputs.push(normalized);
    }
    Ok(())
}

fn build_sublayer_exit_fixtures(
    runtime: &MlxRuntime,
    shape_index: u64,
    channel_count: i32,
) -> Vec<SublayerExitFixture> {
    let predicted_width = 2 * KERNEL_SIZE * (channel_count / GROUP_SIZE);
    let mut fixtures = Vec::with_capacity(DRAFTER_SUBLAYER_COUNT);
    for exit_index in 0..DRAFTER_SUBLAYER_COUNT {
        let seed_base = 3_645 + shape_index * 1_000 + exit_index as u64 * 5;
        let rows = random_bf16(
            runtime,
            &[1, DRAFTER_BLOCK_ROWS, channel_count],
            1.0,
            seed_base,
        );
        let predicted_kernels = random_bf16(
            runtime,
            &[1, DRAFTER_BLOCK_ROWS, predicted_width],
            0.25,
            seed_base + 1,
        );
        let base_kernel = random_bf16(
            runtime,
            &[2, KERNEL_SIZE, channel_count],
            0.5,
            seed_base + 2,
        );
        let residual = random_bf16(
            runtime,
            &[1, DRAFTER_BLOCK_ROWS, channel_count],
            1.0,
            seed_base + 3,
        );
        let norm_weight = random_bf16(runtime, &[channel_count], 0.25, seed_base + 4);
        runtime
            .evaluate_arrays(&[
                &rows,
                &predicted_kernels,
                &base_kernel,
                &residual,
                &norm_weight,
            ])
            .expect("exit fixture evaluates");
        fixtures.push(SublayerExitFixture {
            rows,
            predicted_kernels,
            base_kernel,
            residual,
            norm_weight,
        });
    }
    fixtures
}

#[test]
#[ignore = "GPU profiler verdict; run via cargo measure qwen4-dflash2-round-kernels-verdict"]
#[serial]
fn should_give_verdict_on_qwen4_dflash2_fused_conv_residual_rms_norm() {
    let runtime = initialize_runtime();
    let kernel = GroupedDynamicConvolutionKernel::declare().expect("kernel declares");
    let rms_epsilon = runtime
        .array_from_f32(&[RMS_EPSILON], &[1])
        .expect("epsilon array");
    runtime.evaluate_arrays(&[&rms_epsilon]).expect("eval eps");
    let report_directory = prepare_report_directory();

    for (shape_index, (label, channel_count)) in [
        ("opt4_qwen4_h2048_l16", QWEN4_HIDDEN_WIDTH),
        ("opt4_dense27b_h5120_l16", 5_120),
    ]
    .into_iter()
    .enumerate()
    {
        let exits = build_sublayer_exit_fixtures(&runtime, shape_index as u64, channel_count);
        let make_pass = |name, use_fused| DrafterExitPass {
            name,
            use_fused,
            runtime: &runtime,
            kernel: &kernel,
            rms_epsilon: &rms_epsilon,
            exits: &exits,
        };
        let mut baseline = make_pass("unfused_conv_add_norm", false);
        let mut candidate = make_pass("fused_conv_residual_rmsnorm", true);
        let comparison = compare_jobs(
            &mut baseline,
            &mut candidate,
            ReportLocation {
                title: "DFlash2 Stage-1 conv + residual + RMSNorm (#3645 Option 4)",
                directory: &report_directory,
                file_base: label,
            },
        )
        .expect("Option 4 comparison succeeds");
        eprintln!(
            "[qwen4-dflash2-verdict] {label} nodes={}->{} | job {} | GPU {} | max_abs_diff={:.2e}",
            comparison.baseline.executed_node_count,
            comparison.candidate.executed_node_count,
            metric_text(&comparison.job_wall, "fused"),
            metric_text(&comparison.gpu_span, "fused"),
            comparison.largest_output_difference,
        );
    }
}

// ---------------------------------------------------------------------------
// Option 2: Direct zero-concat shortlist top-K + single-pass dynamic-ring merge
// ---------------------------------------------------------------------------

struct DraftHeadFixture {
    weights: Vec<RegisterOrderedWeight>,
    static_token_ids: Option<MlxArray>,
    padded_active_token_ids: Option<MlxArray>,
    dynamic_token_ids: Option<MlxArray>,
    dynamic_rows_transposed: Option<MlxArray>,
}

#[derive(Clone, Copy)]
enum DraftHeadStrategy {
    UnfusedBaseline,
    DirectZeroConcatMerge,
}

struct DraftHeadPass<'fixture> {
    name: &'static str,
    strategy: DraftHeadStrategy,
    runtime: &'fixture MlxRuntime,
    kernels: &'fixture RowBatchedMatmulKernels,
    hidden_rows: &'fixture MlxArray,
    fixture: &'fixture DraftHeadFixture,
}

impl MeasuredJob for DraftHeadPass<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.fixture.weights.len() * 2);
        for weight in &self.fixture.weights {
            let (ids, vals) = match self.strategy {
                DraftHeadStrategy::DirectZeroConcatMerge => run_direct_zero_concat_head_top_k(
                    self.runtime,
                    self.kernels,
                    self.hidden_rows,
                    weight,
                    self.fixture,
                )?,
                DraftHeadStrategy::UnfusedBaseline => run_unfused_draft_head_top_k(
                    self.runtime,
                    self.kernels,
                    self.hidden_rows,
                    weight,
                    self.fixture,
                )?,
            };
            outputs.push(ids);
            outputs.push(vals);
        }
        Ok(outputs)
    }
}

fn run_direct_zero_concat_head_top_k(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    hidden_rows: &MlxArray,
    weight: &RegisterOrderedWeight,
    fixture: &DraftHeadFixture,
) -> Result<(MlxArray, MlxArray), String> {
    let static_logits = register_ordered_matmul(runtime, kernels, hidden_rows, weight)
        .map_err(|e| e.to_string())?;
    let static_ids = fixture
        .static_token_ids
        .as_ref()
        .ok_or("shortlist verdict expects static_token_ids")?;
    let dynamic_logits = match fixture.dynamic_rows_transposed.as_ref() {
        Some(dyn_t) => Some(
            runtime
                .matmul(hidden_rows, dyn_t)
                .map_err(|e| e.to_string())?,
        ),
        None => None,
    };
    let dynamic_pair = match (dynamic_logits.as_ref(), fixture.dynamic_token_ids.as_ref()) {
        (Some(logits), Some(ids)) => Some((logits, ids)),
        _ => None,
    };
    shortlist_logits_top_k_with_dynamic_merge(
        runtime,
        &static_logits,
        static_ids,
        dynamic_pair,
        SHORTLIST_TOP_K,
    )
    .map_err(|e| e.to_string())
}

fn run_unfused_draft_head_top_k(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    hidden_rows: &MlxArray,
    weight: &RegisterOrderedWeight,
    fixture: &DraftHeadFixture,
) -> Result<(MlxArray, MlxArray), String> {
    let static_logits = register_ordered_matmul(runtime, kernels, hidden_rows, weight)
        .map_err(|e| e.to_string())?;
    let combined = combine_padded_shortlist_logits(
        runtime,
        hidden_rows,
        &static_logits,
        fixture.dynamic_rows_transposed.as_ref(),
    )?;
    let (local_ids, values) = vocabulary_top_k_with_values(runtime, &combined, SHORTLIST_TOP_K)
        .map_err(|e| e.to_string())?;
    let global_ids = resolve_shortlist_global_ids(
        runtime,
        &local_ids,
        fixture.padded_active_token_ids.as_ref(),
    )?;
    let flat_values = runtime
        .reshape(&values, &[PROPOSAL_ROWS, SHORTLIST_TOP_K])
        .map_err(|e| e.to_string())?;
    Ok((global_ids, flat_values))
}

fn combine_padded_shortlist_logits(
    runtime: &MlxRuntime,
    hidden_rows: &MlxArray,
    static_logits: &MlxArray,
    dynamic_rows_transposed: Option<&MlxArray>,
) -> Result<MlxArray, String> {
    let Some(dyn_t) = dynamic_rows_transposed else {
        return static_logits.retain().map_err(|e| e.to_string());
    };
    let dyn_logits = runtime
        .matmul(hidden_rows, dyn_t)
        .map_err(|e| e.to_string())?;
    let neg_inf_f32 = runtime
        .array_from_f32(&[f32::NEG_INFINITY], &[])
        .map_err(|e| e.to_string())?;
    let neg_inf = runtime
        .astype(&neg_inf_f32, static_logits.dtype())
        .map_err(|e| e.to_string())?;
    let pad = runtime
        .broadcast_to(
            &neg_inf,
            &[
                1,
                PROPOSAL_ROWS,
                DYNAMIC_RING_CAPACITY - DYNAMIC_ACTIVE_COUNT,
            ],
        )
        .map_err(|e| e.to_string())?;
    runtime
        .concatenate_axis(&[static_logits, &dyn_logits, &pad], -1)
        .map_err(|e| e.to_string())
}

fn resolve_shortlist_global_ids(
    runtime: &MlxRuntime,
    local_ids: &MlxArray,
    padded_active_token_ids: Option<&MlxArray>,
) -> Result<MlxArray, String> {
    let Some(active_map) = padded_active_token_ids else {
        return runtime
            .reshape(local_ids, &[PROPOSAL_ROWS, SHORTLIST_TOP_K])
            .map_err(|e| e.to_string());
    };
    let flat = runtime
        .reshape(local_ids, &[PROPOSAL_ROWS * SHORTLIST_TOP_K])
        .map_err(|e| e.to_string())?;
    let taken = runtime
        .take_axis(active_map, &flat, 0)
        .map_err(|e| e.to_string())?;
    runtime
        .reshape(&taken, &[PROPOSAL_ROWS, SHORTLIST_TOP_K])
        .map_err(|e| e.to_string())
}

fn build_draft_head_fixture(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    vocabulary_width: i32,
    head_copies: usize,
    with_dynamic_ring: bool,
    seed: u64,
) -> DraftHeadFixture {
    let mut weights = Vec::with_capacity(head_copies);
    for copy_index in 0..head_copies {
        let key = runtime
            .random_key(seed + copy_index as u64 * 17)
            .expect("key");
        let raw = runtime
            .random_normal(
                &[vocabulary_width, QWEN4_HIDDEN_WIDTH],
                MlxDtype::BFloat16,
                0.0,
                0.05,
                &key,
            )
            .expect("raw weight");
        let (packed, scales, biases) = runtime.quantize_affine(&raw, 64, 4).expect("quantize");
        let ro = RegisterOrderedWeight::convert(runtime, kernels, &packed, &scales, &biases)
            .expect("convert register order");
        runtime
            .evaluate_arrays(&[&ro.codes, &ro.scale_bias_words])
            .expect("eval ro");
        weights.push(ro);
    }
    if !with_dynamic_ring {
        return DraftHeadFixture {
            weights,
            static_token_ids: None,
            padded_active_token_ids: None,
            dynamic_token_ids: None,
            dynamic_rows_transposed: None,
        };
    }
    let static_ids_vec: Vec<u32> = (0..vocabulary_width as u32).map(|i| i * 2).collect();
    let dyn_ids_vec: Vec<u32> = (0..DYNAMIC_ACTIVE_COUNT as u32)
        .map(|i| 200_000 + i * 3)
        .collect();
    let mut padded_active = static_ids_vec.clone();
    padded_active.extend_from_slice(&dyn_ids_vec);
    padded_active.resize(
        vocabulary_width as usize + DYNAMIC_RING_CAPACITY as usize,
        0,
    );

    let static_token_ids = runtime
        .array_from_u32(&static_ids_vec, &[vocabulary_width])
        .expect("static ids");
    let padded_active_token_ids = runtime
        .array_from_u32(&padded_active, &[padded_active.len() as i32])
        .expect("padded ids");
    let dynamic_token_ids = runtime
        .array_from_u32(&dyn_ids_vec, &[DYNAMIC_ACTIVE_COUNT])
        .expect("dyn ids");
    let dynamic_rows_transposed = random_bf16(
        runtime,
        &[QWEN4_HIDDEN_WIDTH, DYNAMIC_ACTIVE_COUNT],
        0.05,
        seed + 999,
    );
    runtime
        .evaluate_arrays(&[
            &static_token_ids,
            &padded_active_token_ids,
            &dynamic_token_ids,
            &dynamic_rows_transposed,
        ])
        .expect("eval shortlist maps");
    DraftHeadFixture {
        weights,
        static_token_ids: Some(static_token_ids),
        padded_active_token_ids: Some(padded_active_token_ids),
        dynamic_token_ids: Some(dynamic_token_ids),
        dynamic_rows_transposed: Some(dynamic_rows_transposed),
    }
}

#[test]
#[ignore = "GPU profiler verdict; run via cargo measure qwen4-dflash2-round-kernels-verdict"]
#[serial]
fn should_give_verdict_on_qwen4_dflash2_shortlist_dynamic_merge() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("matmul kernels");
    let hidden_rows = random_bf16(
        &runtime,
        &[1, PROPOSAL_ROWS, QWEN4_HIDDEN_WIDTH],
        1.0,
        42_001,
    );
    runtime
        .evaluate_arrays(&[&hidden_rows])
        .expect("eval hidden");
    let report_directory = prepare_report_directory();

    // 3 copies of 37,504 (~130 MB) defeat GPU L2/SLC; 98,304 (~113 MB)
    // already exceeds GPU L2/SLC on its own.
    let cases = [
        ("opt2_shortlist_37504x3_dyn512", 37_504, 3, true, 10_000_u64),
        ("opt2_shortlist_98304_dyn512", 98_304, 1, true, 20_000_u64),
    ];
    for (label, width, copies, with_dyn, seed) in cases {
        let fixture = build_draft_head_fixture(&runtime, &kernels, width, copies, with_dyn, seed);
        let make_pass = |name, strategy| DraftHeadPass {
            name,
            strategy,
            runtime: &runtime,
            kernels: &kernels,
            hidden_rows: &hidden_rows,
            fixture: &fixture,
        };
        let mut baseline = make_pass("unfused_head_and_topk", DraftHeadStrategy::UnfusedBaseline);
        let mut direct = make_pass(
            "direct_zero_concat_merge",
            DraftHeadStrategy::DirectZeroConcatMerge,
        );
        let comparison = compare_jobs(
            &mut baseline,
            &mut direct,
            ReportLocation {
                title: "Draft shortlist: direct zero-concat merge vs padded concat (#3645 Option 2)",
                directory: &report_directory,
                file_base: label,
            },
        )
        .expect("Option 2 comparison succeeds");
        assert_eq!(
            comparison.largest_output_difference, 0.0,
            "{label}: direct zero-concat shortlist merge must be bit-identical to padded concat"
        );
        eprintln!(
            "[qwen4-dflash2-verdict] {label} (copies={copies}) nodes={}->{} | job {} | GPU {} | per_call_gpu={:.2}->{:.2} ms | max_diff={:.2e}",
            comparison.baseline.executed_node_count,
            comparison.candidate.executed_node_count,
            metric_text(&comparison.job_wall, "direct"),
            metric_text(&comparison.gpu_span, "direct"),
            (comparison.gpu_span.baseline_median_microseconds / 1_000.0) / copies as f64,
            (comparison.gpu_span.candidate_median_microseconds / 1_000.0) / copies as f64,
            comparison.largest_output_difference,
        );
    }
}
