//! Races the fused draft-tree GDN prework kernel
//! (`astro_family_qwen35_gated_delta_tree_prework`) against the composed
//! `tree_convolution` + `normalized_heads_from_convolution` path across full
//! model linear-attention layer counts (36L Ornith 122B, 48L Dense 27B, 30L
//! 35B-A3B / Qwen 4 35B) at 4, 8, and 16 rows in a single process via
//! `mlx-performance-profiler`'s `compare_jobs` (issues #2654, #2962).
//!
//! Run with `cargo measure tree-gdn-prework-verdict`. No model required.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype, MlxMetalKernel};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_serving::{
    GdnTreePreworkInputs, qwen3_5_gdn_tree_prework, qwen3_5_gdn_tree_prework_kernel,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::ornith_122b_prefill_ceiling::drawn_rows;
use super::verdict_text::metric_text;

const HEAD_DIMENSION: i32 = 128;
const CONVOLUTION_WINDOW: i32 = 4;
const KEPT_STATE_ROWS: i32 = CONVOLUTION_WINDOW - 1;
const RMS_NORM_EPSILON: f32 = 1e-6;
const REPORT_SUBDIRECTORY: &str = "tree-gdn-prework-verdict";

#[derive(Clone, Copy)]
struct ModelLinearAttentionGeometry {
    label: &'static str,
    layer_count: usize,
    key_head_count: i32,
    value_head_count: i32,
    row_counts: &'static [i32],
}

impl ModelLinearAttentionGeometry {
    const fn key_dimension(self) -> i32 {
        self.key_head_count * HEAD_DIMENSION
    }

    const fn convolution_dimension(self) -> i32 {
        2 * self.key_dimension() + self.value_head_count * HEAD_DIMENSION
    }
}

const TARGET_GEOMETRIES: [ModelLinearAttentionGeometry; 3] = [
    ModelLinearAttentionGeometry {
        label: "ornith-122b-36L",
        layer_count: 36,
        key_head_count: 16,
        value_head_count: 64,
        row_counts: &[4, 8],
    },
    ModelLinearAttentionGeometry {
        label: "dense-27b-48L",
        layer_count: 48,
        key_head_count: 16,
        value_head_count: 48,
        row_counts: &[8, 16],
    },
    ModelLinearAttentionGeometry {
        label: "moe-35b-30L",
        layer_count: 30,
        key_head_count: 16,
        value_head_count: 32,
        row_counts: &[4],
    },
];

struct SyntheticLayerPreworkInputs {
    mixed_queries_keys_values: MlxArray,
    convolution_state: MlxArray,
    convolution_weight: MlxArray,
}

struct SharedPreworkScales {
    query_scale_weight: MlxArray,
    key_scale_weight: MlxArray,
    query_scale_scalar: MlxArray,
    key_scale_scalar: MlxArray,
}

struct TreePreworkRaceJob<'job> {
    name: String,
    use_fused_kernel: bool,
    runtime: &'job MlxRuntime,
    compiled_graphs: &'job MlxCompiledElementwiseGraphs,
    tree_kernel: &'job MlxMetalKernel,
    geometry: ModelLinearAttentionGeometry,
    row_count: i32,
    convolution_windows: &'job MlxArray,
    scales: &'job SharedPreworkScales,
    layers: &'job [SyntheticLayerPreworkInputs],
}

impl TreePreworkRaceJob<'_> {
    fn run_layer(&self, layer: &SyntheticLayerPreworkInputs) -> Result<[MlxArray; 3], String> {
        if self.use_fused_kernel {
            let fused = qwen3_5_gdn_tree_prework(
                self.runtime,
                self.tree_kernel,
                &GdnTreePreworkInputs {
                    key_head_count: self.geometry.key_head_count,
                    value_head_count: self.geometry.value_head_count,
                    head_dimension: HEAD_DIMENSION,
                    mixed_queries_keys_values: &layer.mixed_queries_keys_values,
                    convolution_state: &layer.convolution_state,
                    convolution_weight: &layer.convolution_weight,
                    convolution_windows: self.convolution_windows,
                    query_scale: &self.scales.query_scale_scalar,
                    key_scale: &self.scales.key_scale_scalar,
                },
            )
            .map_err(|error| error.to_string())?;
            Ok([fused.queries, fused.keys, fused.values])
        } else {
            let (queries, keys, values) = composed_tree_qkv_prework(
                self.runtime,
                self.compiled_graphs,
                self.geometry,
                self.row_count,
                self.convolution_windows,
                self.scales,
                layer,
            )?;
            Ok([queries, keys, values])
        }
    }
}

impl MeasuredJob for TreePreworkRaceJob<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        self.layers.iter().try_fold(
            Vec::with_capacity(self.layers.len() * 3),
            |mut outputs, layer| {
                outputs.extend(self.run_layer(layer)?);
                Ok(outputs)
            },
        )
    }
}

fn composed_tree_qkv_prework(
    runtime: &MlxRuntime,
    compiled_graphs: &MlxCompiledElementwiseGraphs,
    geometry: ModelLinearAttentionGeometry,
    row_count: i32,
    convolution_windows: &MlxArray,
    scales: &SharedPreworkScales,
    layer: &SyntheticLayerPreworkInputs,
) -> Result<(MlxArray, MlxArray, MlxArray), String> {
    let channel_count = geometry.convolution_dimension();
    let key_dimension = geometry.key_dimension();
    let sources = runtime
        .concatenate_axis(
            &[&layer.convolution_state, &layer.mixed_queries_keys_values],
            1,
        )
        .map_err(|error| error.to_string())?;
    let gathered = runtime
        .take_axis(&sources, convolution_windows, 1)
        .map_err(|error| error.to_string())?;
    let windows = runtime
        .reshape(&gathered, &[row_count, CONVOLUTION_WINDOW, channel_count])
        .map_err(|error| error.to_string())?;
    let convolved = runtime
        .conv1d(&windows, &layer.convolution_weight, 1, 0, 1, channel_count)
        .map_err(|error| error.to_string())?;
    let convolved_rows = runtime
        .reshape(&convolved, &[1, row_count, channel_count])
        .map_err(|error| error.to_string())?;
    let activated = runtime
        .apply_compiled_silu(compiled_graphs, &convolved_rows)
        .map_err(|error| error.to_string())?;
    let queries = slice_and_reshape_heads(
        runtime,
        &activated,
        0,
        key_dimension,
        row_count,
        geometry.key_head_count,
    )?;
    let keys = slice_and_reshape_heads(
        runtime,
        &activated,
        key_dimension,
        key_dimension * 2,
        row_count,
        geometry.key_head_count,
    )?;
    let values = slice_and_reshape_heads(
        runtime,
        &activated,
        key_dimension * 2,
        channel_count,
        row_count,
        geometry.value_head_count,
    )?;
    let normalized_queries = runtime
        .rms_norm(&queries, &scales.query_scale_weight, RMS_NORM_EPSILON)
        .map_err(|error| error.to_string())?;
    let normalized_keys = runtime
        .rms_norm(&keys, &scales.key_scale_weight, RMS_NORM_EPSILON)
        .map_err(|error| error.to_string())?;
    Ok((normalized_queries, normalized_keys, values))
}

fn slice_and_reshape_heads(
    runtime: &MlxRuntime,
    activated: &MlxArray,
    channel_start: i32,
    channel_stop: i32,
    row_count: i32,
    head_count: i32,
) -> Result<MlxArray, String> {
    let head_slice = runtime
        .slice(
            activated,
            &[0, 0, channel_start],
            &[1, row_count, channel_stop],
            &[1, 1, 1],
        )
        .map_err(|error| error.to_string())?;
    runtime
        .reshape(&head_slice, &[1, row_count, head_count, HEAD_DIMENSION])
        .map_err(|error| error.to_string())
}

#[test]
#[ignore = "races fused vs composed tree GDN prework on the GPU; run through cargo measure tree-gdn-prework-verdict"]
#[serial]
fn should_give_verdict_for_fused_tree_gdn_prework() {
    let runtime = initialize_runtime();
    let compiled_graphs =
        MlxCompiledElementwiseGraphs::new().expect("compiled elementwise graphs initialize");
    let tree_kernel =
        qwen3_5_gdn_tree_prework_kernel(RMS_NORM_EPSILON).expect("tree prework kernel declares");
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory builds");
    let scales = SharedPreworkScales {
        query_scale_weight: evaluated_bf16(
            &runtime,
            &[(HEAD_DIMENSION as f32).recip(); HEAD_DIMENSION as usize],
            &[HEAD_DIMENSION],
        ),
        key_scale_weight: evaluated_bf16(
            &runtime,
            &[(HEAD_DIMENSION as f32).sqrt().recip(); HEAD_DIMENSION as usize],
            &[HEAD_DIMENSION],
        ),
        query_scale_scalar: evaluated_bf16(&runtime, &[(HEAD_DIMENSION as f32).recip()], &[]),
        key_scale_scalar: evaluated_bf16(&runtime, &[(HEAD_DIMENSION as f32).sqrt().recip()], &[]),
    };

    for geometry in TARGET_GEOMETRIES {
        for &row_count in geometry.row_counts {
            race_geometry_row_count(
                &runtime,
                &compiled_graphs,
                &tree_kernel,
                &scales,
                geometry,
                row_count,
                &report_directory,
            );
        }
    }
}

fn race_geometry_row_count(
    runtime: &MlxRuntime,
    compiled_graphs: &MlxCompiledElementwiseGraphs,
    tree_kernel: &MlxMetalKernel,
    scales: &SharedPreworkScales,
    geometry: ModelLinearAttentionGeometry,
    row_count: i32,
    report_directory: &Path,
) {
    let convolution_windows = branching_convolution_windows(runtime, row_count);
    let layers = build_layers(runtime, geometry, row_count);
    let make_job = |use_fused_kernel: bool| TreePreworkRaceJob {
        name: format!(
            "{}-{}-{}rows",
            if use_fused_kernel {
                "fused"
            } else {
                "composed"
            },
            geometry.label,
            row_count,
        ),
        use_fused_kernel,
        runtime,
        compiled_graphs,
        tree_kernel,
        geometry,
        row_count,
        convolution_windows: &convolution_windows,
        scales,
        layers: &layers,
    };
    let mut baseline = make_job(false);
    let mut candidate = make_job(true);
    assert_first_layer_bitwise_equal(runtime, &mut baseline, &mut candidate);

    let file_base = format!("race-{}-{}rows", geometry.label, row_count);
    let comparison = compare_jobs(
        &mut baseline,
        &mut candidate,
        ReportLocation {
            title: "Fused vs composed draft-tree GDN prework",
            directory: report_directory,
            file_base: &file_base,
        },
    )
    .expect("profiler races fused vs composed tree prework");
    let baseline_summary = &comparison.baseline;
    let candidate_summary = &comparison.candidate;
    eprintln!(
        "[tree-gdn-prework-verdict] shape={} rows={} nodes={}->{} | wall: {} | gpu: {}",
        geometry.label,
        row_count,
        baseline_summary.executed_node_count,
        candidate_summary.executed_node_count,
        metric_text(&comparison.job_wall, "fused"),
        metric_text(&comparison.gpu_span, "fused"),
    );
}

fn assert_first_layer_bitwise_equal(
    runtime: &MlxRuntime,
    baseline: &mut TreePreworkRaceJob<'_>,
    candidate: &mut TreePreworkRaceJob<'_>,
) {
    let baseline_outputs = baseline.fresh_outputs().expect("baseline outputs");
    let candidate_outputs = candidate.fresh_outputs().expect("candidate outputs");
    for output_index in 0..3 {
        let baseline_values = runtime
            .astype(&baseline_outputs[output_index], MlxDtype::Float32)
            .expect("cast baseline")
            .to_vec_f32()
            .expect("read baseline");
        let fused_values = runtime
            .astype(&candidate_outputs[output_index], MlxDtype::Float32)
            .expect("cast candidate")
            .to_vec_f32()
            .expect("read candidate");
        assert_eq!(
            baseline_values.len(),
            fused_values.len(),
            "output {output_index} length mismatch"
        );
        for (element_index, (baseline_value, fused_value)) in
            baseline_values.iter().zip(fused_values.iter()).enumerate()
        {
            assert_eq!(
                baseline_value.to_bits(),
                fused_value.to_bits(),
                "output {output_index} differs at element {element_index}: baseline={:#x} fused={:#x}",
                baseline_value.to_bits(),
                fused_value.to_bits(),
            );
        }
    }
}

fn branching_convolution_windows(runtime: &MlxRuntime, row_count: i32) -> MlxArray {
    let mut windows = Vec::with_capacity((row_count * CONVOLUTION_WINDOW) as usize);
    for row in 0..row_count {
        let mut chain = Vec::new();
        let mut cursor = row;
        loop {
            chain.push(cursor);
            if cursor == 0 {
                break;
            }
            cursor = (cursor - 1) / 2;
        }
        chain.reverse();
        let kept_from_state = CONVOLUTION_WINDOW.saturating_sub(chain.len() as i32);
        for state_offset in 0..kept_from_state {
            windows.push(KEPT_STATE_ROWS - kept_from_state + state_offset);
        }
        let chain_start = chain.len().saturating_sub(CONVOLUTION_WINDOW as usize);
        for &node in &chain[chain_start..] {
            windows.push(KEPT_STATE_ROWS + node);
        }
    }
    let uploaded = runtime
        .array_from_i32(&windows, &[windows.len() as i32])
        .expect("convolution windows upload");
    runtime
        .evaluate_arrays(&[&uploaded])
        .expect("convolution windows evaluate");
    uploaded
}

fn build_layers(
    runtime: &MlxRuntime,
    geometry: ModelLinearAttentionGeometry,
    row_count: i32,
) -> Vec<SyntheticLayerPreworkInputs> {
    let channel_count = geometry.convolution_dimension();
    let mut layers = Vec::with_capacity(geometry.layer_count);
    for layer_index in 0..geometry.layer_count {
        let seed = 7_000 + layer_index as u64 * 31;
        let random_key = runtime.random_key(seed).expect("random key builds");
        let mixed_queries_keys_values =
            drawn_rows(runtime, &random_key, &[1, row_count, channel_count]);
        let convolution_state =
            drawn_rows(runtime, &random_key, &[1, KEPT_STATE_ROWS, channel_count]);
        let convolution_weight = drawn_rows(
            runtime,
            &random_key,
            &[channel_count, CONVOLUTION_WINDOW, 1],
        );
        runtime
            .evaluate_arrays(&[
                &mixed_queries_keys_values,
                &convolution_state,
                &convolution_weight,
            ])
            .expect("synthetic layer inputs evaluate");
        layers.push(SyntheticLayerPreworkInputs {
            mixed_queries_keys_values,
            convolution_state,
            convolution_weight,
        });
    }
    layers
}

fn evaluated_bf16(runtime: &MlxRuntime, values: &[f32], shape: &[i32]) -> MlxArray {
    let float_array = runtime
        .array_from_f32(values, shape)
        .expect("scale array builds");
    let bf16_array = runtime
        .astype(&float_array, MlxDtype::BFloat16)
        .expect("scale array casts");
    runtime
        .evaluate_arrays(&[&bf16_array])
        .expect("scale array evaluates");
    bf16_array
}
