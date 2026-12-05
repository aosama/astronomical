//! Where the Ornith 1.5 35B-A3B OptiQ 4-bit (mixed 4/8-bit experts, 8-bit
//! dense projections) prompt-prefill and draft-verify multiplies sit against
//! this Mac's arithmetic and memory ceilings, using `mlx-performance-profiler`.
//!
//! Uses synthetic weights of the exact 35B-A3B OptiQ 4-bit shapes and rotates
//! across four distinct layers so the GPU's system-level cache never masks DRAM
//! reads. No model file is loaded.

use std::path::Path;

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{MeasuredJob, ReportLocation, measure_job};
use model_serving::sorted_expert_matmul::{
    DOWN_SCHEDULE, GATE_UP_SCHEDULE, TiledExpertKernels,
    sorted_expert_swiglu_from_token_rows_with_schedule, tiled_sorted_expert_matmul_with_schedule,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::ornith_122b_prefill_ceiling::{PackedWeight, drawn_rows, kernel_label};
use super::sorted_expert_matmul_verdict::routed_expert_ids_for;
use crate::sorted_expert_fixtures::{
    QuantizedStack, quantized_expert_stack, stack_of, uploaded_stable_routing,
};

const EXPERT_COUNT: i32 = 256;
const EXPERTS_PER_TOKEN: i32 = 8;
const HIDDEN_WIDTH: i32 = 2_048;
const EXPERT_WIDTH: i32 = 512;
const GDN_QKV_WIDTH: i32 = 8_192;
const GDN_Z_WIDTH: i32 = 4_096;
const VOCABULARY_ROWS: i32 = 248_320;
const GROUP_SIZE: i32 = 64;
const DENSE_BITS: i32 = 8;
const DISTINCT_LAYER_COUNT: usize = 4;
const VERIFY_ROW_COUNTS: [i32; 5] = [1, 4, 5, 6, 8];
const REPORT_SUBDIRECTORY: &str = "ornith-35b-kernel-ceilings";

struct DenseLayer8Bit {
    qkv: PackedWeight,
    z_proj: PackedWeight,
    out_proj: PackedWeight,
    shared_gate: PackedWeight,
    shared_up: PackedWeight,
    shared_down: PackedWeight,
}

struct ExpertLayerStacks {
    gate: QuantizedStack,
    up: QuantizedStack,
    down: QuantizedStack,
    gate_bits: i32,
    up_bits: i32,
    down_bits: i32,
}

#[test]
#[ignore = "profiles Ornith 35B OptiQ 4-bit prefill and verify kernel ceilings via mlx-performance-profiler"]
#[serial]
fn should_profile_ornith_35b_optiq_prefill_and_verify_kernel_ceilings() {
    let runtime = initialize_runtime();
    let random_key = runtime.random_key(3_501).expect("random key builds");
    let tiled_kernels = TiledExpertKernels::declare().expect("tiled kernels declare");
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("report directory builds");
    profile_prefill_ceilings(&runtime, &random_key, &tiled_kernels, &report_directory);
    profile_verify_ceilings(&runtime, &random_key, &report_directory);
    eprintln!(
        "[ornith-35b-ceilings] status=done reports={}",
        report_directory.display()
    );
}

fn profile_prefill_ceilings(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    tiled_kernels: &TiledExpertKernels,
    report_directory: &Path,
) {
    let token_count = 2_048;
    let hidden_rows = drawn_rows(runtime, random_key, &[token_count, HIDDEN_WIDTH]);
    let value_rows = drawn_rows(runtime, random_key, &[token_count, GDN_Z_WIDTH]);
    let shared_rows = drawn_rows(runtime, random_key, &[token_count, EXPERT_WIDTH]);
    let dense_layer = build_dense_layer_8bit(runtime, random_key);
    let mut dense_job = Dense8BitJob {
        name: "prefill-dense-8bit-2048".to_owned(),
        runtime,
        layers: &[dense_layer],
        hidden_rows: &hidden_rows,
        value_rows: &value_rows,
        shared_rows: &shared_rows,
        lm_head: None,
    };
    run_and_summarize_job(
        &mut dense_job,
        "Prefill 2048 dense 8-bit linear layer",
        report_directory,
        "prefill-dense-8bit-2048",
    );
    profile_prefill_expert_variants(
        runtime,
        random_key,
        tiled_kernels,
        &hidden_rows,
        token_count,
        report_directory,
    );
}

fn profile_prefill_expert_variants(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    tiled_kernels: &TiledExpertKernels,
    token_rows: &MlxArray,
    token_count: i32,
    report_directory: &Path,
) {
    let (sorted_order, _sorted_tokens, sorted_expert_ids) = uploaded_stable_routing(
        runtime,
        &routed_expert_ids_for(token_count),
        EXPERTS_PER_TOKEN,
    );
    let assignment_count = token_count * EXPERTS_PER_TOKEN;
    let sorted_rows = drawn_rows(runtime, random_key, &[assignment_count, 1, HIDDEN_WIDTH]);
    let down_rows = drawn_rows(runtime, random_key, &[assignment_count, 1, EXPERT_WIDTH]);
    for (tiled_label, mlx_label, bits) in [
        (
            "prefill-experts-tiled-444",
            "prefill-experts-mlx-444",
            (4, 4, 4),
        ),
        (
            "prefill-experts-tiled-888",
            "prefill-experts-mlx-888",
            (8, 8, 8),
        ),
        (
            "prefill-experts-tiled-488",
            "prefill-experts-mlx-488",
            (4, 8, 8),
        ),
        (
            "prefill-experts-tiled-844",
            "prefill-experts-mlx-844",
            (8, 4, 4),
        ),
    ] {
        let layer = build_expert_layer(runtime, random_key, bits);
        let mut tiled_job = TiledExpertPrefillJob {
            name: tiled_label.to_owned(),
            runtime,
            kernels: tiled_kernels,
            layer: &layer,
            token_rows,
            sorted_order: &sorted_order,
            sorted_expert_ids: &sorted_expert_ids,
        };
        run_and_summarize_job(&mut tiled_job, tiled_label, report_directory, tiled_label);
        let mut mlx_job = MlxSortedExpertPrefillJob {
            name: mlx_label.to_owned(),
            runtime,
            layer: &layer,
            sorted_rows: &sorted_rows,
            down_rows: &down_rows,
            sorted_expert_ids: &sorted_expert_ids,
        };
        run_and_summarize_job(&mut mlx_job, mlx_label, report_directory, mlx_label);
    }
}

fn profile_verify_ceilings(runtime: &MlxRuntime, random_key: &MlxArray, report_directory: &Path) {
    let dense_layers: Vec<DenseLayer8Bit> = (0..DISTINCT_LAYER_COUNT)
        .map(|_| build_dense_layer_8bit(runtime, random_key))
        .collect();
    let lm_head = build_dense_projection(runtime, random_key, VOCABULARY_ROWS, HIDDEN_WIDTH);
    let expert_4bit_layers: Vec<ExpertLayerStacks> = (0..DISTINCT_LAYER_COUNT)
        .map(|_| build_expert_layer(runtime, random_key, (4, 4, 4)))
        .collect();
    let expert_8bit_layers: Vec<ExpertLayerStacks> = (0..2)
        .map(|_| build_expert_layer(runtime, random_key, (8, 8, 8)))
        .collect();
    for row_count in VERIFY_ROW_COUNTS {
        let hidden_rows = drawn_rows(runtime, random_key, &[row_count, HIDDEN_WIDTH]);
        let value_rows = drawn_rows(runtime, random_key, &[row_count, GDN_Z_WIDTH]);
        let shared_rows = drawn_rows(runtime, random_key, &[row_count, EXPERT_WIDTH]);
        let dense_file = format!("verify-dense-8bit-{row_count}rows");
        let mut dense_job = Dense8BitJob {
            name: dense_file.clone(),
            runtime,
            layers: &dense_layers,
            hidden_rows: &hidden_rows,
            value_rows: &value_rows,
            shared_rows: &shared_rows,
            lm_head: Some(&lm_head),
        };
        run_and_summarize_job(&mut dense_job, &dense_file, report_directory, &dense_file);
        profile_verify_experts_at_rows(
            runtime,
            random_key,
            &expert_4bit_layers,
            &expert_8bit_layers,
            row_count,
            report_directory,
        );
    }
}

fn profile_verify_experts_at_rows(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    expert_4bit_layers: &[ExpertLayerStacks],
    expert_8bit_layers: &[ExpertLayerStacks],
    row_count: i32,
    report_directory: &Path,
) {
    let route_ids = routed_expert_ids_for(row_count);
    let expert_ids = runtime
        .array_from_i32(&route_ids, &[row_count, EXPERTS_PER_TOKEN])
        .expect("route ids upload");
    let gate_rows = drawn_rows(runtime, random_key, &[row_count, 1, 1, HIDDEN_WIDTH]);
    let down_rows = drawn_rows(
        runtime,
        random_key,
        &[row_count, EXPERTS_PER_TOKEN, 1, EXPERT_WIDTH],
    );
    let file_4bit = format!("verify-experts-4bit-{row_count}rows");
    let mut job_4bit = UnsortedVerifyExpertsJob {
        name: file_4bit.clone(),
        runtime,
        layers: expert_4bit_layers,
        gate_rows: &gate_rows,
        down_rows: &down_rows,
        expert_ids: &expert_ids,
    };
    run_and_summarize_job(&mut job_4bit, &file_4bit, report_directory, &file_4bit);
    let file_8bit = format!("verify-experts-8bit-{row_count}rows");
    let mut job_8bit = UnsortedVerifyExpertsJob {
        name: file_8bit.clone(),
        runtime,
        layers: expert_8bit_layers,
        gate_rows: &gate_rows,
        down_rows: &down_rows,
        expert_ids: &expert_ids,
    };
    run_and_summarize_job(&mut job_8bit, &file_8bit, report_directory, &file_8bit);
}

struct Dense8BitJob<'a> {
    name: String,
    runtime: &'a MlxRuntime,
    layers: &'a [DenseLayer8Bit],
    hidden_rows: &'a MlxArray,
    value_rows: &'a MlxArray,
    shared_rows: &'a MlxArray,
    lm_head: Option<&'a PackedWeight>,
}

impl MeasuredJob for Dense8BitJob<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.layers.len() * 6 + 1);
        for layer in self.layers {
            outputs.push(run_dense_8bit(self.runtime, &layer.qkv, self.hidden_rows)?);
            outputs.push(run_dense_8bit(
                self.runtime,
                &layer.z_proj,
                self.hidden_rows,
            )?);
            outputs.push(run_dense_8bit(
                self.runtime,
                &layer.out_proj,
                self.value_rows,
            )?);
            outputs.push(run_dense_8bit(
                self.runtime,
                &layer.shared_gate,
                self.hidden_rows,
            )?);
            outputs.push(run_dense_8bit(
                self.runtime,
                &layer.shared_up,
                self.hidden_rows,
            )?);
            outputs.push(run_dense_8bit(
                self.runtime,
                &layer.shared_down,
                self.shared_rows,
            )?);
        }
        if let Some(lm_head) = self.lm_head {
            outputs.push(run_dense_8bit(self.runtime, lm_head, self.hidden_rows)?);
        }
        Ok(outputs)
    }
}

struct TiledExpertPrefillJob<'a> {
    name: String,
    runtime: &'a MlxRuntime,
    kernels: &'a TiledExpertKernels,
    layer: &'a ExpertLayerStacks,
    token_rows: &'a MlxArray,
    sorted_order: &'a MlxArray,
    sorted_expert_ids: &'a MlxArray,
}

impl MeasuredJob for TiledExpertPrefillJob<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let gate = stack_of(&self.layer.gate);
        let up = stack_of(&self.layer.up);
        let down = stack_of(&self.layer.down);
        let activated = sorted_expert_swiglu_from_token_rows_with_schedule(
            self.runtime,
            self.kernels,
            (self.token_rows, self.sorted_order, self.sorted_expert_ids),
            EXPERTS_PER_TOKEN,
            (&gate, &up),
            GATE_UP_SCHEDULE,
        )
        .map_err(|error| error.to_string())?;
        let output = tiled_sorted_expert_matmul_with_schedule(
            self.runtime,
            self.kernels,
            &activated,
            &down,
            self.sorted_expert_ids,
            DOWN_SCHEDULE,
        )
        .map_err(|error| error.to_string())?;
        Ok(vec![output])
    }
}

struct MlxSortedExpertPrefillJob<'a> {
    name: String,
    runtime: &'a MlxRuntime,
    layer: &'a ExpertLayerStacks,
    sorted_rows: &'a MlxArray,
    down_rows: &'a MlxArray,
    sorted_expert_ids: &'a MlxArray,
}

impl MeasuredJob for MlxSortedExpertPrefillJob<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        Ok(vec![
            run_gather_qmm(
                self.runtime,
                &self.layer.gate,
                self.layer.gate_bits,
                self.sorted_rows,
                self.sorted_expert_ids,
                true,
            )?,
            run_gather_qmm(
                self.runtime,
                &self.layer.up,
                self.layer.up_bits,
                self.sorted_rows,
                self.sorted_expert_ids,
                true,
            )?,
            run_gather_qmm(
                self.runtime,
                &self.layer.down,
                self.layer.down_bits,
                self.down_rows,
                self.sorted_expert_ids,
                true,
            )?,
        ])
    }
}

struct UnsortedVerifyExpertsJob<'a> {
    name: String,
    runtime: &'a MlxRuntime,
    layers: &'a [ExpertLayerStacks],
    gate_rows: &'a MlxArray,
    down_rows: &'a MlxArray,
    expert_ids: &'a MlxArray,
}

impl MeasuredJob for UnsortedVerifyExpertsJob<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.layers.len() * 3);
        for layer in self.layers {
            outputs.push(run_gather_qmm(
                self.runtime,
                &layer.gate,
                layer.gate_bits,
                self.gate_rows,
                self.expert_ids,
                false,
            )?);
            outputs.push(run_gather_qmm(
                self.runtime,
                &layer.up,
                layer.up_bits,
                self.gate_rows,
                self.expert_ids,
                false,
            )?);
            outputs.push(run_gather_qmm(
                self.runtime,
                &layer.down,
                layer.down_bits,
                self.down_rows,
                self.expert_ids,
                false,
            )?);
        }
        Ok(outputs)
    }
}

fn build_dense_layer_8bit(runtime: &MlxRuntime, random_key: &MlxArray) -> DenseLayer8Bit {
    DenseLayer8Bit {
        qkv: build_dense_projection(runtime, random_key, GDN_QKV_WIDTH, HIDDEN_WIDTH),
        z_proj: build_dense_projection(runtime, random_key, GDN_Z_WIDTH, HIDDEN_WIDTH),
        out_proj: build_dense_projection(runtime, random_key, HIDDEN_WIDTH, GDN_Z_WIDTH),
        shared_gate: build_dense_projection(runtime, random_key, EXPERT_WIDTH, HIDDEN_WIDTH),
        shared_up: build_dense_projection(runtime, random_key, EXPERT_WIDTH, HIDDEN_WIDTH),
        shared_down: build_dense_projection(runtime, random_key, HIDDEN_WIDTH, EXPERT_WIDTH),
    }
}

fn build_dense_projection(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    output_width: i32,
    input_width: i32,
) -> PackedWeight {
    let drawn = drawn_rows(runtime, random_key, &[output_width, input_width]);
    let (packed, scales, biases) = runtime
        .quantize_affine(&drawn, GROUP_SIZE, DENSE_BITS)
        .expect("8-bit dense projection quantizes");
    runtime
        .evaluate_arrays(&[&packed, &scales, &biases])
        .expect("8-bit dense projection evaluates");
    PackedWeight {
        packed,
        scales,
        biases,
    }
}

fn build_expert_layer(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    (gate_bits, up_bits, down_bits): (i32, i32, i32),
) -> ExpertLayerStacks {
    ExpertLayerStacks {
        gate: build_quantized_stack(
            runtime,
            random_key,
            (EXPERT_COUNT, EXPERT_WIDTH, HIDDEN_WIDTH),
            gate_bits,
        ),
        up: build_quantized_stack(
            runtime,
            random_key,
            (EXPERT_COUNT, EXPERT_WIDTH, HIDDEN_WIDTH),
            up_bits,
        ),
        down: build_quantized_stack(
            runtime,
            random_key,
            (EXPERT_COUNT, HIDDEN_WIDTH, EXPERT_WIDTH),
            down_bits,
        ),
        gate_bits,
        up_bits,
        down_bits,
    }
}

fn build_quantized_stack(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    shape: (i32, i32, i32),
    bits: i32,
) -> QuantizedStack {
    quantized_expert_stack(runtime, random_key, shape, bits)
}

fn run_dense_8bit(
    runtime: &MlxRuntime,
    dense_weight: &PackedWeight,
    input_rows: &MlxArray,
) -> Result<MlxArray, String> {
    let PackedWeight {
        packed,
        scales,
        biases,
    } = dense_weight;
    runtime
        .quantized_matmul_affine(
            input_rows, packed, scales, biases, true, GROUP_SIZE, DENSE_BITS,
        )
        .map_err(|err| format!("dense 8-bit matmul failed: {err}"))
}

fn run_gather_qmm(
    runtime: &MlxRuntime,
    weight: &QuantizedStack,
    bits: i32,
    rows: &MlxArray,
    expert_ids: &MlxArray,
    sorted_indices: bool,
) -> Result<MlxArray, String> {
    let (packed, scales, biases) = weight;
    runtime
        .gather_quantized_matmul_affine(
            rows,
            packed,
            scales,
            biases,
            None,
            Some(expert_ids),
            true,
            GROUP_SIZE,
            bits,
            sorted_indices,
        )
        .map_err(|err| format!("gather_qmm {bits}-bit failed: {err}"))
}

fn run_and_summarize_job(
    job: &mut impl MeasuredJob,
    title: &str,
    report_directory: &Path,
    file_base: &str,
) {
    let summary = measure_job(
        job,
        ReportLocation {
            title,
            directory: report_directory,
            file_base,
        },
    )
    .expect("profiler measures job");
    eprintln!(
        "[ornith-35b-ceilings] job={file_base} wall_median_ms={:.2} gpu_ms={:.2} nodes={}",
        summary.job_wall_median_microseconds / 1_000.0,
        summary.gpu_execution_microseconds / 1_000.0,
        summary.executed_node_count,
    );
    print_top_nodes(
        &report_directory.join(format!("{file_base}.json")),
        file_base,
    );
}

fn print_top_nodes(report_path: &Path, file_base: &str) {
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(report_path).expect("report reads"))
            .expect("report parses");
    let Some(nodes) = document["nodes"].as_array() else {
        return;
    };
    let mut printed_count = 0;
    for node in nodes {
        let work = &node["data_and_arithmetic"];
        if work.is_null() {
            continue;
        }
        let serial_ms = node["serial_duration_us"].as_f64().unwrap_or(0.0) / 1_000.0;
        let compute_ms = node["compute_us"].as_f64().unwrap_or(0.0) / 1_000.0;
        let read_ceil_ms = work["memory_read_at_ceiling_us"].as_f64().unwrap_or(0.0) / 1_000.0;
        let arith_ceil_ms = work["arithmetic_at_ceiling_us"].as_f64().unwrap_or(0.0) / 1_000.0;
        eprintln!(
            "[ornith-35b-ceilings]   {file_base} {} shape={:?} serial={serial_ms:.3}ms compute={compute_ms:.3}ms read_ceil={read_ceil_ms:.3}ms arith_ceil={arith_ceil_ms:.3}ms limited_by={}",
            kernel_label(node),
            node["shape"],
            work["limited_by"],
        );
        printed_count += 1;
        if printed_count >= 9 {
            break;
        }
    }
}
