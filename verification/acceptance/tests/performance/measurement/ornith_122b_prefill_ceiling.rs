//! Where the Ornith 1.5 122B mixed-2bit prompt multiplies sit against the
//! ceilings, on synthetic tensors. No pack is loaded.
//!
//! One linear-attention layer: 256 experts, 8 a token, 2-bit affine groups
//! of 64, gate and up 3,072 by 1,024 and down 1,024 by 3,072, plus the 4-bit
//! projections that every token hits (query-key-value 3,072 by 12,288, z
//! 3,072 by 8,192, output 8,192 by 3,072). Routing is the same pseudo-random
//! stream as the 35B expert verdict, so row counts vary the way a router
//! does. Lengths are 2,048 and 4,096 tokens.
//!
//! Each length is one profiler job of those six multiplies. The serial pass
//! times each kernel alone, and that alone-time is what the printed line
//! compares with the arithmetic ceiling. The in-graph window is printed too,
//! because on a wide multiply the two disagree.
//!
//! Run with `cargo measure ornith-122b-prefill-ceilings`. No model; about
//! two minutes.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, measure_job};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::sorted_expert_matmul_verdict::routed_expert_ids_for;
use crate::sorted_expert_fixtures::{quantized_expert_stack, uploaded_stable_routing};

pub(super) const EXPERT_COUNT: i32 = 256;
pub(super) const EXPERTS_A_TOKEN: i32 = 8;
pub(super) const HIDDEN_WIDTH: i32 = 3_072;
pub(super) const EXPERT_WIDTH: i32 = 1_024;
pub(super) const VALUE_WIDTH: i32 = 8_192;
pub(super) const QUERY_KEY_VALUE_WIDTH: i32 = 12_288;
pub(super) const GROUP_SIZE: i32 = 64;
pub(super) const EXPERT_BITS: i32 = 2;
pub(super) const DENSE_BITS: i32 = 4;
const TOKEN_COUNTS: [i32; 2] = [2_048, 4_096];
const REPORT_SUBDIRECTORY: &str = "ornith-122b-prefill-ceiling";

pub(super) struct PackedWeight {
    pub(super) packed: MlxArray,
    pub(super) scales: MlxArray,
    pub(super) biases: MlxArray,
}

struct PromptMultiplies<'runtime> {
    name: String,
    runtime: &'runtime MlxRuntime,
    gate: &'runtime PackedWeight,
    up: &'runtime PackedWeight,
    down: &'runtime PackedWeight,
    query_key_value: &'runtime PackedWeight,
    value_projection: &'runtime PackedWeight,
    output_projection: &'runtime PackedWeight,
    hidden_rows: &'runtime MlxArray,
    value_rows: &'runtime MlxArray,
    expert_rows: &'runtime MlxArray,
    down_rows: &'runtime MlxArray,
    sorted_expert_ids: &'runtime MlxArray,
}

impl MeasuredJob for PromptMultiplies<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        Ok(vec![
            self.gathered(&self.gate, self.expert_rows)?,
            self.gathered(&self.up, self.expert_rows)?,
            self.gathered(&self.down, self.down_rows)?,
            self.dense(&self.query_key_value, self.hidden_rows)?,
            self.dense(&self.value_projection, self.hidden_rows)?,
            self.dense(&self.output_projection, self.value_rows)?,
        ])
    }
}

impl PromptMultiplies<'_> {
    fn gathered(&self, weight: &PackedWeight, rows: &MlxArray) -> Result<MlxArray, String> {
        run_gathered_expert(self.runtime, weight, rows, self.sorted_expert_ids, true)
    }

    fn dense(&self, weight: &PackedWeight, rows: &MlxArray) -> Result<MlxArray, String> {
        run_dense_projection(self.runtime, weight, rows)
    }
}

pub(super) fn run_gathered_expert(
    runtime: &MlxRuntime,
    weight: &PackedWeight,
    rows: &MlxArray,
    expert_ids: &MlxArray,
    sorted_indices: bool,
) -> Result<MlxArray, String> {
    runtime
        .gather_quantized_matmul_affine(
            rows,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            None,
            Some(expert_ids),
            true,
            GROUP_SIZE,
            EXPERT_BITS,
            sorted_indices,
        )
        .map_err(|gather_error| gather_error.to_string())
}

pub(super) fn run_dense_projection(
    runtime: &MlxRuntime,
    weight: &PackedWeight,
    rows: &MlxArray,
) -> Result<MlxArray, String> {
    runtime
        .quantized_matmul_affine(
            rows,
            &weight.packed,
            &weight.scales,
            &weight.biases,
            true,
            GROUP_SIZE,
            DENSE_BITS,
        )
        .map_err(|matmul_error| matmul_error.to_string())
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure ornith-122b-prefill-ceilings"]
#[serial]
fn should_report_the_ornith_122b_mixed_2bit_prefill_multiply_ceilings() {
    let runtime = initialize_runtime();
    let random_key = runtime.random_key(1_221).expect("a key builds");
    let weights = layer_weights(&runtime, &random_key);
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    for token_count in TOKEN_COUNTS {
        let chunk = chunk_inputs(&runtime, &random_key, token_count);
        measure_one_length(&runtime, &weights, &chunk, token_count, &report_directory);
    }
    eprintln!(
        "[ornith-122b-prefill-ceiling] status=done pages={}",
        report_directory.display()
    );
}

struct LayerWeights {
    gate: PackedWeight,
    up: PackedWeight,
    down: PackedWeight,
    query_key_value: PackedWeight,
    value_projection: PackedWeight,
    output_projection: PackedWeight,
}

fn layer_weights(runtime: &MlxRuntime, random_key: &MlxArray) -> LayerWeights {
    LayerWeights {
        gate: expert_weight(runtime, random_key, EXPERT_WIDTH, HIDDEN_WIDTH),
        up: expert_weight(runtime, random_key, EXPERT_WIDTH, HIDDEN_WIDTH),
        down: expert_weight(runtime, random_key, HIDDEN_WIDTH, EXPERT_WIDTH),
        query_key_value: dense_weight(runtime, random_key, QUERY_KEY_VALUE_WIDTH, HIDDEN_WIDTH),
        value_projection: dense_weight(runtime, random_key, VALUE_WIDTH, HIDDEN_WIDTH),
        output_projection: dense_weight(runtime, random_key, HIDDEN_WIDTH, VALUE_WIDTH),
    }
}

pub(super) fn expert_weight(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    output_width: i32,
    input_width: i32,
) -> PackedWeight {
    let (packed, scales, biases) = quantized_expert_stack(
        runtime,
        random_key,
        (EXPERT_COUNT, output_width, input_width),
        EXPERT_BITS,
    );
    PackedWeight {
        packed,
        scales,
        biases,
    }
}

pub(super) fn dense_weight(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    output_width: i32,
    input_width: i32,
) -> PackedWeight {
    let drawn = runtime
        .random_normal(
            &[output_width, input_width],
            MlxDtype::BFloat16,
            0.0,
            0.02,
            random_key,
        )
        .expect("the dense weight is drawn");
    let (packed, scales, biases) = runtime
        .quantize_affine(&drawn, GROUP_SIZE, DENSE_BITS)
        .expect("the dense weight quantizes");
    runtime
        .evaluate_arrays(&[&packed, &scales, &biases])
        .expect("the dense weight evaluates");
    PackedWeight {
        packed,
        scales,
        biases,
    }
}

struct ChunkInputs {
    hidden_rows: MlxArray,
    value_rows: MlxArray,
    expert_rows: MlxArray,
    down_rows: MlxArray,
    sorted_expert_ids: MlxArray,
}

fn chunk_inputs(runtime: &MlxRuntime, random_key: &MlxArray, token_count: i32) -> ChunkInputs {
    let hidden_rows = drawn_rows(runtime, random_key, &[token_count, HIDDEN_WIDTH]);
    let value_rows = drawn_rows(runtime, random_key, &[token_count, VALUE_WIDTH]);
    let assignment_count = token_count * EXPERTS_A_TOKEN;
    let expert_rows = drawn_rows(runtime, random_key, &[assignment_count, 1, HIDDEN_WIDTH]);
    let down_rows = drawn_rows(runtime, random_key, &[assignment_count, 1, EXPERT_WIDTH]);
    let (_sorted_order, _sorted_tokens, sorted_expert_ids) = uploaded_stable_routing(
        runtime,
        &routed_expert_ids_for(token_count),
        EXPERTS_A_TOKEN,
    );
    runtime
        .evaluate_arrays(&[&sorted_expert_ids])
        .expect("the expert ids evaluate");
    ChunkInputs {
        hidden_rows,
        value_rows,
        expert_rows,
        down_rows,
        sorted_expert_ids,
    }
}

pub(super) fn drawn_rows(runtime: &MlxRuntime, random_key: &MlxArray, shape: &[i32]) -> MlxArray {
    let rows = runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, 1.0, random_key)
        .expect("the rows are drawn");
    runtime
        .evaluate_arrays(&[&rows])
        .expect("the rows evaluate");
    rows
}

fn measure_one_length(
    runtime: &MlxRuntime,
    weights: &LayerWeights,
    chunk: &ChunkInputs,
    token_count: i32,
    report_directory: &Path,
) {
    let file_base = format!("linear-layer-{token_count}-tokens");
    let mut multiplies = PromptMultiplies {
        name: format!("ornith-122b-{token_count}"),
        runtime,
        gate: &weights.gate,
        up: &weights.up,
        down: &weights.down,
        query_key_value: &weights.query_key_value,
        value_projection: &weights.value_projection,
        output_projection: &weights.output_projection,
        hidden_rows: &chunk.hidden_rows,
        value_rows: &chunk.value_rows,
        expert_rows: &chunk.expert_rows,
        down_rows: &chunk.down_rows,
        sorted_expert_ids: &chunk.sorted_expert_ids,
    };
    let summary = measure_job(
        &mut multiplies,
        ReportLocation {
            title: "Ornith 122B mixed-2bit prompt multiplies",
            directory: report_directory,
            file_base: &file_base,
        },
    )
    .expect("the profiler measures the layer");
    eprintln!(
        "[ornith-122b-prefill-ceiling] {token_count} tokens: wall median {:.1} ms, gpu {:.1} ms, nodes {}",
        summary.job_wall_median_microseconds / 1_000.0,
        summary.gpu_execution_microseconds / 1_000.0,
        summary.executed_node_count,
    );
    print_kernel_lines(&report_directory.join(format!("{file_base}.json")));
}

fn print_kernel_lines(report_path: &Path) {
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(report_path).expect("the report is read"))
            .expect("the report parses");
    let ceilings = &document["job"]["machine_ceilings"];
    eprintln!(
        "[ornith-122b-prefill-ceiling] ceilings arithmetic {} ops/s, read {} bytes/s",
        ceilings["arithmetic_operations_per_second"], ceilings["memory_read_bytes_per_second"],
    );
    let nodes = document["nodes"]
        .as_array()
        .expect("the report lists nodes");
    for node in nodes {
        let work = &node["data_and_arithmetic"];
        if work.is_null() || work["arithmetic_operations"].is_null() {
            continue;
        }
        let kernel = kernel_label(node);
        eprintln!(
            "[ornith-122b-prefill-ceiling] {kernel} shape {:?} serial {:.2} ms compute {:.2} ms ceiling {:.2} ms arith_share {} limited_by {} ops {}",
            node["shape"],
            node["serial_duration_us"].as_f64().unwrap_or(0.0) / 1_000.0,
            node["compute_us"].as_f64().unwrap_or(0.0) / 1_000.0,
            work["arithmetic_at_ceiling_us"].as_f64().unwrap_or(0.0) / 1_000.0,
            work["arithmetic_share"],
            work["limited_by"],
            work["arithmetic_operations"],
        );
    }
}

pub(super) fn kernel_label(node: &serde_json::Value) -> String {
    let dispatched = node["kernel_dispatches"]
        .as_array()
        .and_then(|dispatches| dispatches.first())
        .and_then(|dispatch| dispatch["kernel_function_name"].as_str());
    let named = node["kernel_name"].as_str().or(dispatched);
    named
        .unwrap_or_else(|| node["op_name"].as_str().unwrap_or("node"))
        .to_owned()
}
