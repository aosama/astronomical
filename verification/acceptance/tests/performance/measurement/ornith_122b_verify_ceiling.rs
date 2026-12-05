//! Where one Ornith 1.5 122B mixed-2bit decode or draft-verify layer spends
//! its GPU time across 1, 4, and 8 rows, on synthetic weights of the real
//! shapes. No model file is loaded.
//!
//! Each row count runs two profiler jobs:
//! 1. Stock MLX: unsorted 2-bit `GatherQMM` for the routed experts (what
//!    reply rows run today) plus MLX 4-bit `QuantizedMatmul` for the dense
//!    projections (`qkv`, `z`, `out`, shared expert `gate`/`up`/`down`).
//! 2. Candidate: the same 2-bit experts plus register-ordered 4-bit dense
//!    projections (`RowBatchedMatmulKernels`), and a second check of sorted
//!    2-bit `GatherQMM` at 4 and 8 rows.
//!
//! Run with `cargo measure-ornith-122b-verify-ceilings`. Under a minute.

use std::path::Path;

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{MeasuredJob, ReportLocation, measure_job};
use model_serving::row_batched_matmul::{
    RegisterOrderedWeight, RowBatchedMatmulKernels, register_ordered_matmul_any_rows,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::ornith_122b_prefill_ceiling::{
    EXPERT_WIDTH, EXPERTS_A_TOKEN, HIDDEN_WIDTH, PackedWeight, QUERY_KEY_VALUE_WIDTH, VALUE_WIDTH,
    dense_weight, drawn_rows, expert_weight, kernel_label, run_dense_projection,
    run_gathered_expert,
};
use super::sorted_expert_matmul_verdict::routed_expert_ids_for;
use crate::sorted_expert_fixtures::uploaded_stable_routing;

const ROW_COUNTS: [i32; 3] = [1, 4, 8];
const REPORT_SUBDIRECTORY: &str = "ornith-122b-verify-ceiling";

struct DenseVerifyWeight {
    stock: PackedWeight,
    register_ordered: RegisterOrderedWeight,
}

struct VerifyLayerWeights {
    gate: PackedWeight,
    up: PackedWeight,
    down: PackedWeight,
    query_key_value: DenseVerifyWeight,
    value_projection: DenseVerifyWeight,
    output_projection: DenseVerifyWeight,
    shared_gate: DenseVerifyWeight,
    shared_up: DenseVerifyWeight,
    shared_down: DenseVerifyWeight,
}

struct VerifyInputs {
    hidden_rows: MlxArray,
    value_rows: MlxArray,
    shared_hidden_rows: MlxArray,
    unsorted_gate_rows: MlxArray,
    unsorted_down_rows: MlxArray,
    unsorted_expert_ids: MlxArray,
    sorted_gate_rows: MlxArray,
    sorted_down_rows: MlxArray,
    sorted_expert_ids: MlxArray,
}

#[derive(Clone, Copy)]
struct VerifyVariant {
    label: &'static str,
    use_register_order_dense: bool,
    use_sorted_experts: bool,
}

struct VerifyMultiplies<'a> {
    name: String,
    runtime: &'a MlxRuntime,
    kernels: &'a RowBatchedMatmulKernels,
    weights: &'a VerifyLayerWeights,
    inputs: &'a VerifyInputs,
    variant: VerifyVariant,
}

impl MeasuredJob for VerifyMultiplies<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let (gate_rows, down_rows, expert_ids) = if self.variant.use_sorted_experts {
            (
                &self.inputs.sorted_gate_rows,
                &self.inputs.sorted_down_rows,
                &self.inputs.sorted_expert_ids,
            )
        } else {
            (
                &self.inputs.unsorted_gate_rows,
                &self.inputs.unsorted_down_rows,
                &self.inputs.unsorted_expert_ids,
            )
        };
        Ok(vec![
            self.gathered(&self.weights.gate, gate_rows, expert_ids)?,
            self.gathered(&self.weights.up, gate_rows, expert_ids)?,
            self.gathered(&self.weights.down, down_rows, expert_ids)?,
            self.dense(&self.weights.query_key_value, &self.inputs.hidden_rows)?,
            self.dense(&self.weights.value_projection, &self.inputs.hidden_rows)?,
            self.dense(&self.weights.output_projection, &self.inputs.value_rows)?,
            self.dense(&self.weights.shared_gate, &self.inputs.hidden_rows)?,
            self.dense(&self.weights.shared_up, &self.inputs.hidden_rows)?,
            self.dense(&self.weights.shared_down, &self.inputs.shared_hidden_rows)?,
        ])
    }
}

impl VerifyMultiplies<'_> {
    fn gathered(
        &self,
        weight: &PackedWeight,
        rows: &MlxArray,
        expert_ids: &MlxArray,
    ) -> Result<MlxArray, String> {
        run_gathered_expert(
            self.runtime,
            weight,
            rows,
            expert_ids,
            self.variant.use_sorted_experts,
        )
    }

    fn dense(&self, weight: &DenseVerifyWeight, rows: &MlxArray) -> Result<MlxArray, String> {
        if self.variant.use_register_order_dense {
            return register_ordered_matmul_any_rows(
                self.runtime,
                self.kernels,
                rows,
                &weight.register_ordered,
            )
            .map_err(|projection_error| projection_error.to_string());
        }
        run_dense_projection(self.runtime, &weight.stock, rows)
    }
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-ornith-122b-verify-ceilings"]
#[serial]
fn should_report_the_ornith_122b_mixed_2bit_verify_multiply_ceilings() {
    let runtime = initialize_runtime();
    let kernels = RowBatchedMatmulKernels::declare().expect("row-batched kernels declare");
    let random_key = runtime.random_key(1_229).expect("a key builds");
    let weights = build_verify_layer_weights(&runtime, &kernels, &random_key);
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    let variants = [
        VerifyVariant {
            label: "stock-mlx",
            use_register_order_dense: false,
            use_sorted_experts: false,
        },
        VerifyVariant {
            label: "reg-dense-unsorted-moe",
            use_register_order_dense: true,
            use_sorted_experts: false,
        },
        VerifyVariant {
            label: "stock-dense-sorted-moe",
            use_register_order_dense: false,
            use_sorted_experts: true,
        },
    ];
    for row_count in ROW_COUNTS {
        let inputs = build_verify_inputs(&runtime, &random_key, row_count);
        for variant in variants {
            if variant.use_sorted_experts && row_count == 1 {
                continue;
            }
            measure_variant(
                &runtime,
                &kernels,
                &weights,
                &inputs,
                row_count,
                variant,
                &report_directory,
            );
        }
    }
    eprintln!(
        "[ornith-122b-verify-ceiling] status=done pages={}",
        report_directory.display()
    );
}

fn build_verify_layer_weights(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    random_key: &MlxArray,
) -> VerifyLayerWeights {
    VerifyLayerWeights {
        gate: expert_weight(runtime, random_key, EXPERT_WIDTH, HIDDEN_WIDTH),
        up: expert_weight(runtime, random_key, EXPERT_WIDTH, HIDDEN_WIDTH),
        down: expert_weight(runtime, random_key, HIDDEN_WIDTH, EXPERT_WIDTH),
        query_key_value: dense_verify_weight(
            runtime,
            kernels,
            random_key,
            QUERY_KEY_VALUE_WIDTH,
            HIDDEN_WIDTH,
        ),
        value_projection: dense_verify_weight(
            runtime,
            kernels,
            random_key,
            VALUE_WIDTH,
            HIDDEN_WIDTH,
        ),
        output_projection: dense_verify_weight(
            runtime,
            kernels,
            random_key,
            HIDDEN_WIDTH,
            VALUE_WIDTH,
        ),
        shared_gate: dense_verify_weight(
            runtime,
            kernels,
            random_key,
            EXPERT_WIDTH,
            HIDDEN_WIDTH,
        ),
        shared_up: dense_verify_weight(runtime, kernels, random_key, EXPERT_WIDTH, HIDDEN_WIDTH),
        shared_down: dense_verify_weight(
            runtime,
            kernels,
            random_key,
            HIDDEN_WIDTH,
            EXPERT_WIDTH,
        ),
    }
}

fn dense_verify_weight(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    random_key: &MlxArray,
    output_width: i32,
    input_width: i32,
) -> DenseVerifyWeight {
    let stock = dense_weight(runtime, random_key, output_width, input_width);
    let register_ordered = RegisterOrderedWeight::convert(
        runtime,
        kernels,
        &stock.packed,
        &stock.scales,
        &stock.biases,
    )
    .expect("the dense weight converts to register order");
    DenseVerifyWeight {
        stock,
        register_ordered,
    }
}

fn build_verify_inputs(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    row_count: i32,
) -> VerifyInputs {
    let hidden_rows = drawn_rows(runtime, random_key, &[row_count, HIDDEN_WIDTH]);
    let value_rows = drawn_rows(runtime, random_key, &[row_count, VALUE_WIDTH]);
    let shared_hidden_rows = drawn_rows(runtime, random_key, &[row_count, EXPERT_WIDTH]);
    let unsorted_gate_rows = drawn_rows(runtime, random_key, &[row_count, 1, 1, HIDDEN_WIDTH]);
    let unsorted_down_rows =
        drawn_rows(runtime, random_key, &[row_count, EXPERTS_A_TOKEN, 1, EXPERT_WIDTH]);
    let routed = routed_expert_ids_for(row_count);
    let unsorted_expert_ids = runtime
        .array_from_i32(&routed, &[row_count, EXPERTS_A_TOKEN])
        .expect("unsorted expert ids upload");
    let assignment_count = row_count * EXPERTS_A_TOKEN;
    let sorted_gate_rows = drawn_rows(runtime, random_key, &[assignment_count, 1, HIDDEN_WIDTH]);
    let sorted_down_rows = drawn_rows(runtime, random_key, &[assignment_count, 1, EXPERT_WIDTH]);
    let (_sorted_order, _sorted_tokens, sorted_expert_ids) =
        uploaded_stable_routing(runtime, &routed, EXPERTS_A_TOKEN);
    runtime
        .evaluate_arrays(&[&unsorted_expert_ids, &sorted_expert_ids])
        .expect("the expert ids evaluate");
    VerifyInputs {
        hidden_rows,
        value_rows,
        shared_hidden_rows,
        unsorted_gate_rows,
        unsorted_down_rows,
        unsorted_expert_ids,
        sorted_gate_rows,
        sorted_down_rows,
        sorted_expert_ids,
    }
}

fn measure_variant(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    weights: &VerifyLayerWeights,
    inputs: &VerifyInputs,
    row_count: i32,
    variant: VerifyVariant,
    report_directory: &Path,
) {
    let file_base = format!("verify-{row_count}-rows-{}", variant.label);
    let mut multiplies = VerifyMultiplies {
        name: format!("ornith-122b-verify-{row_count}-{}", variant.label),
        runtime,
        kernels,
        weights,
        inputs,
        variant,
    };
    let summary = measure_job(
        &mut multiplies,
        ReportLocation {
            title: "Ornith 122B mixed-2bit verify multiplies",
            directory: report_directory,
            file_base: &file_base,
        },
    )
    .expect("the profiler measures the verify layer");
    eprintln!(
        "[ornith-122b-verify-ceiling] rows={row_count} variant={} wall={:.3} ms gpu={:.3} ms (x48={:.1} ms) nodes={}",
        variant.label,
        summary.job_wall_median_microseconds / 1_000.0,
        summary.gpu_execution_microseconds / 1_000.0,
        summary.gpu_execution_microseconds * 48.0 / 1_000.0,
        summary.executed_node_count,
    );
    print_verify_kernel_lines(&report_directory.join(format!("{file_base}.json")));
}

fn print_verify_kernel_lines(report_path: &Path) {
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(report_path).expect("the report is read"))
            .expect("the report parses");
    let nodes = document["nodes"]
        .as_array()
        .expect("the report lists nodes");
    for node in nodes {
        let kernel = kernel_label(node);
        let serial_us = node["serial_duration_us"].as_f64().unwrap_or(0.0);
        let compute_us = node["compute_us"].as_f64().unwrap_or(0.0);
        if serial_us < 1.0 && compute_us < 1.0 {
            continue;
        }
        eprintln!(
            "  {kernel:<44} shape={:<18} serial={:6.1}us compute={:6.1}us limited_by={}",
            format!("{:?}", node["shape"]),
            serial_us,
            compute_us,
            node["data_and_arithmetic"]["limited_by"],
        );
    }
}
