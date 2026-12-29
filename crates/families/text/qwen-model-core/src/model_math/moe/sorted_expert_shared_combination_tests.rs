//! The fused combination against the two-step path it replaces: the sorted
//! weighted-sum kernel followed by MLX's compiled sigmoid-multiply-add graph.
//! Every equality case demands identical bits, not a tolerance.

use mlx_bridge::{MlxArray, MlxCompiledElementwiseGraphs, MlxDtype};
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use crate::model_math::routing::{
    qwen3_5_moe_sorted_expert_weighted_sum, qwen3_5_moe_sorted_expert_weighted_sum_kernel,
};
use crate::model_math::sorted_expert_shared_combination::{
    SortedExpertSharedCombinationInputs, can_fuse_sorted_expert_shared_combination,
    qwen3_5_sorted_expert_shared_combination, qwen3_5_sorted_expert_shared_combination_kernel,
};

/// Ornith-1.5-35B-A3B routes each token to eight experts.
const ORNITH_35B_A3B_SELECTED_EXPERT_COUNT: i32 = 8;
/// Ornith-1.5-35B-A3B's hidden width.
const ORNITH_35B_A3B_HIDDEN_DIMENSION: i32 = 2_048;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the fused combination test memory limits are valid"),
    )
    .expect("the direct MLX runtime initializes")
}

/// Owned inputs for one combination. `token_shape` is the router scores'
/// leading axes: `[1, tokens]` is what the resident MoE layer passes.
struct CombinationArrays {
    sorted_expert_outputs: MlxArray,
    inverse_order: MlxArray,
    selected_scores: MlxArray,
    shared_expert_output: MlxArray,
    shared_expert_gate_logits: MlxArray,
}

impl CombinationArrays {
    fn as_inputs(&self) -> SortedExpertSharedCombinationInputs<'_> {
        SortedExpertSharedCombinationInputs {
            sorted_expert_outputs: &self.sorted_expert_outputs,
            inverse_order: &self.inverse_order,
            selected_scores: &self.selected_scores,
            shared_expert_output: &self.shared_expert_output,
            shared_expert_gate_logits: &self.shared_expert_gate_logits,
        }
    }
}

/// A seeded permutation of `0..assignment_count`; a linear congruential walk
/// keeps the test deterministic without another random source.
fn shuffled_inverse_order(assignment_count: u32, seed: u64) -> Vec<u32> {
    let mut assignment_rows: Vec<u32> = (0..assignment_count).collect();
    let mut generator_state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    for swap_position in (1..assignment_rows.len()).rev() {
        generator_state = generator_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let swap_partner = (generator_state >> 33) as usize % (swap_position + 1);
        assignment_rows.swap(swap_position, swap_partner);
    }
    assignment_rows
}

fn seeded_normal(
    runtime: &MlxRuntime,
    shape: &[i32],
    dtype: MlxDtype,
    standard_deviation: f32,
    seed: u64,
) -> MlxArray {
    let random_key = runtime.random_key(seed).expect("a random key builds");
    runtime
        .random_normal(shape, dtype, 0.0, standard_deviation, &random_key)
        .expect("seeded normal inputs build")
}

fn with_trailing_axis(token_shape: &[i32], trailing_axis_length: i32) -> Vec<i32> {
    let mut extended_shape = token_shape.to_vec();
    extended_shape.push(trailing_axis_length);
    extended_shape
}

fn random_combination_arrays(
    runtime: &MlxRuntime,
    token_shape: &[i32],
    output_dimension: i32,
    seed: u64,
) -> CombinationArrays {
    let token_count: i32 = token_shape.iter().product();
    let assignment_count = token_count * ORNITH_35B_A3B_SELECTED_EXPERT_COUNT;
    let score_shape = with_trailing_axis(token_shape, ORNITH_35B_A3B_SELECTED_EXPERT_COUNT);
    let score_logits = seeded_normal(runtime, &score_shape, MlxDtype::Float32, 1.0, seed + 1);
    let inverse_order = shuffled_inverse_order(assignment_count as u32, seed);
    CombinationArrays {
        sorted_expert_outputs: seeded_normal(
            runtime,
            &[assignment_count, 1, output_dimension],
            MlxDtype::BFloat16,
            0.5,
            seed + 2,
        ),
        inverse_order: runtime
            .array_from_u32(&inverse_order, &[assignment_count])
            .expect("the inverse order builds"),
        selected_scores: runtime
            .softmax_axis(&score_logits, -1)
            .expect("router scores build"),
        shared_expert_output: seeded_normal(
            runtime,
            &with_trailing_axis(token_shape, output_dimension),
            MlxDtype::BFloat16,
            0.5,
            seed + 3,
        ),
        // A wide spread reaches saturated gates on both sides of zero.
        shared_expert_gate_logits: seeded_normal(
            runtime,
            &with_trailing_axis(token_shape, 1),
            MlxDtype::BFloat16,
            6.0,
            seed + 4,
        ),
    }
}

fn two_step_sparse_expert_output(runtime: &MlxRuntime, arrays: &CombinationArrays) -> MlxArray {
    let weighted_sum_kernel =
        qwen3_5_moe_sorted_expert_weighted_sum_kernel().expect("the weighted-sum kernel declares");
    qwen3_5_moe_sorted_expert_weighted_sum(
        runtime,
        &weighted_sum_kernel,
        &arrays.sorted_expert_outputs,
        &arrays.inverse_order,
        &arrays.selected_scores,
    )
    .expect("the sorted weighted sum runs")
}

fn two_step_compiled_combination(runtime: &MlxRuntime, arrays: &CombinationArrays) -> MlxArray {
    let compiled_elementwise_graphs =
        MlxCompiledElementwiseGraphs::new().expect("the compiled graphs build");
    runtime
        .apply_compiled_sparse_shared_expert_combination(
            &compiled_elementwise_graphs,
            &two_step_sparse_expert_output(runtime, arrays),
            &arrays.shared_expert_output,
            &arrays.shared_expert_gate_logits,
        )
        .expect("the compiled combination runs")
}

fn fused_combination(
    runtime: &MlxRuntime,
    arrays: &CombinationArrays,
) -> Result<MlxArray, runtime_integration::MlxRuntimeError> {
    let combination_kernel =
        qwen3_5_sorted_expert_shared_combination_kernel().expect("the fused kernel declares");
    qwen3_5_sorted_expert_shared_combination(runtime, &combination_kernel, &arrays.as_inputs())
}

/// Bfloat16 widens to Float32 exactly, so equal Float32 bit patterns mean
/// equal bfloat16 bits.
fn float32_bit_patterns(runtime: &MlxRuntime, combined_expert_output: &MlxArray) -> Vec<u32> {
    let widened_output = runtime
        .astype(combined_expert_output, MlxDtype::Float32)
        .expect("the output widens");
    let widened_values = runtime
        .array_to_vec_f32(&widened_output)
        .expect("the output reads back");
    let mut bit_patterns = Vec::with_capacity(widened_values.len());
    for widened_value in widened_values {
        bit_patterns.push(widened_value.to_bits());
    }
    bit_patterns
}

fn assert_fused_matches_two_step(runtime: &MlxRuntime, arrays: &CombinationArrays, case: &str) {
    let fused_output = fused_combination(runtime, arrays).expect("the fused combination runs");
    let two_step_output = two_step_compiled_combination(runtime, arrays);
    assert_eq!(fused_output.shape(), two_step_output.shape(), "{case}");
    assert_eq!(fused_output.dtype(), MlxDtype::BFloat16, "{case}");
    assert_eq!(
        float32_bit_patterns(runtime, &fused_output),
        float32_bit_patterns(runtime, &two_step_output),
        "{case}"
    );
}

fn assert_fused_combination_refused(runtime: &MlxRuntime, arrays: &CombinationArrays, case: &str) {
    assert!(fused_combination(runtime, arrays).is_err(), "{case}");
}

fn narrowed_to_float16(runtime: &MlxRuntime, bfloat16_activation: &MlxArray) -> MlxArray {
    runtime
        .astype(bfloat16_activation, MlxDtype::Float16)
        .expect("the activation narrows to Float16")
}

fn assert_fused_combination_positive_and_boundary_cases(runtime: &MlxRuntime) {
    let resident_arrays =
        random_combination_arrays(runtime, &[1, 64], ORNITH_35B_A3B_HIDDEN_DIMENSION, 3);
    assert!(can_fuse_sorted_expert_shared_combination(
        &resident_arrays.as_inputs()
    ));
    assert_fused_matches_two_step(runtime, &resident_arrays, "resident [1, 64]");

    for (token_count, output_dimension) in [(1, ORNITH_35B_A3B_HIDDEN_DIMENSION), (3, 200), (5, 1)]
    {
        let off_grid = random_combination_arrays(runtime, &[token_count], output_dimension, 7);
        assert_fused_matches_two_step(
            runtime,
            &off_grid,
            &format!("{token_count} tokens of width {output_dimension}"),
        );
    }

    let mut edge_gate_arrays = random_combination_arrays(runtime, &[8], 64, 11);
    let edge_gate_logits = runtime
        .array_from_f32(
            &[
                0.0,
                -0.0,
                40.0,
                -40.0,
                1.0e-3,
                -100.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
            &[8, 1],
        )
        .expect("edge gate logits build");
    edge_gate_arrays.shared_expert_gate_logits = runtime
        .astype(&edge_gate_logits, MlxDtype::BFloat16)
        .expect("edge gate logits narrow");
    assert_fused_matches_two_step(runtime, &edge_gate_arrays, "edge gate logits");

    let mut bf16_score_arrays = random_combination_arrays(runtime, &[1, 16], 256, 23);
    bf16_score_arrays.selected_scores = runtime
        .astype(&bf16_score_arrays.selected_scores, MlxDtype::BFloat16)
        .expect("router scores narrow");
    assert_fused_matches_two_step(runtime, &bf16_score_arrays, "bfloat16 router scores");
}

fn assert_fused_combination_refusals(runtime: &MlxRuntime) {
    let mut fp16_arrays = random_combination_arrays(runtime, &[4], 64, 5);
    fp16_arrays.sorted_expert_outputs =
        narrowed_to_float16(runtime, &fp16_arrays.sorted_expert_outputs);
    fp16_arrays.shared_expert_output =
        narrowed_to_float16(runtime, &fp16_arrays.shared_expert_output);
    fp16_arrays.shared_expert_gate_logits =
        narrowed_to_float16(runtime, &fp16_arrays.shared_expert_gate_logits);
    assert!(!can_fuse_sorted_expert_shared_combination(
        &fp16_arrays.as_inputs()
    ));
    assert_fused_combination_refused(runtime, &fp16_arrays, "Float16 activations");

    let mut fp32_shared = random_combination_arrays(runtime, &[4], 64, 5);
    fp32_shared.shared_expert_output = runtime
        .astype(&fp32_shared.shared_expert_output, MlxDtype::Float32)
        .expect("the shared output widens");
    assert!(!can_fuse_sorted_expert_shared_combination(
        &fp32_shared.as_inputs()
    ));
    assert_fused_combination_refused(runtime, &fp32_shared, "Float32 shared output");

    let mut wide_gate = random_combination_arrays(runtime, &[4], 64, 9);
    wide_gate.shared_expert_gate_logits = runtime
        .copy(&wide_gate.shared_expert_output)
        .expect("the shared output copies");
    assert_fused_combination_refused(runtime, &wide_gate, "wide gate logits");

    let mut wrong_width_shared = random_combination_arrays(runtime, &[4], 64, 13);
    wrong_width_shared.shared_expert_output =
        seeded_normal(runtime, &[4, 32], MlxDtype::BFloat16, 0.5, 13);
    assert_fused_combination_refused(runtime, &wrong_width_shared, "wrong-width shared output");

    let mut short_order = random_combination_arrays(runtime, &[4], 64, 19);
    let short_inverse_order = shuffled_inverse_order(31, 19);
    short_order.inverse_order = runtime
        .array_from_u32(&short_inverse_order, &[31])
        .expect("the short inverse order builds");
    assert_fused_combination_refused(runtime, &short_order, "31 of 32 assignments");

    let mut flat_sorted = random_combination_arrays(runtime, &[4], 64, 29);
    flat_sorted.sorted_expert_outputs =
        seeded_normal(runtime, &[32, 64], MlxDtype::BFloat16, 0.5, 29);
    assert_fused_combination_refused(runtime, &flat_sorted, "2D sorted outputs");

    let mut flat_scores = random_combination_arrays(runtime, &[4], 64, 31);
    flat_scores.selected_scores = seeded_normal(runtime, &[32], MlxDtype::Float32, 1.0, 31);
    assert_fused_combination_refused(runtime, &flat_scores, "1D router scores");
}

#[test]
#[file_serial]
fn should_match_two_step_combination_bit_for_bit_and_refuse_invalid_inputs() {
    let runtime = test_runtime();
    assert_fused_combination_refusals(&runtime);
    if cfg!(target_os = "macos") {
        assert_fused_combination_positive_and_boundary_cases(&runtime);
    }
}
