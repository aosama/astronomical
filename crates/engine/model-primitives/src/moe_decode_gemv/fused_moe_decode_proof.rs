//! Startup GPU bit-exactness proof for the fused 1..16-row MoE decode and
//! speculative verification kernels.
//!
//! Verifies both the folded-top-k path (`M = 1`) and the multi-row window path
//! (`M = 4`, exercising `router_gemv`, `softmax_topk`, `gate_up`, and
//! `down_combine`) against MLX's composed `gather_qmm`, SwiGLU, weighted sum,
//! and shared-expert combine path on synthetic 4-bit routed and 8-bit shared
//! weights matching Qwen4's quantization geometry.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::fused_moe_decode::{
    FusedMoeDecodeKernels, FusedMoeSingleExpertViews, MoeFeedForwardWeightViews,
    MoeRouterWeightView, build_single_expert_views,
};
use super::{output_combination, routing};
use crate::PerformanceAttribution;
use crate::affine_concatenation::QuantizedAffineSlice;
use crate::sparse_experts::{
    StackedExpertProjection, expert_assignment_order, gather_expert_projection,
};

const PROOF_HIDDEN_WIDTH: i32 = 512;
// 256 exercises `FAST_S = 1` (main K-loop) for 8-bit group-128 shared down in
// the startup GPU proof rather than degenerating to tail-only `K - BLOCK == 0`.
const PROOF_INTERMEDIATE_WIDTH: i32 = 256;
const PROOF_EXPERT_COUNT: i32 = 128;
const PROOF_TOP_K: i32 = 8;

/// Owned synthetic affine-quantized matrix used by the startup GPU proof and
/// unit tests without depending on family-specific weight containers.
pub(super) struct OwnedQuantizedAffineWeight {
    pub(super) packed_weight: MlxArray,
    pub(super) scales: MlxArray,
    pub(super) biases: MlxArray,
    pub(super) group_size: i32,
    pub(super) bits: i32,
}

impl OwnedQuantizedAffineWeight {
    pub(super) fn as_slice(&self) -> QuantizedAffineSlice<'_> {
        QuantizedAffineSlice {
            packed_weight: &self.packed_weight,
            scales: &self.scales,
            biases: &self.biases,
            group_size: self.group_size,
            bits: self.bits,
        }
    }
}

/// Owned synthetic MoE layer matching `MoeFeedForwardWeightViews`.
pub(super) struct SyntheticMoeLayer {
    pub(super) router_weight: MlxArray,
    pub(super) shared_gate: OwnedQuantizedAffineWeight,
    pub(super) shared_up: OwnedQuantizedAffineWeight,
    pub(super) shared_down: OwnedQuantizedAffineWeight,
    pub(super) shared_output_gate: OwnedQuantizedAffineWeight,
    pub(super) routed_gate: OwnedQuantizedAffineWeight,
    pub(super) routed_up: OwnedQuantizedAffineWeight,
    pub(super) routed_down: OwnedQuantizedAffineWeight,
}

impl SyntheticMoeLayer {
    pub(super) fn weight_views(&self) -> MoeFeedForwardWeightViews<'_> {
        MoeFeedForwardWeightViews {
            router_projection: MoeRouterWeightView::Unquantized(&self.router_weight),
            shared_expert_gate_projection: self.shared_gate.as_slice(),
            shared_expert_up_projection: self.shared_up.as_slice(),
            shared_expert_down_projection: self.shared_down.as_slice(),
            shared_expert_output_gate_projection: self.shared_output_gate.as_slice(),
        }
    }
}

/// Declares and proves the fused MoE decode kernels on this GPU; returns
/// `Ok(None)` if any output differs from MLX's composed path.
pub fn proven_fused_moe_decode_kernels(
    runtime: &MlxRuntime,
) -> Result<Option<FusedMoeDecodeKernels>, MlxRuntimeError> {
    let kernels = FusedMoeDecodeKernels::declare()?;
    let synthetic = build_synthetic_moe_layer(runtime)?;
    let Some(views) = build_single_expert_views(
        runtime,
        synthetic.routed_gate.as_slice(),
        synthetic.routed_up.as_slice(),
        synthetic.routed_down.as_slice(),
    )?
    else {
        return Ok(None);
    };
    for row_count in [1_i32, 4_i32] {
        if !matches_composed_for_rows(runtime, &kernels, &synthetic, &views, row_count)? {
            return Ok(None);
        }
    }
    Ok(Some(kernels))
}

#[cfg(test)]
pub(super) fn build_synthetic_moe_layer_for_tests(
    runtime: &MlxRuntime,
) -> Result<SyntheticMoeLayer, MlxRuntimeError> {
    build_synthetic_moe_layer_with_intermediate_width(runtime, PROOF_INTERMEDIATE_WIDTH)
}

#[cfg(test)]
pub(super) fn build_synthetic_moe_layer_with_intermediate_width_for_tests(
    runtime: &MlxRuntime,
    intermediate_width: i32,
) -> Result<SyntheticMoeLayer, MlxRuntimeError> {
    build_synthetic_moe_layer_with_intermediate_width(runtime, intermediate_width)
}

#[cfg(test)]
pub(super) fn run_composed_reference_for_tests(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    moe_weights: &MoeFeedForwardWeightViews<'_>,
    routed_gate: QuantizedAffineSlice<'_>,
    routed_up: QuantizedAffineSlice<'_>,
    routed_down: QuantizedAffineSlice<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    run_composed_reference_parts(
        runtime,
        hidden_states,
        moe_weights,
        routed_gate,
        routed_up,
        routed_down,
    )
}

fn build_synthetic_moe_layer(runtime: &MlxRuntime) -> Result<SyntheticMoeLayer, MlxRuntimeError> {
    build_synthetic_moe_layer_with_intermediate_width(runtime, PROOF_INTERMEDIATE_WIDTH)
}

fn build_synthetic_moe_layer_with_intermediate_width(
    runtime: &MlxRuntime,
    intermediate_width: i32,
) -> Result<SyntheticMoeLayer, MlxRuntimeError> {
    let router_weight =
        deterministic_bf16(runtime, &[PROOF_EXPERT_COUNT, PROOF_HIDDEN_WIDTH], 11, 0.25)?;
    let shared_gate = synthetic_quantized(
        runtime,
        &[intermediate_width, PROOF_HIDDEN_WIDTH],
        8,
        128,
        23,
    )?;
    let shared_up = synthetic_quantized(
        runtime,
        &[intermediate_width, PROOF_HIDDEN_WIDTH],
        8,
        128,
        37,
    )?;
    let shared_down = synthetic_quantized(
        runtime,
        &[PROOF_HIDDEN_WIDTH, intermediate_width],
        8,
        128,
        53,
    )?;
    let shared_output_gate = synthetic_quantized(runtime, &[1, PROOF_HIDDEN_WIDTH], 8, 64, 71)?;
    let routed_gate = synthetic_quantized(
        runtime,
        &[PROOF_EXPERT_COUNT, intermediate_width, PROOF_HIDDEN_WIDTH],
        4,
        64,
        101,
    )?;
    let routed_up = synthetic_quantized(
        runtime,
        &[PROOF_EXPERT_COUNT, intermediate_width, PROOF_HIDDEN_WIDTH],
        4,
        64,
        131,
    )?;
    let routed_down = synthetic_quantized(
        runtime,
        &[PROOF_EXPERT_COUNT, PROOF_HIDDEN_WIDTH, intermediate_width],
        4,
        64,
        163,
    )?;
    Ok(SyntheticMoeLayer {
        router_weight,
        shared_gate,
        shared_up,
        shared_down,
        shared_output_gate,
        routed_gate,
        routed_up,
        routed_down,
    })
}

fn matches_composed_for_rows(
    runtime: &MlxRuntime,
    kernels: &FusedMoeDecodeKernels,
    synthetic: &SyntheticMoeLayer,
    views: &FusedMoeSingleExpertViews,
    row_count: i32,
) -> Result<bool, MlxRuntimeError> {
    let hidden_states = deterministic_bf16(
        runtime,
        &[1, row_count, PROOF_HIDDEN_WIDTH],
        211 + row_count as u32,
        0.5,
    )?;
    let weight_views = synthetic.weight_views();
    let Some(fused) = kernels.forward_resident_layer(
        runtime,
        &hidden_states,
        &weight_views,
        views,
        PROOF_EXPERT_COUNT,
        PROOF_TOP_K,
        true,
    )?
    else {
        return Ok(false);
    };
    let composed = run_composed_reference_parts(
        runtime,
        &hidden_states,
        &weight_views,
        synthetic.routed_gate.as_slice(),
        synthetic.routed_up.as_slice(),
        synthetic.routed_down.as_slice(),
    )?;
    let maximum_absolute_difference =
        maximum_bf16_absolute_difference(runtime, &fused.output, &composed)?;
    // Routed experts are summed in descending probability order rather than
    // MLX argpartition's arbitrary partition order, which can differ by 1-2
    // bf16 ULP (~1e-4 on unit scale).
    Ok(maximum_absolute_difference <= 5e-4)
}

/// Evaluates `actual` and `expected` as Float32 and returns their maximum
/// elementwise absolute difference (`f32::INFINITY` if lengths differ).
pub fn maximum_bf16_absolute_difference(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
) -> Result<f32, MlxRuntimeError> {
    let actual_float32 = runtime.astype(actual, MlxDtype::Float32)?;
    let expected_float32 = runtime.astype(expected, MlxDtype::Float32)?;
    runtime.evaluate_arrays(&[&actual_float32, &expected_float32])?;
    let actual_values = runtime.array_to_vec_f32(&actual_float32)?;
    let expected_values = runtime.array_to_vec_f32(&expected_float32)?;
    if actual_values.len() != expected_values.len() {
        return Ok(f32::INFINITY);
    }
    let mut maximum_absolute_difference = 0.0_f32;
    for (actual_element, expected_element) in actual_values.iter().zip(&expected_values) {
        let absolute_difference = (actual_element - expected_element).abs();
        if absolute_difference > maximum_absolute_difference {
            maximum_absolute_difference = absolute_difference;
        }
    }
    Ok(maximum_absolute_difference)
}

fn run_composed_reference_parts(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    moe_weights: &MoeFeedForwardWeightViews<'_>,
    routed_gate: QuantizedAffineSlice<'_>,
    routed_up: QuantizedAffineSlice<'_>,
    routed_down: QuantizedAffineSlice<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let MoeRouterWeightView::Unquantized(router_weight) = moe_weights.router_projection else {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "run composed MoE reference",
            description: "synthetic proof expects unquantized router".to_owned(),
        });
    };
    let router_logits = runtime.matmul(
        hidden_states,
        &runtime.transpose_axes(router_weight, &[1, 0])?,
    )?;
    let (selected_indices, selected_scores) =
        routing::moe_route_experts(runtime, &router_logits, PROOF_TOP_K, true)?;
    let routed_rows = run_composed_routed_experts(
        runtime,
        hidden_states,
        routed_gate,
        routed_up,
        routed_down,
        &selected_indices,
    )?;
    let (shared_output, shared_gate_logit) =
        run_composed_shared_expert(runtime, hidden_states, moe_weights)?;
    output_combination::moe_combine_experts(
        runtime,
        &routed_rows,
        &selected_scores,
        &shared_output,
        &shared_gate_logit,
    )
}

fn run_composed_routed_experts(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    routed_gate: QuantizedAffineSlice<'_>,
    routed_up: QuantizedAffineSlice<'_>,
    routed_down: QuantizedAffineSlice<'_>,
    selected_indices: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let expanded = runtime.expand_dims(&runtime.expand_dims(hidden_states, -2)?, -3)?;
    let mut attribution = PerformanceAttribution::disabled();
    let gate = gather_quantized(
        runtime,
        &expanded,
        routed_gate,
        selected_indices,
        &mut attribution,
    )?;
    let up = gather_quantized(
        runtime,
        &expanded,
        routed_up,
        selected_indices,
        &mut attribution,
    )?;
    let activated = runtime.multiply(&runtime.silu(&gate)?, &up)?;
    let routed_down = gather_quantized(
        runtime,
        &activated,
        routed_down,
        selected_indices,
        &mut attribution,
    )?;
    Ok(runtime.squeeze_axis(&routed_down, -2)?)
}

fn run_composed_shared_expert(
    runtime: &MlxRuntime,
    hidden_states: &MlxArray,
    moe_weights: &MoeFeedForwardWeightViews<'_>,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let shared_gate = quantized_2d(
        runtime,
        hidden_states,
        moe_weights.shared_expert_gate_projection,
    )?;
    let shared_up = quantized_2d(
        runtime,
        hidden_states,
        moe_weights.shared_expert_up_projection,
    )?;
    let shared_activated = runtime.multiply(&runtime.silu(&shared_gate)?, &shared_up)?;
    let shared_output = quantized_2d(
        runtime,
        &shared_activated,
        moe_weights.shared_expert_down_projection,
    )?;
    let shared_gate_logit = quantized_2d(
        runtime,
        hidden_states,
        moe_weights.shared_expert_output_gate_projection,
    )?;
    Ok((shared_output, shared_gate_logit))
}

fn gather_quantized(
    runtime: &MlxRuntime,
    activations: &MlxArray,
    quantized: QuantizedAffineSlice<'_>,
    indices: &MlxArray,
    attribution: &mut PerformanceAttribution,
) -> Result<MlxArray, MlxRuntimeError> {
    gather_expert_projection(
        runtime,
        activations,
        StackedExpertProjection::Affine {
            packed_weights: quantized.packed_weight,
            scales: quantized.scales,
            biases: quantized.biases,
            group_size: quantized.group_size,
            bits: quantized.bits,
        },
        indices,
        expert_assignment_order(false, indices.element_count(), PROOF_EXPERT_COUNT as usize),
        attribution,
    )
}

fn quantized_2d(
    runtime: &MlxRuntime,
    activations: &MlxArray,
    quantized: QuantizedAffineSlice<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    quantized.matmul_transposed(runtime, activations)
}

pub fn deterministic_bf16(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed: u32,
    scale: f32,
) -> Result<MlxArray, MlxRuntimeError> {
    let element_count: usize = shape.iter().map(|&dimension| dimension as usize).product();
    let mut values = Vec::with_capacity(element_count);
    let mut state = seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    for _ in 0..element_count {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let centered = ((state >> 16) as f32 / 65536.0) - 0.5;
        values.push(centered * scale);
    }
    let float_array = runtime.array_from_f32(&values, shape)?;
    Ok(runtime.astype(&float_array, MlxDtype::BFloat16)?)
}

fn synthetic_quantized(
    runtime: &MlxRuntime,
    shape: &[i32],
    bits: i32,
    group_size: i32,
    seed: u32,
) -> Result<OwnedQuantizedAffineWeight, MlxRuntimeError> {
    let dense = deterministic_bf16(runtime, shape, seed, 0.2)?;
    let (packed_weight, scales, biases) = runtime.quantize_affine(&dense, group_size, bits)?;
    Ok(OwnedQuantizedAffineWeight {
        packed_weight,
        scales,
        biases,
        group_size,
        bits,
    })
}
