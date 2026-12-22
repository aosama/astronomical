//! Fused 1..16-row MoE decode and speculative verification kernels.
//!
//! Replaces the ~15 per-layer MoE launches (`router matmul -> softmax ->
//! argpartition -> slice -> take -> sum -> divide -> remap -> 2× gather_qmm ->
//! SwiGLU -> gather_qmm -> 3× shared quantized_matmul -> SwiGLU -> shared gate
//! -> weighted sum -> combine`) with 3–5 dependent Metal launches:
//! - `M = 1`: 3 launches (`router_gemv -> gate_up_topk -> down_combine`)
//! - `M = 2`: 4 launches (`router_gemv -> gate_up_topk -> shared_down -> down_combine`)
//! - `M = 3..16`: 4 launches when `shared_expert_row_tile(M) == 1` (inline
//!   shared down) or 5 launches when `shared_expert_row_tile(M) > 1` (tiled
//!   `shared_down` + power-of-2 `TOPK`-simdgroup `down_combine`, #3174).
//!
//! Resident stacked expert buffers are bound through evaluated 1-expert views
//! at offset 0 (`FusedMoeSingleExpertViews`), so MLX's 50 MB command-buffer
//! input cap does not force a Metal command-buffer commit at every MoE layer.
//!
//! Attribution: adapted from oMLX `qwen35_moe_routed_decode.py` and
//! `qwen35_moe_router.py` (Apache-2.0) and Apple MLX `quantized.h` (MIT).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_MOE_DECODE_DOWN_COMBINE, ASTRO_FAMILY_QWEN35_MOE_DECODE_GATE_UP,
    ASTRO_FAMILY_QWEN35_MOE_DECODE_GATE_UP_TOPK, ASTRO_FAMILY_QWEN35_MOE_DECODE_SHARED_DOWN,
    ASTRO_FAMILY_QWEN35_MOE_ROUTER_GEMV, ASTRO_FAMILY_QWEN35_MOE_SOFTMAX_TOPK,
};
use crate::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::qwen3_5_core::model_math::feed_forward_weights::{
    Qwen3_5MoEFeedForwardWeights, Qwen3_5MoERouterGateWeights,
};

use crate::qwen3_5_core::model_math::fused_moe_decode_plan::{
    build_dispatch_plan, down_combine_template, dtype_arg, gate_up_common_template,
    gate_up_total_threadgroups, int_arg, shared_down_template, shared_expert_row_tile,
};
pub use crate::qwen3_5_core::model_math::fused_moe_decode_plan::{
    build_single_expert_views, uses_mlx_qmv_fast_layout,
};

/// Maximum decode/verify window rows handled by the fused MoE kernels.
pub const FUSED_MOE_MAX_WINDOW_ROWS: i32 = 16;
/// Row ceiling for folding router softmax+top-k into the gate+up launch; above
/// this, repeating per-row top-k across every gate+up simdgroup costs more ALU
/// than a separate softmax+top-k launch.
/// Folded top-K inside `gate_up_topk` saves one Metal launch barrier at
/// `M = 1..=2`; at `M >= 3`, running `softmax_topk` once (3 simdgroups) before
/// `gate_up` avoids 3,072+ redundant 256-expert top-K runs per layer (-0.54 ms
/// at M=3 on Qwen4-35B measured via `qwen4-mtp-payoff`, issue #3092).
const FOLDED_TOPK_MAX_ROWS: i32 = 2;
pub(in crate::qwen3_5_core::model_math) const GATE_UP_ROWS_PER_SIMDGROUP: i32 = 2;
pub(in crate::qwen3_5_core::model_math) const GATE_UP_MULTI_ROW_ROWS_PER_SIMDGROUP: i32 = 4;
pub(in crate::qwen3_5_core::model_math) const GATE_UP_SIMDGROUPS: i32 = 2;
pub(in crate::qwen3_5_core::model_math) const GATE_UP_BLOCK_ROWS: i32 =
    GATE_UP_ROWS_PER_SIMDGROUP * GATE_UP_SIMDGROUPS;
const ROUTER_GEMV_SIMDGROUPS: i32 = 4;
const SHARED_DOWN_SIMDGROUPS: i32 = 2;
/// Four output rows per simdgroup beat two rows on Qwen 4 at both `M = 6`
/// (26.42 vs 26.66 ms) and `M = 8` (30.43 vs 30.73 ms); `build_dispatch_plan`
/// guarantees `hidden_width % 256 == 0`, so `2 * 4 = 8` always divides it.
const SHARED_DOWN_ROWS_PER_SIMDGROUP: i32 = 4;

/// Evaluated 1-expert offset-0 views over one projection's stacked expert
/// buffers (`[1, N, K_packed]` sharing the full `[E, N, K_packed]` allocation
/// at byte offset 0 so MLX's command-buffer size threshold sees one expert).
#[derive(Debug)]
pub struct SingleExpertProjectionView {
    pub packed_weight: MlxArray,
    pub scales: MlxArray,
    pub biases: MlxArray,
    pub bits: i32,
    pub group_size: i32,
    pub output_rows: i32,
    pub expert_count: i32,
}

/// Retained evaluated 1-expert offset-0 views for all three routed projections
/// of one expert page.
#[derive(Debug)]
pub struct FusedMoeSingleExpertViews {
    pub gate: SingleExpertProjectionView,
    pub up: SingleExpertProjectionView,
    pub down: SingleExpertProjectionView,
}

/// Output of one fused MoE decode/verify layer: layer output plus the routed
/// indices and scores selected for this layer.
pub struct FusedMoeLayerOutput {
    pub output: MlxArray,
    pub selected_indices: MlxArray,
    pub selected_scores: MlxArray,
}

/// One affine weight projection unpacked for kernel dispatch.
#[derive(Clone, Copy)]
pub(crate) struct AffineOperand<'a> {
    pub(crate) packed_weight: &'a MlxArray,
    pub(crate) scales: &'a MlxArray,
    pub(crate) biases: &'a MlxArray,
    pub(crate) bits: i32,
    pub(crate) group_size: i32,
    pub(crate) output_rows: i32,
    pub(crate) is_fast: bool,
}

/// Validated geometry and operands for one fused MoE dispatch.
pub(in crate::qwen3_5_core::model_math) struct FusedMoeDispatchPlan<'a> {
    pub(in crate::qwen3_5_core::model_math) activation_dtype: MlxDtype,
    pub(in crate::qwen3_5_core::model_math) row_count: i32,
    pub(in crate::qwen3_5_core::model_math) hidden_width: i32,
    pub(in crate::qwen3_5_core::model_math) routed_intermediate_width: i32,
    pub(in crate::qwen3_5_core::model_math) shared_intermediate_width: i32,
    pub(in crate::qwen3_5_core::model_math) top_k: i32,
    pub(in crate::qwen3_5_core::model_math) routed_gate: AffineOperand<'a>,
    pub(in crate::qwen3_5_core::model_math) routed_up: AffineOperand<'a>,
    pub(in crate::qwen3_5_core::model_math) routed_down: AffineOperand<'a>,
    pub(in crate::qwen3_5_core::model_math) shared_gate: AffineOperand<'a>,
    pub(in crate::qwen3_5_core::model_math) shared_up: AffineOperand<'a>,
    pub(in crate::qwen3_5_core::model_math) shared_down: AffineOperand<'a>,
    pub(in crate::qwen3_5_core::model_math) shared_output_gate: AffineOperand<'a>,
}

/// Declared fused MoE decode/verify Metal kernels for a loaded model.
#[derive(Debug)]
pub struct FusedMoeDecodeKernels {
    router_gemv: MlxMetalKernel,
    softmax_topk: MlxMetalKernel,
    gate_up_topk: MlxMetalKernel,
    gate_up: MlxMetalKernel,
    shared_down: MlxMetalKernel,
    down_combine: MlxMetalKernel,
}

impl FusedMoeDecodeKernels {
    /// Declares the six fused MoE decode/verify kernels.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            router_gemv: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_MOE_ROUTER_GEMV, &[])?,
            softmax_topk: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_MOE_SOFTMAX_TOPK, &[])?,
            gate_up_topk: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_MOE_DECODE_GATE_UP_TOPK, &[])?,
            gate_up: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_MOE_DECODE_GATE_UP, &[])?,
            shared_down: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_MOE_DECODE_SHARED_DOWN, &[])?,
            down_combine: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_MOE_DECODE_DOWN_COMBINE, &[])?,
        })
    }

    /// Runs the complete fused MoE layer (router + routed experts + shared
    /// expert + combine) for an identity-mapped resident expert layer, or
    /// returns `Ok(None)` when shapes/dtypes fall outside the proven contract.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_resident_layer(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        moe_weights: &Qwen3_5MoEFeedForwardWeights,
        routed_views: &FusedMoeSingleExpertViews,
        expert_count: i32,
        top_k: i32,
        normalizes_top_k_scores: bool,
    ) -> Result<Option<FusedMoeLayerOutput>, MlxRuntimeError> {
        let Some(plan) = build_dispatch_plan(hidden_states, moe_weights, routed_views, top_k)
        else {
            return Ok(None);
        };
        if expert_count <= 0 || expert_count % 128 != 0 {
            return Ok(None);
        }
        let router_logits = self.compute_router_logits(
            runtime,
            hidden_states,
            &moe_weights.router_projection,
            &plan,
            expert_count,
        )?;
        if plan.row_count <= FOLDED_TOPK_MAX_ROWS {
            let (gate_up_activations, selected_indices, selected_scores) = self
                .apply_gate_up_topk(
                    runtime,
                    hidden_states,
                    &router_logits,
                    &plan,
                    expert_count,
                    normalizes_top_k_scores,
                )?;
            let output = self.apply_down_combine(
                runtime,
                &gate_up_activations,
                &selected_indices,
                &selected_scores,
                &plan,
            )?;
            return Ok(Some(FusedMoeLayerOutput {
                output,
                selected_indices,
                selected_scores,
            }));
        }
        let (selected_indices, selected_scores) = self.apply_softmax_topk(
            runtime,
            &router_logits,
            plan.activation_dtype,
            plan.row_count,
            expert_count,
            plan.top_k,
            normalizes_top_k_scores,
        )?;
        let gate_up_activations =
            self.apply_gate_up(runtime, hidden_states, &selected_indices, &plan)?;
        let output = self.apply_down_combine(
            runtime,
            &gate_up_activations,
            &selected_indices,
            &selected_scores,
            &plan,
        )?;
        Ok(Some(FusedMoeLayerOutput {
            output,
            selected_indices,
            selected_scores,
        }))
    }

    /// Runs the fused gate/up/SwiGLU + (optional tiled `shared_down`) +
    /// down/combine path (2 or 3 launches) when `page_slot_indices` and
    /// `selected_scores` are already computed (e.g., partial
    /// `astro_expert_cache` tables or MTP head with precomputed routes).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_from_precomputed_slots(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        moe_weights: &Qwen3_5MoEFeedForwardWeights,
        routed_views: &FusedMoeSingleExpertViews,
        page_slot_indices: &MlxArray,
        selected_scores: &MlxArray,
        top_k: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let Some(plan) = build_dispatch_plan(hidden_states, moe_weights, routed_views, top_k)
        else {
            return Ok(None);
        };
        if page_slot_indices.dtype() != MlxDtype::UInt32
            || selected_scores.dtype() != plan.activation_dtype
        {
            return Ok(None);
        }
        let gate_up_activations =
            self.apply_gate_up(runtime, hidden_states, page_slot_indices, &plan)?;
        let output = self.apply_down_combine(
            runtime,
            &gate_up_activations,
            page_slot_indices,
            selected_scores,
            &plan,
        )?;
        Ok(Some(output))
    }

    fn compute_router_logits(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        router_projection: &Qwen3_5MoERouterGateWeights,
        plan: &FusedMoeDispatchPlan<'_>,
        expert_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        match router_projection {
            Qwen3_5MoERouterGateWeights::Unquantized(weight)
                if weight.dtype() == plan.activation_dtype
                    && plan.hidden_width % 128 == 0
                    && weight.shape() == [expert_count, plan.hidden_width] =>
            {
                let total_simdgroups = expert_count * plan.row_count;
                let threadgroup_count =
                    (total_simdgroups + ROUTER_GEMV_SIMDGROUPS - 1) / ROUTER_GEMV_SIMDGROUPS;
                let outputs = runtime.apply_metal_kernel(
                    &self.router_gemv,
                    &[hidden_states, weight],
                    &[MlxMetalKernelOutput::new(
                        vec![1, plan.row_count, expert_count],
                        plan.activation_dtype,
                    )],
                    [32, threadgroup_count * ROUTER_GEMV_SIMDGROUPS, 1],
                    [32, ROUTER_GEMV_SIMDGROUPS, 1],
                    &[
                        dtype_arg("T", plan.activation_dtype),
                        int_arg("K", plan.hidden_width),
                        int_arg("NE", expert_count),
                        int_arg("M", plan.row_count),
                    ],
                )?;
                only_output(outputs)
            }
            Qwen3_5MoERouterGateWeights::Unquantized(weight) => {
                let transposed = runtime.transpose_axes(weight, &[1, 0])?;
                Ok(runtime.matmul(hidden_states, &transposed)?)
            }
            Qwen3_5MoERouterGateWeights::Affine(affine) => {
                if let Some(quantized) = affine.as_quantized() {
                    return quantized.quantized_matmul_transposed(runtime, hidden_states);
                }
                match affine {
                    Qwen3_5AffineWeights::Unquantized { weight } => {
                        let transposed = runtime.transpose_axes(weight, &[1, 0])?;
                        Ok(runtime.matmul(hidden_states, &transposed)?)
                    }
                    Qwen3_5AffineWeights::Quantized { .. } => unreachable!("handled above"),
                    Qwen3_5AffineWeights::Jangtq2Codebook { .. } => Err(fused_moe_error(
                        "codebook router weights are not supported by fused MoE decode",
                    )),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_softmax_topk(
        &self,
        runtime: &MlxRuntime,
        router_logits: &MlxArray,
        dtype: MlxDtype,
        row_count: i32,
        expert_count: i32,
        top_k: i32,
        normalizes_top_k_scores: bool,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let mut outputs = runtime.apply_metal_kernel(
            &self.softmax_topk,
            &[router_logits],
            &[
                MlxMetalKernelOutput::new(vec![1, row_count, top_k], MlxDtype::UInt32),
                MlxMetalKernelOutput::new(vec![1, row_count, top_k], dtype),
            ],
            [32, row_count, 1],
            [32, 1, 1],
            &[
                dtype_arg("T", dtype),
                int_arg("NE", expert_count),
                int_arg("TOPK", top_k),
                int_arg("NORMALIZE", i32::from(normalizes_top_k_scores)),
            ],
        )?;
        if outputs.len() != 2 {
            return Err(fused_moe_error(
                "softmax_topk kernel returned unexpected outputs",
            ));
        }
        let scores = outputs.pop().expect("second output present");
        let indices = outputs.pop().expect("first output present");
        Ok((indices, scores))
    }

    fn apply_gate_up_topk(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        router_logits: &MlxArray,
        plan: &FusedMoeDispatchPlan<'_>,
        expert_count: i32,
        normalizes_top_k_scores: bool,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
        let total_threadgroups = gate_up_total_threadgroups(plan);
        let intermediate_width =
            plan.top_k * plan.routed_intermediate_width + plan.shared_intermediate_width + 1;
        let mut template = gate_up_common_template(plan);
        template.push(int_arg("NE", expert_count));
        template.push(int_arg("NORMALIZE", i32::from(normalizes_top_k_scores)));
        let inputs = gate_up_kernel_inputs(hidden_states, router_logits, plan);
        let mut outputs = runtime.apply_metal_kernel(
            &self.gate_up_topk,
            &inputs,
            &[
                MlxMetalKernelOutput::new(
                    vec![plan.row_count, intermediate_width],
                    plan.activation_dtype,
                ),
                MlxMetalKernelOutput::new(vec![1, plan.row_count, plan.top_k], MlxDtype::UInt32),
                MlxMetalKernelOutput::new(
                    vec![1, plan.row_count, plan.top_k],
                    plan.activation_dtype,
                ),
            ],
            [32, total_threadgroups * GATE_UP_SIMDGROUPS, 1],
            [32, GATE_UP_SIMDGROUPS, 1],
            &template,
        )?;
        if outputs.len() != 3 {
            return Err(fused_moe_error(
                "gate_up_topk kernel returned unexpected outputs",
            ));
        }
        let scores = outputs.pop().expect("third output present");
        let indices = outputs.pop().expect("second output present");
        let activated = outputs.pop().expect("first output present");
        Ok((activated, indices, scores))
    }

    fn apply_gate_up(
        &self,
        runtime: &MlxRuntime,
        hidden_states: &MlxArray,
        slot_indices: &MlxArray,
        plan: &FusedMoeDispatchPlan<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let total_threadgroups = gate_up_total_threadgroups(plan);
        let intermediate_width =
            plan.top_k * plan.routed_intermediate_width + plan.shared_intermediate_width + 1;
        let template = gate_up_common_template(plan);
        let inputs = gate_up_kernel_inputs(hidden_states, slot_indices, plan);
        let outputs = runtime.apply_metal_kernel(
            &self.gate_up,
            &inputs,
            &[MlxMetalKernelOutput::new(
                vec![plan.row_count, intermediate_width],
                plan.activation_dtype,
            )],
            [32, total_threadgroups * GATE_UP_SIMDGROUPS, 1],
            [32, GATE_UP_SIMDGROUPS, 1],
            &template,
        )?;
        only_output(outputs)
    }

    fn apply_shared_down_tiled(
        &self,
        runtime: &MlxRuntime,
        gate_up_activations: &MlxArray,
        plan: &FusedMoeDispatchPlan<'_>,
        shared_row_tile: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let block_rows = SHARED_DOWN_SIMDGROUPS * SHARED_DOWN_ROWS_PER_SIMDGROUP;
        let blocks_per_row = plan.hidden_width / block_rows;
        let total_threadgroups = (plan.row_count / shared_row_tile) * blocks_per_row;
        let template =
            shared_down_template(plan, SHARED_DOWN_SIMDGROUPS, SHARED_DOWN_ROWS_PER_SIMDGROUP);
        let outputs = runtime.apply_metal_kernel(
            &self.shared_down,
            &[
                gate_up_activations,
                plan.shared_down.packed_weight,
                plan.shared_down.scales,
                plan.shared_down.biases,
            ],
            &[MlxMetalKernelOutput::new(
                vec![plan.row_count, plan.hidden_width],
                plan.activation_dtype,
            )],
            [32, total_threadgroups * SHARED_DOWN_SIMDGROUPS, 1],
            [32, SHARED_DOWN_SIMDGROUPS, 1],
            &template,
        )?;
        only_output(outputs)
    }

    fn apply_down_combine(
        &self,
        runtime: &MlxRuntime,
        gate_up_activations: &MlxArray,
        slot_indices: &MlxArray,
        selected_scores: &MlxArray,
        plan: &FusedMoeDispatchPlan<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let shared_row_tile = shared_expert_row_tile(plan.row_count);
        let uses_precomputed_shared = shared_row_tile > 1;
        let precomputed_shared_down = if uses_precomputed_shared {
            Some(self.apply_shared_down_tiled(
                runtime,
                gate_up_activations,
                plan,
                shared_row_tile,
            )?)
        } else {
            None
        };
        let shared_down_input = precomputed_shared_down.as_ref().unwrap_or(selected_scores);
        // 4 output rows/simdgroup at M=1 (-5.6% GPU 5-bit, -6.8% GPU / -11.0%
        // wall 4-bit) and 8 rows/simdgroup at M>=2 (-6.5% to -10.2% GPU 5-bit,
        // -3.6% to -5.0% 4-bit, 0.00e0 bit-exact on M5 Pro) halve threadgroups,
        // activation loads, and threadgroup barriers.
        let rows_per_simdgroup = if plan.row_count == 1 {
            if plan.hidden_width % 4 == 0 { 4 } else { 2 }
        } else if plan.hidden_width % 8 == 0 {
            8
        } else {
            4
        };
        let participant_count = if uses_precomputed_shared {
            plan.top_k
        } else {
            plan.top_k + 1
        };
        let blocks_per_row = plan.hidden_width / rows_per_simdgroup;
        let template = down_combine_template(
            plan,
            participant_count,
            rows_per_simdgroup,
            uses_precomputed_shared,
        );
        let outputs = runtime.apply_metal_kernel(
            &self.down_combine,
            &[
                gate_up_activations,
                plan.routed_down.packed_weight,
                plan.routed_down.scales,
                plan.routed_down.biases,
                plan.shared_down.packed_weight,
                plan.shared_down.scales,
                plan.shared_down.biases,
                slot_indices,
                selected_scores,
                shared_down_input,
            ],
            &[MlxMetalKernelOutput::new(
                vec![1, plan.row_count, plan.hidden_width],
                plan.activation_dtype,
            )],
            [32, blocks_per_row * plan.row_count * participant_count, 1],
            [32, participant_count, 1],
            &template,
        )?;
        only_output(outputs)
    }
}

pub(in crate::qwen3_5_core::model_math) fn gate_up_kernel_inputs<'a>(
    hidden_states: &'a MlxArray,
    routing_input: &'a MlxArray,
    plan: &FusedMoeDispatchPlan<'a>,
) -> [&'a MlxArray; 17] {
    [
        hidden_states,
        plan.routed_gate.packed_weight,
        plan.routed_gate.scales,
        plan.routed_gate.biases,
        plan.routed_up.packed_weight,
        plan.routed_up.scales,
        plan.routed_up.biases,
        routing_input,
        plan.shared_gate.packed_weight,
        plan.shared_gate.scales,
        plan.shared_gate.biases,
        plan.shared_up.packed_weight,
        plan.shared_up.scales,
        plan.shared_up.biases,
        plan.shared_output_gate.packed_weight,
        plan.shared_output_gate.scales,
        plan.shared_output_gate.biases,
    ]
}

fn only_output(mut outputs: Vec<MlxArray>) -> Result<MlxArray, MlxRuntimeError> {
    outputs
        .pop()
        .ok_or_else(|| fused_moe_error("fused MoE decode kernel returned no output"))
}

fn fused_moe_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "apply fused MoE decode kernel",
        description: description.to_owned(),
    }
}

#[cfg(test)]
#[path = "fused_moe_decode_tests.rs"]
mod tests;
