//! Geometry validation, 1-expert offset-0 view construction, and Metal
//! template-argument planning for fused 1..16-row MoE decode and verify
//! kernels (`fused_moe_decode.rs`).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernelTemplateArgument};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use crate::model_math::feed_forward_weights::Qwen3_5MoEFeedForwardWeights;

use crate::model_math::fused_moe_decode::{
    AffineOperand, FUSED_MOE_MAX_WINDOW_ROWS, FusedMoeDispatchPlan, FusedMoeSingleExpertViews,
    GATE_UP_BLOCK_ROWS, GATE_UP_MULTI_ROW_ROWS_PER_SIMDGROUP, GATE_UP_ROWS_PER_SIMDGROUP,
    GATE_UP_SIMDGROUPS, SingleExpertProjectionView,
};

const SUPPORTED_AFFINE_BITS: [i32; 5] = [3, 4, 5, 6, 8];
const SUPPORTED_GROUP_SIZES: [i32; 3] = [32, 64, 128];
const SUPPORTED_TOP_KS: [i32; 2] = [8, 10];

/// Lazy 1-expert offset-0 slice bundle awaiting one batched GPU evaluation
/// across multiple `astro_expert_cache` tables before a forward pass begins.
pub struct PendingSingleExpertViews {
    gate: SingleExpertProjectionView,
    up: SingleExpertProjectionView,
    down: SingleExpertProjectionView,
}

impl PendingSingleExpertViews {
    /// Appends only the 9 1-expert view slice arrays (when the caller already
    /// includes the source projection arrays in the same batched evaluation).
    pub fn append_view_arrays<'a>(&'a self, evaluation_arrays: &mut Vec<&'a MlxArray>) {
        for view in [&self.gate, &self.up, &self.down] {
            evaluation_arrays.extend([&view.packed_weight, &view.scales, &view.biases]);
        }
    }

    /// Appends the source and 1-expert view arrays that must be evaluated
    /// before checking row contiguity and installing the views.
    pub fn append_evaluation_arrays<'a>(
        &'a self,
        gate_projection: &'a Qwen3_5AffineWeights,
        up_projection: &'a Qwen3_5AffineWeights,
        down_projection: &'a Qwen3_5AffineWeights,
        evaluation_arrays: &mut Vec<&'a MlxArray>,
    ) {
        for projection in [gate_projection, up_projection, down_projection] {
            if let Some(quantized) = projection.as_quantized() {
                evaluation_arrays.extend([
                    quantized.packed_weight,
                    quantized.scales,
                    quantized.biases,
                ]);
            }
        }
        self.append_view_arrays(evaluation_arrays);
    }

    /// Validates row contiguity after batched evaluation and converts into
    /// ready-to-bind [`FusedMoeSingleExpertViews`].
    pub fn into_evaluated_views(
        self,
        gate_projection: &Qwen3_5AffineWeights,
        up_projection: &Qwen3_5AffineWeights,
        down_projection: &Qwen3_5AffineWeights,
    ) -> Result<Option<FusedMoeSingleExpertViews>, MlxRuntimeError> {
        let mut checked_arrays = Vec::with_capacity(18);
        self.append_evaluation_arrays(
            gate_projection,
            up_projection,
            down_projection,
            &mut checked_arrays,
        );
        for evaluated_array in checked_arrays {
            if !evaluated_array.is_row_contiguous()? {
                return Ok(None);
            }
        }
        Ok(Some(FusedMoeSingleExpertViews {
            gate: self.gate,
            up: self.up,
            down: self.down,
        }))
    }
}

/// Builds lazy 1-expert offset-0 slices without evaluating them so callers can
/// batch the evaluation across every unpopulated `astro_expert_cache` table
/// before building a decode or verify graph.
pub fn prepare_single_expert_view_slices(
    runtime: &MlxRuntime,
    gate_projection: &Qwen3_5AffineWeights,
    up_projection: &Qwen3_5AffineWeights,
    down_projection: &Qwen3_5AffineWeights,
) -> Result<Option<PendingSingleExpertViews>, MlxRuntimeError> {
    let (Some(gate_quantized), Some(up_quantized), Some(down_quantized)) = (
        validated_3d_supported_quantized(gate_projection),
        validated_3d_supported_quantized(up_projection),
        validated_3d_supported_quantized(down_projection),
    ) else {
        return Ok(None);
    };
    Ok(Some(PendingSingleExpertViews {
        gate: slice_single_expert_projection(runtime, &gate_quantized)?,
        up: slice_single_expert_projection(runtime, &up_quantized)?,
        down: slice_single_expert_projection(runtime, &down_quantized)?,
    }))
}

/// Builds and evaluates 1-expert offset-0 views for all three affine routed
/// projections of a page, or returns `Ok(None)` if any projection is not
/// row-contiguous 3D affine quantized.
///
/// Validates shapes and quantization metadata before slicing, then evaluates
/// all 9 source tensors and 9 1-expert views in a single batched `eval` before
/// checking `is_row_contiguous()`. Checking `is_row_contiguous()` on
/// unevaluated streamed expert arrays previously triggered 9 separate blocking
/// GPU evaluations per layer (+432 extra waits per token on 48-layer streamed
/// Flash-Next).
pub fn build_single_expert_views(
    runtime: &MlxRuntime,
    gate_projection: &Qwen3_5AffineWeights,
    up_projection: &Qwen3_5AffineWeights,
    down_projection: &Qwen3_5AffineWeights,
) -> Result<Option<FusedMoeSingleExpertViews>, MlxRuntimeError> {
    let Some(pending_views) = prepare_single_expert_view_slices(
        runtime,
        gate_projection,
        up_projection,
        down_projection,
    )?
    else {
        return Ok(None);
    };
    let mut batched_arrays = Vec::with_capacity(18);
    pending_views.append_evaluation_arrays(
        gate_projection,
        up_projection,
        down_projection,
        &mut batched_arrays,
    );
    // Evaluate all source buffers and 1-expert slices together in one wait so
    // MLX strips the Slice parent provenance without 9 per-tensor syncs.
    runtime.evaluate_arrays(&batched_arrays)?;
    pending_views.into_evaluated_views(gate_projection, up_projection, down_projection)
}

fn slice_single_expert_projection(
    runtime: &MlxRuntime,
    quantized: &crate::model_math::decoder_layer_weights::QuantizedAffineView<'_>,
) -> Result<SingleExpertProjectionView, MlxRuntimeError> {
    let packed_weight_shape = quantized.packed_weight.shape();
    Ok(SingleExpertProjectionView {
        packed_weight: slice_first_expert_3d(runtime, quantized.packed_weight)?,
        scales: slice_first_expert_3d(runtime, quantized.scales)?,
        biases: slice_first_expert_3d(runtime, quantized.biases)?,
        bits: quantized.bits,
        group_size: quantized.group_size,
        output_rows: packed_weight_shape[1],
        expert_count: packed_weight_shape[0],
    })
}

fn validated_3d_supported_quantized<'projection>(
    projection: &'projection Qwen3_5AffineWeights,
) -> Option<crate::model_math::decoder_layer_weights::QuantizedAffineView<'projection>> {
    let quantized = projection.as_quantized()?;
    if !SUPPORTED_AFFINE_BITS.contains(&quantized.bits)
        || !SUPPORTED_GROUP_SIZES.contains(&quantized.group_size)
    {
        return None;
    }
    for source_array in [quantized.packed_weight, quantized.scales, quantized.biases] {
        let shape = source_array.shape();
        if shape.len() != 3 || shape[0] <= 0 {
            return None;
        }
    }
    Some(quantized)
}

fn slice_first_expert_3d(
    runtime: &MlxRuntime,
    stacked: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let shape = stacked.shape();
    Ok(runtime.slice(stacked, &[0, 0, 0], &[1, shape[1], shape[2]], &[1, 1, 1])?)
}

pub(in crate::model_math) fn build_dispatch_plan<'a>(
    hidden_states: &MlxArray,
    moe_weights: &'a Qwen3_5MoEFeedForwardWeights,
    routed_views: &'a FusedMoeSingleExpertViews,
    top_k: i32,
) -> Option<FusedMoeDispatchPlan<'a>> {
    let activation_dtype = hidden_states.dtype();
    if !matches!(activation_dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        || !SUPPORTED_TOP_KS.contains(&top_k)
    {
        return None;
    }
    let hidden_shape = hidden_states.shape();
    let [1, row_count, hidden_width] = hidden_shape.as_slice() else {
        return None;
    };
    let (row_count, hidden_width) = (*row_count, *hidden_width);
    if !(1..=FUSED_MOE_MAX_WINDOW_ROWS).contains(&row_count) || hidden_width % 4 != 0 {
        return None;
    }
    let (routed_gate, routed_up, routed_down) =
        validate_routed_operands(routed_views, hidden_width, activation_dtype)?;
    let (shared_gate, shared_up, shared_down, shared_output_gate) =
        validate_shared_operands(moe_weights, hidden_width, activation_dtype)?;
    Some(FusedMoeDispatchPlan {
        activation_dtype,
        row_count,
        hidden_width,
        routed_intermediate_width: routed_gate.output_rows,
        shared_intermediate_width: shared_gate.output_rows,
        top_k,
        routed_gate,
        routed_up,
        routed_down,
        shared_gate,
        shared_up,
        shared_down,
        shared_output_gate,
    })
}

fn validate_routed_operands<'a>(
    routed_views: &'a FusedMoeSingleExpertViews,
    hidden_width: i32,
    activation_dtype: MlxDtype,
) -> Option<(AffineOperand<'a>, AffineOperand<'a>, AffineOperand<'a>)> {
    let routed_intermediate = routed_views.gate.output_rows;
    let has_valid_routed_geometry = routed_views.up.output_rows == routed_intermediate
        && routed_views.down.output_rows == hidden_width
        && routed_views.gate.bits == routed_views.up.bits
        && routed_views.gate.group_size == routed_views.up.group_size
        && routed_intermediate % GATE_UP_BLOCK_ROWS == 0;
    if !has_valid_routed_geometry {
        return None;
    }
    let routed_gate = operand_from_view(&routed_views.gate, hidden_width, activation_dtype, true)?;
    let routed_up = operand_from_view(&routed_views.up, hidden_width, activation_dtype, true)?;
    let routed_down = operand_from_view(
        &routed_views.down,
        routed_intermediate,
        activation_dtype,
        true,
    )?;
    (routed_gate.is_fast && routed_up.is_fast).then_some((routed_gate, routed_up, routed_down))
}

type ValidatedSharedOperands<'a> = (
    AffineOperand<'a>,
    AffineOperand<'a>,
    AffineOperand<'a>,
    AffineOperand<'a>,
);

fn validate_shared_operands<'a>(
    moe_weights: &'a Qwen3_5MoEFeedForwardWeights,
    hidden_width: i32,
    activation_dtype: MlxDtype,
) -> Option<ValidatedSharedOperands<'a>> {
    let shared_gate = operand_from_affine(
        &moe_weights.shared_expert_gate_projection,
        hidden_width,
        activation_dtype,
    )?;
    let shared_up = operand_from_affine(
        &moe_weights.shared_expert_up_projection,
        hidden_width,
        activation_dtype,
    )?;
    let shared_intermediate = shared_gate.output_rows;
    let has_valid_shared_pair = shared_up.output_rows == shared_intermediate
        && shared_gate.bits == shared_up.bits
        && shared_gate.group_size == shared_up.group_size
        && shared_gate.is_fast == shared_up.is_fast
        && shared_intermediate % GATE_UP_BLOCK_ROWS == 0;
    if !has_valid_shared_pair {
        return None;
    }
    let shared_down = operand_from_affine(
        &moe_weights.shared_expert_down_projection,
        shared_intermediate,
        activation_dtype,
    )?;
    let shared_output_gate = operand_from_affine(
        &moe_weights.shared_expert_output_gate_projection,
        hidden_width,
        activation_dtype,
    )?;
    (shared_down.output_rows == hidden_width && shared_output_gate.output_rows == 1).then_some((
        shared_gate,
        shared_up,
        shared_down,
        shared_output_gate,
    ))
}

fn operand_from_view<'a>(
    view: &'a SingleExpertProjectionView,
    input_width: i32,
    expected_dtype: MlxDtype,
    is_gathered: bool,
) -> Option<AffineOperand<'a>> {
    validate_affine_geometry(
        &view.packed_weight,
        &view.scales,
        &view.biases,
        view.bits,
        view.group_size,
        input_width,
        view.output_rows,
        expected_dtype,
        is_gathered,
    )
}

fn operand_from_affine<'a>(
    weights: &'a Qwen3_5AffineWeights,
    input_width: i32,
    expected_dtype: MlxDtype,
) -> Option<AffineOperand<'a>> {
    let quantized = weights.as_quantized()?;
    let shape = quantized.packed_weight.shape();
    if shape.len() != 2 {
        return None;
    }
    validate_affine_geometry(
        quantized.packed_weight,
        quantized.scales,
        quantized.biases,
        quantized.bits,
        quantized.group_size,
        input_width,
        shape[0],
        expected_dtype,
        false,
    )
}

fn affine_matrix_shapes_match(
    packed_weight: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    output_rows: i32,
    packed_word_columns: i32,
    scale_columns: i32,
) -> bool {
    let packed_weight_shape = packed_weight.shape();
    let scales_shape = scales.shape();
    if packed_weight_shape.len() < 2
        || scales_shape.len() != packed_weight_shape.len()
        || biases.shape() != scales_shape
    {
        return false;
    }
    let weight_matrix_dimensions = &packed_weight_shape[packed_weight_shape.len() - 2..];
    let scales_matrix_dimensions = &scales_shape[scales_shape.len() - 2..];
    weight_matrix_dimensions == [output_rows, packed_word_columns]
        && scales_matrix_dimensions == [output_rows, scale_columns]
}

#[allow(clippy::too_many_arguments)]
fn validate_affine_geometry<'a>(
    packed_weight: &'a MlxArray,
    scales: &'a MlxArray,
    biases: &'a MlxArray,
    bits: i32,
    group_size: i32,
    input_width: i32,
    output_rows: i32,
    expected_dtype: MlxDtype,
    is_gathered: bool,
) -> Option<AffineOperand<'a>> {
    let packed_bits_width = input_width.checked_mul(bits)?;
    let scalars_valid = SUPPORTED_AFFINE_BITS.contains(&bits)
        && SUPPORTED_GROUP_SIZES.contains(&group_size)
        && input_width > 0
        && output_rows > 0
        && input_width % group_size == 0
        && packed_bits_width % 32 == 0;
    let dtypes_valid = packed_weight.dtype() == MlxDtype::UInt32
        && scales.dtype() == expected_dtype
        && biases.dtype() == expected_dtype;
    if !scalars_valid || !dtypes_valid {
        return None;
    }
    if !affine_matrix_shapes_match(
        packed_weight,
        scales,
        biases,
        output_rows,
        packed_bits_width / 32,
        input_width / group_size,
    ) {
        return None;
    }
    Some(AffineOperand {
        packed_weight,
        scales,
        biases,
        bits,
        group_size,
        output_rows,
        is_fast: uses_mlx_qmv_fast_layout(input_width, output_rows, bits, is_gathered),
    })
}

/// MLX 0.32.5's one-row affine QMV dispatch rule: `K` must align to the
/// kernel's SIMD block (512 for 3/4/5-bit, 256 for 6/8-bit), and gathered QMV
/// additionally requires `N % 8 == 0`.
#[must_use]
pub const fn uses_mlx_qmv_fast_layout(
    input_width: i32,
    output_rows: i32,
    bits: i32,
    is_gathered: bool,
) -> bool {
    if bits <= 0 || input_width <= 0 || output_rows <= 0 {
        return false;
    }
    let pack_factor = if bits == 3 || bits == 5 {
        8
    } else if bits == 6 {
        4
    } else {
        32 / bits
    };
    if pack_factor <= 0 {
        return false;
    }
    let packs_per_thread = if bits > 2 { 2 } else { 1 };
    let fast_block = pack_factor * packs_per_thread * 32;
    (!is_gathered || output_rows % 8 == 0) && input_width % fast_block == 0
}

/// Exact divisor of `row_count` in `{2, 3, 4}` used to reuse shared-expert
/// weights across multiple rows in a single QMV threadgroup (`1` falls back
/// to single-row QMV). Keeping the tile `<= 4` preserves the 4-row register
/// budget while cutting 8-bit shared-expert reads 3x at `M = 6` and 4x at
/// `M = 8, 12, 16`.
#[must_use]
pub(in crate::model_math) fn shared_expert_row_tile(row_count: i32) -> i32 {
    if row_count <= 1 {
        1
    } else if row_count <= 4 {
        row_count
    } else if row_count % 4 == 0 {
        4
    } else if row_count % 3 == 0 {
        3
    } else if row_count % 2 == 0 {
        2
    } else {
        1
    }
}

/// Four output rows per simdgroup on wide multi-row verify (`M >= 8`) halves
/// `gate_up` threadgroups (8,456 -> 4,236 on Qwen 4 at `M = 8`) and halves
/// activation reloads (`-0.32 ms` GPU measured on `qwen4-dflash2-payoff`).
/// Narrower widths (`M <= 7`) stay at two rows per simdgroup because halving
/// their smaller grid (`M = 4` / `M = 6`) regressed occupancy by `+0.16..+0.33 ms`.
fn gate_up_rows_per_simdgroup(plan: &FusedMoeDispatchPlan<'_>) -> i32 {
    let multi_row_block = GATE_UP_SIMDGROUPS * GATE_UP_MULTI_ROW_ROWS_PER_SIMDGROUP;
    if plan.row_count >= 8
        && plan.routed_intermediate_width % multi_row_block == 0
        && plan.shared_intermediate_width % multi_row_block == 0
    {
        GATE_UP_MULTI_ROW_ROWS_PER_SIMDGROUP
    } else {
        GATE_UP_ROWS_PER_SIMDGROUP
    }
}

/// Row stride of the intermediate `gate_up` activation buffer: `TOPK * NI + NS`
/// SwiGLU outputs, the scalar shared-expert gate at index `TOPK * NI + NS`,
/// plus 3 padding elements (`+ 4` total) so every row starts on an 8-byte
/// boundary for `vec<T, 4>` device loads in `down_combine` and `shared_down`.
#[must_use]
pub(in crate::model_math) const fn intermediate_activation_stride(
    plan: &FusedMoeDispatchPlan<'_>,
) -> i32 {
    plan.top_k * plan.routed_intermediate_width + plan.shared_intermediate_width + 4
}

/// Output rows per simdgroup for `down_combine`: 4 rows/simdgroup at `M = 1`
/// (`-5.6%` GPU 5-bit, `-6.8%` GPU / `-11.0%` wall 4-bit) and 8 rows/simdgroup
/// at `M >= 2` (`-6.5%` to `-10.2%` GPU 5-bit, `-3.6%` to `-5.0%` 4-bit,
/// `0.00e0` bit-exact) halve threadgroups, activation loads, and barriers.
#[must_use]
pub(in crate::model_math) const fn down_combine_rows_per_simdgroup(
    plan: &FusedMoeDispatchPlan<'_>,
) -> i32 {
    if plan.row_count == 1 {
        if plan.hidden_width % 4 == 0 { 4 } else { 2 }
    } else if plan.hidden_width % 8 == 0 {
        8
    } else {
        4
    }
}

pub(in crate::model_math) fn gate_up_total_threadgroups(plan: &FusedMoeDispatchPlan<'_>) -> i32 {
    let block_rows = GATE_UP_SIMDGROUPS * gate_up_rows_per_simdgroup(plan);
    let shared_blocks_one_row = plan.shared_intermediate_width / block_rows;
    let shared_row_tile = shared_expert_row_tile(plan.row_count);
    let shared_threadgroups = (plan.row_count / shared_row_tile) * shared_blocks_one_row;
    let routed_threadgroups =
        plan.row_count * plan.top_k * (plan.routed_intermediate_width / block_rows);
    plan.row_count + shared_threadgroups + routed_threadgroups
}

pub(in crate::model_math) fn gate_up_common_template(
    plan: &FusedMoeDispatchPlan<'_>,
) -> Vec<MlxMetalKernelTemplateArgument> {
    let rows_per_simdgroup = gate_up_rows_per_simdgroup(plan);
    vec![
        dtype_arg("T", plan.activation_dtype),
        int_arg("K", plan.hidden_width),
        int_arg("NI", plan.routed_intermediate_width),
        int_arg("NS", plan.shared_intermediate_width),
        int_arg("TOPK", plan.top_k),
        int_arg("M", plan.row_count),
        int_arg("BITS_R", plan.routed_gate.bits),
        int_arg("GS_R", plan.routed_gate.group_size),
        int_arg("FAST_R", i32::from(plan.routed_gate.is_fast)),
        int_arg("BITS_S", plan.shared_gate.bits),
        int_arg("GS_S", plan.shared_gate.group_size),
        int_arg("FAST_S", i32::from(plan.shared_gate.is_fast)),
        int_arg("BITS_G", plan.shared_output_gate.bits),
        int_arg("GS_G", plan.shared_output_gate.group_size),
        int_arg("FAST_G", i32::from(plan.shared_output_gate.is_fast)),
        int_arg("NSG", GATE_UP_SIMDGROUPS),
        int_arg("RPS", rows_per_simdgroup),
    ]
}

pub(in crate::model_math) fn shared_down_template(
    plan: &FusedMoeDispatchPlan<'_>,
    simdgroups: i32,
    rows_per_simdgroup: i32,
) -> [MlxMetalKernelTemplateArgument; 11] {
    [
        dtype_arg("T", plan.activation_dtype),
        int_arg("K", plan.routed_intermediate_width),
        int_arg("KS", plan.shared_intermediate_width),
        int_arg("N", plan.hidden_width),
        int_arg("TOPK", plan.top_k),
        int_arg("M", plan.row_count),
        int_arg("BITS_S", plan.shared_down.bits),
        int_arg("GS_S", plan.shared_down.group_size),
        int_arg("FAST_S", i32::from(plan.shared_down.is_fast)),
        int_arg("NSG", simdgroups),
        int_arg("RPS", rows_per_simdgroup),
    ]
}

pub(in crate::model_math) fn down_combine_template(
    plan: &FusedMoeDispatchPlan<'_>,
    participant_count: i32,
    rows_per_simdgroup: i32,
    uses_precomputed_shared: bool,
) -> [MlxMetalKernelTemplateArgument; 15] {
    [
        dtype_arg("T", plan.activation_dtype),
        int_arg("K", plan.routed_intermediate_width),
        int_arg("KS", plan.shared_intermediate_width),
        int_arg("N", plan.hidden_width),
        int_arg("TOPK", plan.top_k),
        int_arg("M", plan.row_count),
        int_arg("BITS_R", plan.routed_down.bits),
        int_arg("GS_R", plan.routed_down.group_size),
        int_arg("FAST_R", i32::from(plan.routed_down.is_fast)),
        int_arg("BITS_S", plan.shared_down.bits),
        int_arg("GS_S", plan.shared_down.group_size),
        int_arg("FAST_S", i32::from(plan.shared_down.is_fast)),
        int_arg("NPART", participant_count),
        int_arg("RPS", rows_per_simdgroup),
        int_arg("USE_PRECOMPUTED_SHARED", i32::from(uses_precomputed_shared)),
    ]
}

pub(in crate::model_math) use model_primitives::metal_kernel_template::{
    dtype as dtype_arg, integer as int_arg,
};
