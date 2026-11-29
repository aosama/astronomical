//! `mlx_gather_qmm` for experts packed in a floating-point format.
//!
//! The bridge's published gather is fixed to the affine format. Packs that
//! store experts as NVFP4 or MXFP8 need the format named, and NVFP4 packs
//! also carry one weight scale per expert, which MLX applies inside the
//! gather on the GPU.

use std::ffi::CStr;

use mlx_bridge::check_status;
use mlx_bridge::{MlxArray, MlxBindingsContext, MlxCError, raw};

/// How a stack of packed experts is encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedExpertFormat {
    mode: &'static CStr,
    group_size: i32,
    bits: i32,
}

impl PackedExpertFormat {
    /// Four-bit codes in groups of sixteen, with one scale per expert.
    pub const NVFP4: Self = Self {
        mode: c"nvfp4",
        group_size: 16,
        bits: 4,
    };

    /// Eight-bit codes in groups of thirty-two, with no per-expert scale.
    pub const MXFP8: Self = Self {
        mode: c"mxfp8",
        group_size: 32,
        bits: 8,
    };
}

/// One projection of every expert of a layer, still packed.
#[derive(Clone, Copy)]
pub struct PackedExpertStack<'weights> {
    pub quantized_weights: &'weights MlxArray,
    pub scales: &'weights MlxArray,
    /// One entry per expert. Only NVFP4 stacks have it.
    pub per_expert_scale: Option<&'weights MlxArray>,
    pub format: PackedExpertFormat,
}

/// Multiplies each activation row by the expert its index names.
///
/// `activations` is `[rows, 1, input_width]` and `expert_indices` is
/// `[rows]`; the product is `[rows, 1, output_width]`. Pass
/// `indices_are_sorted` only when `expert_indices` ascends: MLX then runs
/// each expert's rows as one matrix product, which is what makes a prompt
/// chunk affordable.
pub fn gather_packed_expert_matmul(
    context: &MlxBindingsContext,
    activations: &MlxArray,
    expert_stack: PackedExpertStack<'_>,
    expert_indices: &MlxArray,
    indices_are_sorted: bool,
) -> Result<MlxArray, MlxCError> {
    let mut product = MlxArray::empty();
    let per_expert_scale = match expert_stack.per_expert_scale {
        Some(scale) => scale.raw(),
        None => MlxArray::empty_raw(),
    };
    // SAFETY: Every input array and the stream are live for this
    // graph-building call, the mode is a static C string, and `product` is
    // uniquely writable.
    let status = unsafe {
        raw::mlx_gather_qmm(
            product.raw_mut(),
            activations.raw(),
            expert_stack.quantized_weights.raw(),
            expert_stack.scales.raw(),
            MlxArray::empty_raw(),
            MlxArray::empty_raw(),
            expert_indices.raw(),
            true,
            required_int(expert_stack.format.group_size),
            required_int(expert_stack.format.bits),
            expert_stack.format.mode.as_ptr(),
            per_expert_scale,
            indices_are_sorted,
            context.stream().raw(),
        )
    };
    check_status(status, "gather packed experts")?;
    product.require_populated("gather packed experts")?;
    Ok(product)
}

fn required_int(value: i32) -> raw::mlx_optional_int {
    raw::mlx_optional_int {
        value,
        has_value: true,
    }
}
