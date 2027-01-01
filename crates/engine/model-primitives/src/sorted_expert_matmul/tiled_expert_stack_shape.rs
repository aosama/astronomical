//! Shape, bit-width, and quantization group-size resolution for tiled
//! sorted-expert stacks (`group_size == 64` across [`TILED_WEIGHT_BITS`], plus
//! `group_size == 32` for uniform 4-bit stacks).

use mlx_bridge::{MlxArray, MlxDtype};

use super::sorted_expert_quantized_matmul::{
    ExpertStack, SortedExpertProjectionError, unsupported,
};
use super::tiled_expert_projection::{TILE_COLUMNS, TILED_WEIGHT_BITS};

/// Weight steps are 64 values deep (one group-64 block or two group-32 blocks).
const STEP_DEPTH: i32 = 64;
/// Quantization group sizes the tiled kernels accept (`64` across all
/// [`TILED_WEIGHT_BITS`], and `32` on uniform 4-bit stacks).
const SUPPORTED_GROUP_SIZES: [i32; 2] = [64, 32];

/// The shape, bit width, and quantization group size of an expert stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TiledStackShape {
    pub(super) expert_count: i32,
    pub(super) output_width: i32,
    pub(super) input_width: i32,
    pub(super) weight_bits: i32,
    pub(super) group_size: i32,
}

pub(super) const fn supports_width_and_group_size(weight_bits: i32, group_size: i32) -> bool {
    (group_size == 64 && matches!(weight_bits, 2 | 4 | 5 | 6 | 8))
        || (group_size == 32 && weight_bits == 4)
}

pub(super) fn activation_input_width(
    rows: &MlxArray,
    what_they_are: &str,
) -> Result<i32, SortedExpertProjectionError> {
    let shape = rows.shape();
    match shape.split_last() {
        Some((&input_width, _)) if rows.dtype() == MlxDtype::BFloat16 && input_width > 0 => {
            Ok(input_width)
        }
        _ => Err(unsupported(format!(
            "{what_they_are} are {:?} {shape:?}, expected bf16 rows with a positive input width",
            rows.dtype()
        ))),
    }
}

pub(super) const fn optional_4bit_group_size(weight_bits: i32, group_size: i32) -> Option<i32> {
    if weight_bits == 4 {
        Some(group_size)
    } else {
        None
    }
}

pub(super) const fn optional_pair_4bit_group_size(
    gate_bits: i32,
    up_bits: i32,
    group_size: i32,
) -> Option<i32> {
    if gate_bits == 4 && up_bits == 4 {
        Some(group_size)
    } else {
        None
    }
}

pub(super) fn paired_gate_up_shapes(
    gate: &ExpertStack<'_>,
    up: &ExpertStack<'_>,
    token_rows: &MlxArray,
) -> Result<(TiledStackShape, TiledStackShape), SortedExpertProjectionError> {
    let input_width = activation_input_width(token_rows, "token rows")?;
    let gate_shape = tiled_stack_shape(gate, input_width)?;
    let up_shape = tiled_stack_shape(up, input_width)?;
    let dimensions_match = (
        gate_shape.expert_count,
        gate_shape.output_width,
        gate_shape.input_width,
    ) == (
        up_shape.expert_count,
        up_shape.output_width,
        up_shape.input_width,
    );
    if !dimensions_match {
        return Err(unsupported(
            "the gate and up stacks differ in shape".to_owned(),
        ));
    }
    if gate_shape.group_size != up_shape.group_size {
        return Err(unsupported(format!(
            "the gate (group-{}) and up (group-{}) stacks differ in quantization group size",
            gate_shape.group_size, up_shape.group_size
        )));
    }
    Ok((gate_shape, up_shape))
}

/// Resolves a stack's shape, bit width, and quantization group size (`64` for
/// all [`TILED_WEIGHT_BITS`], or `32` for 4-bit stacks). A 2-bit group-64 stack
/// of width `2 * K` and a 4-bit group-32 stack of width `K` share identical
/// `[E, N, words]` and `[E, N, groups]` shapes (128 packed bits per scale
/// group), so `input_width` is anchored from the activation rows first.
pub(super) fn tiled_stack_shape_for_rows(
    experts: &ExpertStack<'_>,
    rows: &MlxArray,
) -> Result<TiledStackShape, SortedExpertProjectionError> {
    let input_width = activation_input_width(rows, "rows")?;
    tiled_stack_shape(experts, input_width)
}

pub(super) fn tiled_stack_shape(
    experts: &ExpertStack<'_>,
    input_width: i32,
) -> Result<TiledStackShape, SortedExpertProjectionError> {
    let dtypes = (
        experts.packed_weight.dtype(),
        experts.scales.dtype(),
        experts.biases.dtype(),
    );
    resolve_tiled_stack_shape(
        &experts.packed_weight.shape(),
        &experts.scales.shape(),
        &experts.biases.shape(),
        dtypes,
        input_width,
    )
}

pub(super) fn resolve_tiled_stack_shape(
    weight_shape: &[i32],
    scale_shape: &[i32],
    biases_shape: &[i32],
    (weight_dtype, scale_dtype, biases_dtype): (MlxDtype, MlxDtype, MlxDtype),
    input_width: i32,
) -> Result<TiledStackShape, SortedExpertProjectionError> {
    let (&[expert_count, output_width, packed_words], &[scale_experts, scale_rows, groups]) =
        (weight_shape, scale_shape)
    else {
        return Err(unsupported(format!(
            "weight {weight_shape:?} and scales {scale_shape:?}: expected [experts, output, words] and [experts, output, groups]"
        )));
    };
    let metadata_matches = weight_dtype == MlxDtype::UInt32
        && scale_dtype == MlxDtype::BFloat16
        && biases_dtype == MlxDtype::BFloat16
        && input_width > 0
        && groups > 0
        && (scale_experts, scale_rows) == (expert_count, output_width)
        && biases_shape == scale_shape;
    let matching_quantization = SUPPORTED_GROUP_SIZES
        .into_iter()
        .filter(|group_size| groups * group_size == input_width)
        .find_map(|group_size| {
            TILED_WEIGHT_BITS
                .into_iter()
                .find(|bits| {
                    packed_words * 32 == (groups * group_size) * bits
                        && supports_width_and_group_size(*bits, group_size)
                })
                .map(|weight_bits| (weight_bits, group_size))
        });
    let (true, Some((weight_bits, group_size))) = (metadata_matches, matching_quantization) else {
        return Err(unsupported(format!(
            "weight {weight_shape:?} {weight_dtype:?}, scales {scale_shape:?} {scale_dtype:?} for input width {input_width}: the tiled kernels read group-64 stacks of widths {TILED_WEIGHT_BITS:?} and 4-bit group-32 stacks with bf16 scales"
        )));
    };
    Ok(TiledStackShape {
        expert_count,
        output_width,
        input_width,
        weight_bits,
        group_size,
    })
}

/// Refuses widths the tiles cannot cover exactly: `weight_rows` (2 x output
/// for a paired gate/up) a multiple of 64 and the input a positive multiple
/// of the 64-deep step.
pub(super) fn check_tileable(
    weight_rows: i32,
    input_width: i32,
) -> Result<(), SortedExpertProjectionError> {
    if weight_rows <= 0
        || weight_rows % TILE_COLUMNS != 0
        || input_width <= 0
        || input_width % STEP_DEPTH != 0
    {
        return Err(unsupported(format!(
            "{weight_rows} weight rows and {input_width} inputs: the tiled kernels need multiples of 64"
        )));
    }
    Ok(())
}
