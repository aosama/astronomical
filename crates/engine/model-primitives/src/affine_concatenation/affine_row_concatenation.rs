//! Stateless row-axis concatenation of affine-quantized and unquantized 2D
//! weight matrices sharing the same input width and quantization layout.
//!
//! Aligning concatenated quantized output rows to 64 keeps MLX's tiled
//! `QuantizedMatmul` on its `aligned_N` fast path during prefill (`N = 260`
//! fell back to the unaligned path and added ~165 us per call across 80
//! hyper-connections).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Output-row alignment required to keep MLX's tiled `QuantizedMatmul` on its
/// `aligned_N` fast path during prefill.
pub const FUSED_OUTPUT_ROW_ALIGNMENT: i32 = 64;

/// Borrowed view over one MLX affine-quantized weight matrix (2D or 3D
/// stacked expert table) and its quantization parameters.
#[derive(Clone, Copy, Debug)]
pub struct QuantizedAffineSlice<'weights> {
    pub packed_weight: &'weights MlxArray,
    pub scales: &'weights MlxArray,
    pub biases: &'weights MlxArray,
    pub group_size: i32,
    pub bits: i32,
}

impl QuantizedAffineSlice<'_> {
    /// Computes `activations @ weightᵀ` on the platform's affine quantized matmul kernel.
    pub fn matmul_transposed(
        self,
        runtime: &MlxRuntime,
        activations: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        Ok(runtime.quantized_matmul_affine_on_platform(
            activations,
            self.packed_weight,
            self.scales,
            self.biases,
            true,
            self.group_size,
            self.bits,
        )?)
    }
}

/// Result of concatenating two or more matching quantized 2D weight slices
/// along output axis 0, with optional zero-padding to a multiple of 64 rows.
#[derive(Debug)]
pub struct ConcatenatedQuantizedAffineRows {
    pub packed_weight: MlxArray,
    pub scales: MlxArray,
    pub biases: MlxArray,
    pub group_size: i32,
    pub bits: i32,
    pub output_widths: Vec<i32>,
    pub added_padding_bytes: u64,
}

/// Result of concatenating two or more matching unquantized 2D weight matrices
/// along output axis 0.
#[derive(Debug)]
pub struct ConcatenatedUnquantizedRows {
    pub weight: MlxArray,
    pub output_widths: Vec<i32>,
}

struct ValidatedQuantizedParts<'weights> {
    packed_parts: Vec<&'weights MlxArray>,
    scale_parts: Vec<&'weights MlxArray>,
    bias_parts: Vec<&'weights MlxArray>,
    output_widths: Vec<i32>,
    packed_cols: i32,
    scale_cols: i32,
    dtypes: (MlxDtype, MlxDtype, MlxDtype),
    group_size: i32,
    bits: i32,
}

/// Returns the second axis length of a 2D array, or `0` for any other rank.
#[must_use]
pub fn second_axis_of(array: &MlxArray) -> i32 {
    let shape = array.shape();
    if shape.len() == 2 { shape[1] } else { 0 }
}

/// Validates that `total_rows` consists of `head_count` interleaved pairs of
/// size `head_dim` whose de-interleaved half length aligns to
/// [`FUSED_OUTPUT_ROW_ALIGNMENT`].
#[must_use]
pub fn deinterleaved_query_head_count(total_rows: i32, head_dim: i32) -> Option<i32> {
    let pair_rows = head_dim.checked_mul(2)?;
    if head_dim <= 0 || total_rows <= 0 || total_rows % pair_rows != 0 {
        return None;
    }
    let half_rows = total_rows / 2;
    if half_rows % FUSED_OUTPUT_ROW_ALIGNMENT != 0 {
        return None;
    }
    Some(total_rows / pair_rows)
}

/// Splits a 2D matrix shaped `[query_heads * 2 * head_dim, cols]` into
/// contiguous `(query_half, gate_half)` matrices shaped
/// `[query_heads * head_dim, cols]`.
pub fn deinterleave_rows_by_head_halves(
    runtime: &MlxRuntime,
    matrix: &MlxArray,
    query_heads: i32,
    head_dim: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let cols = second_axis_of(matrix);
    let grouped = runtime.reshape(matrix, &[query_heads, 2, head_dim, cols])?;
    let query_half = runtime.reshape(
        &runtime.slice(
            &grouped,
            &[0, 0, 0, 0],
            &[query_heads, 1, head_dim, cols],
            &[1, 1, 1, 1],
        )?,
        &[query_heads * head_dim, cols],
    )?;
    let gate_half = runtime.reshape(
        &runtime.slice(
            &grouped,
            &[0, 1, 0, 0],
            &[query_heads, 2, head_dim, cols],
            &[1, 1, 1, 1],
        )?,
        &[query_heads * head_dim, cols],
    )?;
    Ok((query_half, gate_half))
}

/// Concatenates two or more matching 2D affine-quantized slices along output
/// axis 0, zero-padding to [`FUSED_OUTPUT_ROW_ALIGNMENT`] rows when needed.
/// Returns `Ok(None)` if fewer than two slices are given or if any slice
/// differs in quantization parameters, column width, or dtype, or is non-positive.
pub fn concatenate_quantized_affine_rows(
    runtime: &MlxRuntime,
    slices: &[QuantizedAffineSlice<'_>],
) -> Result<Option<ConcatenatedQuantizedAffineRows>, MlxRuntimeError> {
    let Some(mut parts) = collect_matching_quantized_parts(slices) else {
        return Ok(None);
    };
    let total_rows: i32 = parts.output_widths.iter().sum();
    let padding_rows = (FUSED_OUTPUT_ROW_ALIGNMENT - (total_rows % FUSED_OUTPUT_ROW_ALIGNMENT))
        % FUSED_OUTPUT_ROW_ALIGNMENT;
    let padding_arrays = if padding_rows > 0 {
        Some((
            runtime.zeros(&[padding_rows, parts.packed_cols], parts.dtypes.0)?,
            runtime.zeros(&[padding_rows, parts.scale_cols], parts.dtypes.1)?,
            runtime.zeros(&[padding_rows, parts.scale_cols], parts.dtypes.2)?,
        ))
    } else {
        None
    };
    let mut added_padding_bytes = 0_u64;
    if let Some((pad_packed, pad_scales, pad_biases)) = padding_arrays.as_ref() {
        added_padding_bytes =
            (pad_packed.byte_count() + pad_scales.byte_count() + pad_biases.byte_count()) as u64;
        parts.packed_parts.push(pad_packed);
        parts.scale_parts.push(pad_scales);
        parts.bias_parts.push(pad_biases);
    }
    let packed_weight = runtime.concatenate_axis(&parts.packed_parts, 0)?;
    let scales = runtime.concatenate_axis(&parts.scale_parts, 0)?;
    let biases = runtime.concatenate_axis(&parts.bias_parts, 0)?;
    runtime.evaluate_arrays(&[&packed_weight, &scales, &biases])?;
    Ok(Some(ConcatenatedQuantizedAffineRows {
        packed_weight,
        scales,
        biases,
        group_size: parts.group_size,
        bits: parts.bits,
        output_widths: parts.output_widths,
        added_padding_bytes,
    }))
}

/// Concatenates two or more matching 2D unquantized weight matrices along
/// output axis 0. Returns `Ok(None)` if fewer than two matrices are given or if
/// any matrix differs in input width or dtype, or has non-positive dimensions.
pub fn concatenate_unquantized_rows(
    runtime: &MlxRuntime,
    weights: &[&MlxArray],
) -> Result<Option<ConcatenatedUnquantizedRows>, MlxRuntimeError> {
    if weights.len() < 2 {
        return Ok(None);
    }
    let expected_cols = second_axis_of(weights[0]);
    let expected_dtype = weights[0].dtype();
    let mut weight_parts = Vec::with_capacity(weights.len());
    let mut output_widths = Vec::with_capacity(weights.len());
    for weight in weights {
        if second_axis_of(weight) != expected_cols || weight.dtype() != expected_dtype {
            return Ok(None);
        }
        let rows = weight.shape().first().copied().unwrap_or(0);
        if rows <= 0 || expected_cols <= 0 {
            return Ok(None);
        }
        output_widths.push(rows);
        weight_parts.push(*weight);
    }
    let weight = runtime.concatenate_axis(&weight_parts, 0)?;
    runtime.evaluate_arrays(&[&weight])?;
    Ok(Some(ConcatenatedUnquantizedRows {
        weight,
        output_widths,
    }))
}

fn collect_matching_quantized_parts<'weights>(
    slices: &[QuantizedAffineSlice<'weights>],
) -> Option<ValidatedQuantizedParts<'weights>> {
    if slices.len() < 2 {
        return None;
    }
    let first = slices[0];
    let packed_cols = second_axis_of(first.packed_weight);
    let scale_cols = second_axis_of(first.scales);
    let dtypes = (
        first.packed_weight.dtype(),
        first.scales.dtype(),
        first.biases.dtype(),
    );
    let mut packed_parts = Vec::with_capacity(slices.len() + 1);
    let mut scale_parts = Vec::with_capacity(slices.len() + 1);
    let mut bias_parts = Vec::with_capacity(slices.len() + 1);
    let mut output_widths = Vec::with_capacity(slices.len());
    for slice in slices {
        let slice_dtypes = (
            slice.packed_weight.dtype(),
            slice.scales.dtype(),
            slice.biases.dtype(),
        );
        if slice.group_size != first.group_size
            || slice.bits != first.bits
            || second_axis_of(slice.packed_weight) != packed_cols
            || second_axis_of(slice.scales) != scale_cols
            || second_axis_of(slice.biases) != scale_cols
            || slice_dtypes != dtypes
        {
            return None;
        }
        let rows = slice.packed_weight.shape().first().copied().unwrap_or(0);
        if rows <= 0
            || packed_cols <= 0
            || slice.scales.shape().first().copied().unwrap_or(0) != rows
            || slice.biases.shape().first().copied().unwrap_or(0) != rows
        {
            return None;
        }
        output_widths.push(rows);
        packed_parts.push(slice.packed_weight);
        scale_parts.push(slice.scales);
        bias_parts.push(slice.biases);
    }
    Some(ValidatedQuantizedParts {
        packed_parts,
        scale_parts,
        bias_parts,
        output_widths,
        packed_cols,
        scale_cols,
        dtypes,
        group_size: first.group_size,
        bits: first.bits,
    })
}

#[cfg(test)]
#[path = "affine_row_concatenation_tests.rs"]
mod affine_row_concatenation_tests;
