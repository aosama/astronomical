//! Stateless quantized and unquantized matrix row concatenation with
//! 64-row alignment padding for MLX's tiled `QuantizedMatmul` fast path.

#[cfg(feature = "direct-mlx")]
mod affine_row_concatenation;

#[cfg(feature = "direct-mlx")]
pub use affine_row_concatenation::{
    ConcatenatedQuantizedAffineRows, ConcatenatedUnquantizedRows, FUSED_OUTPUT_ROW_ALIGNMENT,
    QuantizedAffineSlice, concatenate_quantized_affine_rows, concatenate_unquantized_rows,
    second_axis_of,
};
