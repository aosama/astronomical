//! Stateless quantized and unquantized matrix row concatenation with
//! 64-row alignment padding for MLX's tiled `QuantizedMatmul` fast path.

#[cfg(feature = "direct-mlx")]
mod affine_row_concatenation;
#[cfg(feature = "direct-mlx")]
mod affine_weights;
mod fused_layouts;

#[cfg(feature = "direct-mlx")]
pub use affine_row_concatenation::{
    ConcatenatedQuantizedAffineRows, ConcatenatedUnquantizedRows, FUSED_OUTPUT_ROW_ALIGNMENT,
    QuantizedAffineSlice, concatenate_quantized_affine_rows, concatenate_unquantized_rows,
    deinterleave_rows_by_head_halves, deinterleaved_query_head_count, second_axis_of,
};
#[cfg(feature = "direct-mlx")]
pub use affine_weights::{AffineWeightView, OwnedAffineWeights, concatenate_affine_weight_views};
pub use fused_layouts::{
    FusedFullAttentionQkvLayout, FusedLinearAttentionLayout, FusedProjectionCounts,
};
