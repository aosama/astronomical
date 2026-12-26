//! Weighted rank-1 row and input-block scale factorization for sub-byte
//! (`uint2` / `uint3` / `uint4`) shared lookup tables (issue #3543).
//!
//! Folded block-128 ternary projections store `W_{r, c} = S_{r, b} · T_{r, c}`
//! (`T_{r, c} ∈ {-1, 0, +1}`, `b = c / 128`). Across an `8 × 2,048` lookup-table
//! tile there are `128` block scales `S_{r, b}`, so lowering a plain lookup
//! table directly to `uint2` (`4` entries) or `uint3` (`8` entries) collapses
//! row-to-row and block-to-block scale variation. Factoring `S_{r, b} ≈ u_r · v_b`
//! via weighted alternating least squares concentrates residual nonzero weights
//! tightly around `±1.0` while adding only two inline fp16 channel-broadcast
//! multiplies (`[1, P, 1, 1]` and `[1, O, 1, 1]`) that consume zero `BLOBFILE`
//! slots and stay 100% on the Apple Neural Engine.

use crate::documents::model_interface::ModelDocumentError;
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

const ALS_ITERATION_COUNT: usize = 12;
const MIN_NORMAL_FP16_SCALE: f64 = 6.103_515_625e-5;
const MAX_FINITE_FP16_SCALE: f64 = 65_504.0;
const DENOMINATOR_FLOOR: f64 = 1.0e-18;

/// Per-input-channel and per-output-row fp16 scales factored out of a
/// contraction part before lookup-table quantization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredProjectionScales {
    pub input_scales_fp16: Vec<u16>,
    pub row_scales_fp16: Vec<u16>,
}

struct BlockMagnitudeGrid {
    output_channels: usize,
    block_count: usize,
    magnitudes: Vec<f64>,
    nonzero_counts: Vec<f64>,
}

/// Computes weighted rank-1 `fp16` row and input-channel scales for
/// `row_major_fp16` (`[output_channels][input_channels]`) grouped into
/// `block_input_columns`-wide blocks, along with the normalized `fp16` residual
/// weights ready for [`super::shared_lookup_tables::SharedLookupTables`].
pub fn factor_and_normalize_fp16_weights(
    row_major_fp16: &[u16],
    output_channels: usize,
    input_channels: usize,
    block_input_columns: usize,
) -> Result<(Vec<u16>, FactoredProjectionScales), ModelDocumentError> {
    validate_factorization_shape(
        row_major_fp16.len(),
        output_channels,
        input_channels,
        block_input_columns,
    )?;
    let block_width = effective_block_width(input_channels, block_input_columns);
    let grid =
        summarize_block_magnitudes(row_major_fp16, output_channels, input_channels, block_width);
    let (row_scales_f64, block_scales_f64) = solve_weighted_rank_one_als(&grid);
    let scales = build_fp16_projection_scales(
        &row_scales_f64,
        &block_scales_f64,
        block_width,
        input_channels,
    );
    let normalized_fp16 =
        normalize_weights_by_fp16_scales(row_major_fp16, output_channels, input_channels, &scales);
    Ok((normalized_fp16, scales))
}

fn validate_factorization_shape(
    weight_count: usize,
    output_channels: usize,
    input_channels: usize,
    block_input_columns: usize,
) -> Result<(), ModelDocumentError> {
    let expected_count = output_channels.saturating_mul(input_channels);
    if weight_count != expected_count || expected_count == 0 || block_input_columns == 0 {
        return Err(ModelDocumentError::WeightCountMismatch {
            expected: expected_count.max(1),
            actual: weight_count,
        });
    }
    Ok(())
}

fn effective_block_width(input_channels: usize, requested_block_columns: usize) -> usize {
    if input_channels.is_multiple_of(requested_block_columns) {
        requested_block_columns
    } else {
        input_channels
    }
}

fn summarize_block_magnitudes(
    row_major_fp16: &[u16],
    output_channels: usize,
    input_channels: usize,
    block_input_columns: usize,
) -> BlockMagnitudeGrid {
    let block_count = input_channels / block_input_columns;
    let total_blocks = output_channels * block_count;
    let mut magnitudes = vec![0.0_f64; total_blocks];
    let mut nonzero_counts = vec![0.0_f64; total_blocks];

    for (row_index, row_slice) in row_major_fp16.chunks_exact(input_channels).enumerate() {
        for (block_index, block_slice) in row_slice.chunks_exact(block_input_columns).enumerate() {
            let cell_index = row_index * block_count + block_index;
            let (mean_magnitude, count) = block_mean_nonzero_magnitude(block_slice);
            magnitudes[cell_index] = mean_magnitude;
            nonzero_counts[cell_index] = count;
        }
    }

    BlockMagnitudeGrid {
        output_channels,
        block_count,
        magnitudes,
        nonzero_counts,
    }
}

fn block_mean_nonzero_magnitude(block_fp16: &[u16]) -> (f64, f64) {
    let mut sum_magnitude = 0.0_f64;
    let mut count = 0_u32;
    for &fp16_bits in block_fp16 {
        let magnitude = f64::from(f16_bits_to_f32(fp16_bits).abs());
        if magnitude > 0.0 {
            sum_magnitude += magnitude;
            count += 1;
        }
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    let count_f64 = f64::from(count);
    (sum_magnitude / count_f64, count_f64)
}

fn solve_weighted_rank_one_als(grid: &BlockMagnitudeGrid) -> (Vec<f64>, Vec<f64>) {
    let mut row_scales = vec![1.0_f64; grid.output_channels];
    let mut block_scales = vec![1.0_f64; grid.block_count];

    for _iteration in 0..ALS_ITERATION_COUNT {
        update_row_scales(grid, &block_scales, &mut row_scales);
        update_block_scales(grid, &row_scales, &mut block_scales);
        normalize_block_scale_gauge(&mut row_scales, &mut block_scales);
    }
    (row_scales, block_scales)
}

fn update_row_scales(grid: &BlockMagnitudeGrid, block_scales: &[f64], row_scales: &mut [f64]) {
    for (row_index, row_scale) in row_scales.iter_mut().enumerate() {
        let row_offset = row_index * grid.block_count;
        let mut numerator = 0.0_f64;
        let mut denominator = 0.0_f64;
        for (block_index, &col_scale) in block_scales.iter().enumerate() {
            let weight = grid.nonzero_counts[row_offset + block_index];
            let target = grid.magnitudes[row_offset + block_index];
            numerator += weight * target * col_scale;
            denominator += weight * col_scale * col_scale;
        }
        *row_scale = if denominator > DENOMINATOR_FLOOR && numerator > 0.0 {
            clamp_fp16_scale(numerator / denominator)
        } else {
            1.0
        };
    }
}

fn update_block_scales(grid: &BlockMagnitudeGrid, row_scales: &[f64], block_scales: &mut [f64]) {
    for (block_index, block_scale) in block_scales.iter_mut().enumerate() {
        let mut numerator = 0.0_f64;
        let mut denominator = 0.0_f64;
        for (row_index, &r_scale) in row_scales.iter().enumerate() {
            let cell_index = row_index * grid.block_count + block_index;
            let weight = grid.nonzero_counts[cell_index];
            let target = grid.magnitudes[cell_index];
            numerator += weight * target * r_scale;
            denominator += weight * r_scale * r_scale;
        }
        *block_scale = if denominator > DENOMINATOR_FLOOR && numerator > 0.0 {
            clamp_fp16_scale(numerator / denominator)
        } else {
            1.0
        };
    }
}

/// Keeps `rms(block_scales) == 1.0` so `input_scales_fp16` never drifts into
/// fp16 subnormals while `row_scales_fp16` carries the projection's overall
/// magnitude (typically `~0.01 - 0.05` on Bonsai checkpoints).
fn normalize_block_scale_gauge(row_scales: &mut [f64], block_scales: &mut [f64]) {
    let mean_square = block_scales.iter().map(|scale| scale * scale).sum::<f64>()
        / (block_scales.len().max(1) as f64);
    let rms = mean_square.sqrt();
    if rms <= DENOMINATOR_FLOOR || !rms.is_finite() {
        return;
    }
    for block_scale in block_scales {
        *block_scale = clamp_fp16_scale(*block_scale / rms);
    }
    for row_scale in row_scales {
        *row_scale = clamp_fp16_scale(*row_scale * rms);
    }
}

fn clamp_fp16_scale(raw_scale: f64) -> f64 {
    raw_scale.clamp(MIN_NORMAL_FP16_SCALE, MAX_FINITE_FP16_SCALE)
}

fn build_fp16_projection_scales(
    row_scales_f64: &[f64],
    block_scales_f64: &[f64],
    block_input_columns: usize,
    input_channels: usize,
) -> FactoredProjectionScales {
    let mut row_scales_fp16 = Vec::with_capacity(row_scales_f64.len());
    for &row_scale in row_scales_f64 {
        row_scales_fp16.push(nonzero_fp16_scale_bits(row_scale as f32));
    }
    let mut input_scales_fp16 = Vec::with_capacity(input_channels);
    for &block_scale in block_scales_f64 {
        let scale_bits = nonzero_fp16_scale_bits(block_scale as f32);
        input_scales_fp16.extend(std::iter::repeat_n(scale_bits, block_input_columns));
    }
    FactoredProjectionScales {
        input_scales_fp16,
        row_scales_fp16,
    }
}

fn nonzero_fp16_scale_bits(candidate: f32) -> u16 {
    let bits = f32_to_f16_bits(candidate);
    if f16_bits_to_f32(bits) > 0.0 {
        bits
    } else {
        f32_to_f16_bits(1.0)
    }
}

fn normalize_weights_by_fp16_scales(
    row_major_fp16: &[u16],
    output_channels: usize,
    input_channels: usize,
    scales: &FactoredProjectionScales,
) -> Vec<u16> {
    let mut normalized = Vec::with_capacity(output_channels * input_channels);
    for (row_index, row_slice) in row_major_fp16.chunks_exact(input_channels).enumerate() {
        let row_scale = f16_bits_to_f32(scales.row_scales_fp16[row_index]);
        for (col_index, &weight_bits) in row_slice.iter().enumerate() {
            let weight = f16_bits_to_f32(weight_bits);
            if weight == 0.0 {
                normalized.push(0);
            } else {
                let col_scale = f16_bits_to_f32(scales.input_scales_fp16[col_index]);
                let residual = (weight / (row_scale * col_scale)).clamp(
                    -(MAX_FINITE_FP16_SCALE as f32),
                    MAX_FINITE_FP16_SCALE as f32,
                );
                normalized.push(f32_to_f16_bits(residual));
            }
        }
    }
    normalized
}

#[cfg(test)]
#[path = "factored_lookup_tables_tests.rs"]
mod tests;
