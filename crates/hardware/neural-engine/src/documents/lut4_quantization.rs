//! Fast, deterministic 1D weighted-histogram Lloyd-Max (k-means) palettizer
//! for output-channel-grouped CoreML8 `constexpr_lut_to_dense` weights
//! (issues #3690, #3783).
//!
//! # Why Output-Grouped 1D Lloyd-Max LUTs
//!
//! - **ANE placement rule (#3480):** Input-channel LUT grouping (`lut_shape[1] > 1`)
//!   falls off ANE (`off_ane > 0`), whereas output-channel-only grouping
//!   (`lut_shape = [output_channels / rows_per_table, 1, 1, 1, 2^bits, 1]`) stays
//!   **100% ANE-resident (`off_ane == 0`)** across Apple Silicon M1–M6.
//! - **Fidelity vs. uniform min-max:** Continuous neural weights follow heavy-tailed
//!   bell distributions; uniform min-max wastes most of its 16 entries on sparse
//!   outliers, whereas 1D Lloyd-Max concentrates centroids in the dense core
//!   (`~4x` lower MSE / `>= 0.995` per-matrix cosine at 4 bits).
//! - **Speed:** Building a `1,024`-bin weighted histogram per output group makes
//!   quantizing an entire 27-layer (`428M`-parameter) ViT take `< 1 s` in release
//!   mode, compared to hours for `O(U^2)` agglomerative clustering.

use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_compression::{LutWeightSpec, SubByteLutBits};
use crate::weights::half_precision::{f16_bits_to_f32, f32_to_f16_bits};

/// Default number of output rows sharing one LUT palette on ANE.
/// Grouping `32` rows per table keeps `lut` metadata tiny (`~0.1%` overhead),
/// divides every 64-aligned projection width cleanly, and avoids the `~14x`
/// per-row LUT dispatch cliff measured at `rows_per_table = 1`.
pub const DEFAULT_LUT_ROWS_PER_TABLE: usize = 32;

const HISTOGRAM_BIN_COUNT: usize = 2_048;
const LLOYD_MAX_ITERATIONS: usize = 24;

/// Output-channel-grouped palettized weight tensor ready for
/// `MilGraph::lut_to_dense_weight`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputGroupedLutWeights {
    pub indices: Vec<u8>,
    pub lut_fp16: Vec<u16>,
    pub group_count: usize,
    pub rows_per_table: usize,
    pub code_bits: SubByteLutBits,
}

/// Resolves the largest divisor of `output_channels` not exceeding
/// `requested_rows_per_table` (falling back to `1` when `output_channels` is
/// prime or `requested_rows_per_table == 0`).
#[must_use]
pub fn effective_rows_per_table(output_channels: usize, requested_rows_per_table: usize) -> usize {
    if output_channels == 0 {
        return 0;
    }
    let upper = requested_rows_per_table.clamp(1, output_channels);
    if output_channels.is_multiple_of(upper) {
        return upper;
    }
    for candidate in (1..upper).rev() {
        if output_channels.is_multiple_of(candidate) {
            return candidate;
        }
    }
    1
}

/// Quantizes a row-major `[output_channels, input_channels]` f32 weight matrix
/// into output-channel-grouped `constexpr_lut_to_dense` palettes using
/// weighted-histogram 1D Lloyd-Max k-means.
pub fn quantize_output_grouped_lut(
    weights_f32: &[f32],
    output_channels: usize,
    input_channels: usize,
    code_bits: SubByteLutBits,
    requested_rows_per_table: usize,
) -> Result<OutputGroupedLutWeights, &'static str> {
    let expected_len = output_channels
        .checked_mul(input_channels)
        .ok_or("LUT weight element count overflowed")?;
    if output_channels == 0 || input_channels == 0 || weights_f32.len() != expected_len {
        return Err("LUT weight length does not match [output_channels, input_channels]");
    }
    let rows_per_table = effective_rows_per_table(output_channels, requested_rows_per_table);
    let group_count = output_channels / rows_per_table;
    let entry_count = code_bits.entry_count();
    let elements_per_group = rows_per_table * input_channels;

    let mut indices = Vec::with_capacity(expected_len);
    let mut lut_fp16 = Vec::with_capacity(group_count * entry_count);
    let mut bin_counts = vec![0_u64; HISTOGRAM_BIN_COUNT];
    let mut bin_sums = vec![0.0_f64; HISTOGRAM_BIN_COUNT];

    for group_slice in weights_f32.chunks_exact(elements_per_group) {
        let centroids_fp16 =
            fit_group_centroids_fp16(group_slice, entry_count, &mut bin_counts, &mut bin_sums);
        lut_fp16.extend_from_slice(&centroids_fp16);
        assign_nearest_sorted_centroids(group_slice, &centroids_fp16, &mut indices);
    }

    Ok(OutputGroupedLutWeights {
        indices,
        lut_fp16,
        group_count,
        rows_per_table,
        code_bits,
    })
}

/// Quantizes `[output_channels, input_channels]` f32 weights via 1D Lloyd-Max
/// and emits the corresponding output-grouped `constexpr_lut_to_dense` weight
/// node onto `graph`.
pub fn emit_output_grouped_lut_weight(
    graph: &mut MilGraph,
    weights_f32: &[f32],
    output_channels: usize,
    input_channels: usize,
    code_bits: SubByteLutBits,
    requested_rows_per_table: usize,
) -> Result<GraphValue, Result<MilGraphError, &'static str>> {
    let quantized = quantize_output_grouped_lut(
        weights_f32,
        output_channels,
        input_channels,
        code_bits,
        requested_rows_per_table,
    )
    .map_err(Err)?;
    let indices_dims = [output_channels, input_channels, 1, 1];
    let lut_dims = [quantized.group_count, 1, 1, 1, code_bits.entry_count(), 1];
    graph
        .lut_to_dense_weight(&LutWeightSpec {
            indices_dimensions: &indices_dims,
            indices: &quantized.indices,
            code_bits,
            lut_dimensions: &lut_dims,
            lut_fp16: &quantized.lut_fp16,
            vector_axis: None,
        })
        .map_err(Ok)
}

fn fit_group_centroids_fp16(
    values: &[f32],
    entry_count: usize,
    bin_counts: &mut [u64],
    bin_sums: &mut [f64],
) -> Vec<u16> {
    let (min_val, max_val) = finite_min_max(values);
    let span = max_val - min_val;
    if !span.is_finite() || span <= 1e-12 {
        let constant_bits = f32_to_f16_bits(if min_val.is_finite() { min_val } else { 0.0 });
        return vec![constant_bits; entry_count];
    }

    bin_counts.fill(0);
    bin_sums.fill(0.0);
    let bin_scale = ((HISTOGRAM_BIN_COUNT - 1) as f64) / (span as f64);
    let min_f64 = min_val as f64;
    let mut total_count = 0_u64;
    for &value in values {
        let clamped = if value.is_finite() { value } else { 0.0 } as f64;
        let bin = (((clamped - min_f64) * bin_scale).round() as isize)
            .clamp(0, (HISTOGRAM_BIN_COUNT - 1) as isize) as usize;
        bin_counts[bin] += 1;
        bin_sums[bin] += clamped;
        total_count += 1;
    }

    let mut active_bins: Vec<(f64, u64, f64)> = Vec::with_capacity(HISTOGRAM_BIN_COUNT);
    for bin_index in 0..HISTOGRAM_BIN_COUNT {
        let count = bin_counts[bin_index];
        if count > 0 {
            let sum = bin_sums[bin_index];
            active_bins.push((sum / (count as f64), count, sum));
        }
    }
    let _ = total_count;

    let mut centroids = initialize_max_sse_centroids(&active_bins, entry_count);
    run_lloyd_max_iterations(&active_bins, &mut centroids);

    // Round to FP16 and enforce monotonic order so binary search on midpoints
    // is exact for the actual FP16 values that ANE decodes.
    let mut centroids_fp16: Vec<f16_sorted_key> = centroids
        .into_iter()
        .map(|center| {
            let bits = f32_to_f16_bits(center as f32);
            (f16_bits_to_f32(bits), bits)
        })
        .collect();
    centroids_fp16.sort_by(|left, right| left.0.total_cmp(&right.0));
    centroids_fp16.into_iter().map(|(_, bits)| bits).collect()
}

#[allow(non_camel_case_types)]
type f16_sorted_key = (f32, u16);

/// Seeds `entry_count` sorted centroids by iteratively splitting the cluster
/// with the largest weighted sum-of-squared-errors (1D bisecting k-means).
/// Unlike uniform quantiles, this automatically allocates a centroid to any
/// high-energy outlier while concentrating the remaining centroids in the dense
/// weight core.
fn initialize_max_sse_centroids(active_bins: &[(f64, u64, f64)], entry_count: usize) -> Vec<f64> {
    if active_bins.is_empty() {
        return vec![0.0; entry_count];
    }
    let first_mean = active_bins[0].0;
    if active_bins.len() <= entry_count {
        let mut centroids: Vec<f64> = active_bins.iter().map(|&(mean, _, _)| mean).collect();
        let last_mean = *centroids.last().unwrap_or(&first_mean);
        centroids.resize(entry_count, last_mean);
        return centroids;
    }

    // Represent each cluster as a contiguous bin range `[start, end)` in sorted
    // `active_bins` along with its mean and SSE.
    let mut ranges: Vec<(usize, usize, f64, f64)> = Vec::with_capacity(entry_count);
    let (mean, sse) = bin_range_mean_and_sse(active_bins, 0, active_bins.len());
    ranges.push((0, active_bins.len(), mean, sse));

    while ranges.len() < entry_count {
        let Some((worst_index, &(start, end, center, _))) = ranges
            .iter()
            .enumerate()
            .filter(|(_, (s, e, _, _))| e - s >= 2)
            .max_by(|(_, a), (_, b)| a.3.total_cmp(&b.3))
        else {
            break;
        };
        // Split at the first bin strictly above the cluster mean, ensuring both
        // halves are non-empty.
        let split_at = active_bins[start..end]
            .partition_point(|&(bin_mean, _, _)| bin_mean <= center)
            .clamp(1, (end - start) - 1)
            + start;
        let (left_mean, left_sse) = bin_range_mean_and_sse(active_bins, start, split_at);
        let (right_mean, right_sse) = bin_range_mean_and_sse(active_bins, split_at, end);
        ranges[worst_index] = (start, split_at, left_mean, left_sse);
        ranges.insert(worst_index + 1, (split_at, end, right_mean, right_sse));
    }

    let mut centroids: Vec<f64> = ranges.into_iter().map(|(_, _, mean, _)| mean).collect();
    let last_mean = *centroids.last().unwrap_or(&first_mean);
    centroids.resize(entry_count, last_mean);
    centroids
}

fn bin_range_mean_and_sse(active_bins: &[(f64, u64, f64)], start: usize, end: usize) -> (f64, f64) {
    let mut total_count = 0_u64;
    let mut total_sum = 0.0_f64;
    for &(_, count, sum) in &active_bins[start..end] {
        total_count += count;
        total_sum += sum;
    }
    if total_count == 0 {
        return (0.0, 0.0);
    }
    let mean = total_sum / (total_count as f64);
    let mut sse = 0.0_f64;
    for &(bin_mean, count, _) in &active_bins[start..end] {
        let diff = bin_mean - mean;
        sse += (count as f64) * diff * diff;
    }
    (mean, sse)
}

fn run_lloyd_max_iterations(active_bins: &[(f64, u64, f64)], centroids: &mut [f64]) {
    let entry_count = centroids.len();
    if entry_count <= 1 || active_bins.is_empty() {
        return;
    }
    let mut cluster_counts = vec![0_u64; entry_count];
    let mut cluster_sums = vec![0.0_f64; entry_count];

    for _ in 0..LLOYD_MAX_ITERATIONS {
        cluster_counts.fill(0);
        cluster_sums.fill(0.0);
        let mut cluster_index = 0_usize;
        for &(bin_mean, bin_count, bin_sum) in active_bins {
            while cluster_index + 1 < entry_count
                && bin_mean > 0.5 * (centroids[cluster_index] + centroids[cluster_index + 1])
            {
                cluster_index += 1;
            }
            cluster_counts[cluster_index] += bin_count;
            cluster_sums[cluster_index] += bin_sum;
        }
        let mut max_shift = 0.0_f64;
        for index in 0..entry_count {
            if cluster_counts[index] > 0 {
                let updated = cluster_sums[index] / (cluster_counts[index] as f64);
                let shift = (updated - centroids[index]).abs();
                if shift > max_shift {
                    max_shift = shift;
                }
                centroids[index] = updated;
            }
        }
        if max_shift < 1e-7 {
            break;
        }
    }
}

fn assign_nearest_sorted_centroids(
    values: &[f32],
    centroids_fp16: &[u16],
    out_indices: &mut Vec<u8>,
) {
    let entry_count = centroids_fp16.len();
    debug_assert!((2..=256).contains(&entry_count));
    let mut midpoints = [0.0_f32; 255];
    let midpoint_count = entry_count - 1;
    for index in 0..midpoint_count {
        let low = f16_bits_to_f32(centroids_fp16[index]);
        let high = f16_bits_to_f32(centroids_fp16[index + 1]);
        midpoints[index] = 0.5 * (low + high);
    }
    let active_midpoints = &midpoints[..midpoint_count];
    for &raw_value in values {
        let value = if raw_value.is_finite() {
            raw_value
        } else {
            0.0
        };
        let mut low = 0_usize;
        let mut high = midpoint_count;
        while low < high {
            let mid = (low + high) >> 1;
            if value > active_midpoints[mid] {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        out_indices.push(low as u8);
    }
}

fn finite_min_max(values: &[f32]) -> (f32, f32) {
    let mut min_val = f32::INFINITY;
    let mut max_val = f32::NEG_INFINITY;
    for &value in values {
        if !value.is_finite() {
            continue;
        }
        if value < min_val {
            min_val = value;
        }
        if value > max_val {
            max_val = value;
        }
    }
    if min_val > max_val {
        (0.0, 0.0)
    } else {
        (min_val, max_val)
    }
}

#[cfg(test)]
#[path = "lut4_quantization_tests.rs"]
mod tests;
