//! Static Apple Neural Engine structural preflight limits, SRAM working-set
//! estimation, and BLOBFILE segment-split inspection helpers (issues #3468, #3483).
//!
//! Apple's ANE compiler enforces hard structural ceilings that otherwise fail
//! late with opaque Core ML errors:
//! - Tensor rank is bounded to `0..=5` (`MAX_ANE_TENSOR_RANK`).
//! - A single MIL function accepts at most `255` total I/O and state ports
//!   (`MAX_ANE_FUNCTION_PORTS`).
//! - No single tensor axis may exceed `65,536` elements (`MAX_ANE_AXIS_EXTENT`),
//!   while pre-A16 chips (M1–M3) cap spatial/contraction axes at `16,384`
//!   (`MAX_PRE_A16_SPATIAL_AXIS_EXTENT`).
//!
//! Beyond hard compiler rejections, ANE hardware also has two performance
//! cliffs tracked statically here before invoking `ANECompilerService`:
//! - **On-chip SRAM comfort zone (`ANE_SRAM_COMFORT_BYTES = 32 MiB`)**:
//!   Stacking deep chunks at wide token buckets (such as `W = 256` across 12
//!   Bonsai-2-2B layers in `#3478`) can push concurrent live activations past
//!   ANE's ~32 MiB on-chip SRAM, spilling to DRAM and regressing prefill.
//! - **Per-segment `BLOBFILE` constant budget (`16`, or `15` with inline scalar
//!   binary ops)**: Each ANE hardware segment binds at most 16 weight-blob
//!   tensors (15 when scalar binary ops consume one constant slot); exceeding
//!   that budget forces Core ML to insert internal segment splits.
//!
//! # Zero-Recompile Runtime LoRA Architecture Note (`#3483`)
//!
//! Passing low-rank adapter matrices `(A, B)` as standard fp16 Core ML
//! `GraphFeature` inputs — `Y = conv(x, W) + alpha * (x @ A) @ B` — consumes
//! zero `BLOBFILE` segment slots and allows hot-swapping adapters at runtime
//! through normal IOSurface writes without recompiling `.mlmodelc` bundles,
//! using only public Core ML APIs.

use super::mil_graph::MilGraphError;
use crate::wire::mil_program::MilDataType;

/// Maximum tensor rank accepted by Apple's ANE compiler (`0..=5`).
pub const MAX_ANE_TENSOR_RANK: usize = 5;
/// Maximum total ports (`inputs + int32_inputs + states + outputs`) per MIL function.
pub const MAX_ANE_FUNCTION_PORTS: usize = 255;
/// Maximum single-axis extent accepted on Apple Neural Engine hardware.
pub const MAX_ANE_AXIS_EXTENT: usize = 65_536;
/// Pre-A16 (M1–M3) spatial/contraction single-axis extent ceiling.
pub const MAX_PRE_A16_SPATIAL_AXIS_EXTENT: usize = 16_384;
/// Single-tile ANE matmul MAC reference ceiling (`2^28 = 268,435,456`).
pub const SINGLE_TILE_MATMUL_MAC_CEILING: u64 = 1_u64 << 28;
/// Apple Neural Engine on-chip SRAM comfort zone (`32 MiB`).
pub const ANE_SRAM_COMFORT_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum `BLOBFILE` constant tensor references per ANE hardware segment.
pub const ANE_SEGMENT_BLOBFILE_BUDGET: usize = 16;
/// Reduced per-segment `BLOBFILE` budget when inline scalar binary ops are present.
pub const ANE_SEGMENT_BLOBFILE_BUDGET_WITH_SCALAR_OPS: usize = 15;

/// Static structural summary collected while building a [`super::mil_graph::MilGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnePreflightSummary {
    pub maximum_rank: usize,
    pub maximum_axis_extent: usize,
    pub largest_matmul_macs: u64,
    pub function_port_count: usize,
    /// Largest single activation tensor declared or emitted in the graph (bytes).
    pub largest_activation_bytes: u64,
    /// Estimated peak concurrent activation working set across any single
    /// operation's live inputs plus its output (bytes).
    pub estimated_peak_working_set_bytes: u64,
    /// Number of `BLOBFILE` constant/weight references emitted by this function.
    pub blobfile_tensor_count: usize,
    /// Whether any binary op in the graph uses a scalar operand, lowering the
    /// per-segment `BLOBFILE` budget from 16 to 15.
    pub has_scalar_binary_ops: bool,
}

impl AnePreflightSummary {
    /// Whether any tensor axis in the graph exceeds the M1–M3 `16,384` spatial cap.
    #[must_use]
    pub const fn exceeds_pre_a16_spatial_cap(self) -> bool {
        self.maximum_axis_extent > MAX_PRE_A16_SPATIAL_AXIS_EXTENT
    }

    /// Whether any single matmul exceeds the `2^28` single-tile MAC reference.
    #[must_use]
    pub const fn exceeds_single_tile_matmul_macs(self) -> bool {
        self.largest_matmul_macs > SINGLE_TILE_MATMUL_MAC_CEILING
    }

    /// Whether the estimated peak concurrent activation working set exceeds
    /// ANE's ~32 MiB on-chip SRAM comfort zone.
    #[must_use]
    pub const fn exceeds_ane_sram_comfort_zone(self) -> bool {
        self.estimated_peak_working_set_bytes > ANE_SRAM_COMFORT_BYTES
    }

    /// Effective `BLOBFILE` tensor reference budget per ANE hardware segment
    /// (`15` when inline scalar binary ops are present, `16` otherwise).
    #[must_use]
    pub const fn per_segment_blobfile_budget(self) -> usize {
        if self.has_scalar_binary_ops {
            ANE_SEGMENT_BLOBFILE_BUDGET_WITH_SCALAR_OPS
        } else {
            ANE_SEGMENT_BLOBFILE_BUDGET
        }
    }

    /// Minimum number of ANE hardware segments required to bind all `BLOBFILE`
    /// tensors emitted by this function.
    #[must_use]
    pub const fn estimated_ane_segment_count(self) -> usize {
        if self.blobfile_tensor_count == 0 {
            1
        } else {
            self.blobfile_tensor_count
                .div_ceil(self.per_segment_blobfile_budget())
        }
    }
}

/// Byte footprint of a tensor with `data_type` and `dimensions`, saturating at `u64::MAX`.
#[must_use]
pub fn tensor_byte_size(data_type: MilDataType, dimensions: &[usize]) -> u64 {
    let element_bits = mil_data_type_bit_width(data_type);
    if element_bits == 0 {
        return 0;
    }
    let mut element_count = 1_u64;
    for &extent in dimensions {
        element_count = element_count.saturating_mul(extent as u64);
    }
    element_count.saturating_mul(element_bits).div_ceil(8)
}

const fn mil_data_type_bit_width(data_type: MilDataType) -> u64 {
    match data_type {
        MilDataType::String => 0,
        MilDataType::UnsignedInt1 => 1,
        MilDataType::UnsignedInt2 => 2,
        MilDataType::UnsignedInt3 => 3,
        MilDataType::Int4 | MilDataType::UnsignedInt4 => 4,
        MilDataType::UnsignedInt6 => 6,
        MilDataType::Bool | MilDataType::Int8 | MilDataType::UnsignedInt8 => 8,
        MilDataType::Float16 => 16,
        MilDataType::Int32 => 32,
    }
}

/// Refuses tensor shapes that exceed ANE's rank (`<= 5`) or per-axis (`<= 65,536`) ceilings.
pub fn validate_tensor_shape_for_ane(
    operation: &str,
    dimensions: &[usize],
) -> Result<(), MilGraphError> {
    if dimensions.len() > MAX_ANE_TENSOR_RANK {
        return Err(MilGraphError::TensorRankExceeded {
            operation: operation.to_owned(),
            rank: dimensions.len(),
            maximum_rank: MAX_ANE_TENSOR_RANK,
        });
    }
    for (axis_index, &extent) in dimensions.iter().enumerate() {
        if extent > MAX_ANE_AXIS_EXTENT {
            return Err(MilGraphError::AxisExtentExceeded {
                operation: operation.to_owned(),
                axis: axis_index,
                extent,
                maximum_extent: MAX_ANE_AXIS_EXTENT,
            });
        }
    }
    Ok(())
}

/// Refuses a MIL function whose total I/O and state port count exceeds `255`.
pub fn validate_function_port_count(port_count: usize) -> Result<(), MilGraphError> {
    if port_count > MAX_ANE_FUNCTION_PORTS {
        return Err(MilGraphError::FunctionPortLimitExceeded {
            port_count,
            maximum_ports: MAX_ANE_FUNCTION_PORTS,
        });
    }
    Ok(())
}

/// Computes `batch_product * rows * columns * inner` for a validated `matmul`,
/// saturating at `u64::MAX` on overflow.
#[must_use]
pub fn matmul_mac_count(
    left_dimensions: &[usize],
    output_dimensions: &[usize],
    transpose_left: bool,
) -> u64 {
    if left_dimensions.len() < 2 || output_dimensions.len() < 2 {
        return 0;
    }
    let inner_axis = if transpose_left {
        left_dimensions.len() - 2
    } else {
        left_dimensions.len() - 1
    };
    let inner = left_dimensions[inner_axis] as u64;
    let mut mac_count = inner;
    for &dimension in output_dimensions {
        mac_count = mac_count.saturating_mul(dimension as u64);
    }
    mac_count
}

#[cfg(test)]
#[path = "ane_preflight_tests.rs"]
mod tests;
