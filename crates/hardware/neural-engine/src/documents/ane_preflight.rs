//! Static Apple Neural Engine structural preflight limits and cross-chip
//! inspection helpers (issue #3468).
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
//! Core ML's MIL compiler automatically tiles large `matmul` operations beyond
//! `2^28` multiply-accumulates (`SINGLE_TILE_MATMUL_MAC_CEILING`), so matmul
//! MAC counts are tracked for preflight inspection rather than hard-rejected.

use super::mil_graph::MilGraphError;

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

/// Static structural summary collected while building a [`super::mil_graph::MilGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnePreflightSummary {
    pub maximum_rank: usize,
    pub maximum_axis_extent: usize,
    pub largest_matmul_macs: u64,
    pub function_port_count: usize,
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
