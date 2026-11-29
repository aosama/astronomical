//! The absolute position of every query and every stored key.

use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::network::wide_scalar;

/// `first_position..end_position`, wide.
pub(super) fn consecutive_positions(
    runtime: &MlxRuntime,
    first_position: i32,
    end_position: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.arange_f32(f64::from(first_position), f64::from(end_position), 1.0)?)
}

/// The absolute position each stored key holds.
///
/// The keys are the `key_count` positions ending at `end_position`. Oldest
/// first they are consecutive. In ring order the newest key sits just
/// before `rotated_write_slot`, so slot `s` holds the key that is
/// `(s - rotated_write_slot) mod key_count` places after the oldest.
pub(super) fn key_positions(
    runtime: &MlxRuntime,
    end_position: i32,
    key_count: i32,
    rotated_write_slot: Option<i32>,
) -> Result<MlxArray, MlxRuntimeError> {
    let oldest_position = end_position - key_count;
    let Some(write_slot) = rotated_write_slot else {
        return consecutive_positions(runtime, oldest_position, end_position);
    };
    let slots = runtime.arange_f32(0.0, f64::from(key_count), 1.0)?;
    // Adding the key count first keeps the left side of the remainder
    // non-negative, so the result does not depend on how MLX rounds a
    // negative remainder.
    let shift = wide_scalar(runtime, (key_count - write_slot) as f32)?;
    let ring_length = wide_scalar(runtime, key_count as f32)?;
    let places_after_oldest = runtime.remainder(&runtime.add(&slots, &shift)?, &ring_length)?;
    let oldest = wide_scalar(runtime, oldest_position as f32)?;
    Ok(runtime.add(&places_after_oldest, &oldest)?)
}

#[cfg(test)]
#[path = "key_positions_tests.rs"]
mod key_positions_tests;
