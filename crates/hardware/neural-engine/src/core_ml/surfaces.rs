//! The IOSurfaces a loaded model reads from and writes to: host copies in and
//! out, and a locked view of an output surface that hands it on without a copy.

// Calls the native Core ML bridge to lock and unlock IOSurface-backed buffers.
#![allow(unsafe_code)]

use std::ffi::c_void;

use super::error::CoreMlProgramError;
use super::graph_program::{CoreMlGraphProgram, known_feature_index};
use super::program::CoreMlProgram;
use crate::core_ml::ffi::{
    astronomical_core_ml_graph_lock_output, astronomical_core_ml_graph_unlock_output,
};
use crate::documents::model_interface::{ACTIVATIONS_FEATURE_NAME, PROJECTED_FEATURE_NAME};

/// An output IOSurface, locked for reading until this guard drops.
///
/// Rung 4 of issue #161 hands this memory to MLX without a host copy, because
/// a fused projection's output runs to tens of megabytes per chunk. The
/// borrow keeps a new prediction from rewriting the surface while it is read.
pub struct LockedOutputSurface<'program> {
    program: &'program CoreMlGraphProgram,
    output_index: i32,
    channel_count: usize,
    width: usize,
    base_address: *const c_void,
    bytes_per_row: usize,
}

// SAFETY: `LockedOutputSurface` holds an immutable read-only IOSurface lock
// for `'program` (enforced by borrowing `&'program CoreMlGraphProgram`), so
// sharing `&LockedOutputSurface` across scoped worker threads for parallel
// read-only logit scanning is race-free.
unsafe impl Sync for LockedOutputSurface<'_> {}

impl LockedOutputSurface<'_> {
    /// The first fp16 value of `[output_channels][width]`, or `None` when
    /// the surface pads its rows and so cannot be read as one contiguous
    /// array. Dereferencing it is valid only while this guard is alive.
    #[must_use]
    pub fn contiguous_fp16_values(&self) -> Option<*const u16> {
        is_contiguous_fp16_row(self.width, self.bytes_per_row).then_some(self.base_address.cast())
    }

    #[must_use]
    pub fn channel_count(&self) -> usize {
        self.channel_count
    }

    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Reads one fp16 element directly from the locked surface, accounting for
    /// 64-byte IOSurface row stride padding.
    #[inline]
    #[must_use]
    pub fn fp16_element(&self, channel_index: usize, column_index: usize) -> u16 {
        assert!(channel_index < self.channel_count && column_index < self.width);
        // SAFETY: the surface is locked for reading for `&self`'s lifetime,
        // `bytes_per_row` is CoreVideo's row pitch in bytes, and both indices
        // were checked against the declared surface dimensions above.
        unsafe {
            let row_ptr = self
                .base_address
                .cast::<u8>()
                .add(channel_index * self.bytes_per_row)
                .cast::<u16>();
            *row_ptr.add(column_index)
        }
    }

    /// Borrows all `width` contiguous fp16 columns of `channel_index` directly
    /// from the locked surface so multi-column scans touch each 64-byte
    /// IOSurface cache line once instead of once per column.
    #[inline]
    #[must_use]
    pub fn fp16_row(&self, channel_index: usize) -> &[u16] {
        assert!(channel_index < self.channel_count);
        // SAFETY: the surface is locked for reading for `&self`'s lifetime,
        // `channel_index < self.channel_count`, and every row holds at least
        // `self.width` contiguous `u16` elements (`bytes_per_row >= width * 2`).
        unsafe {
            let row_ptr = self
                .base_address
                .cast::<u8>()
                .add(channel_index * self.bytes_per_row)
                .cast::<u16>();
            std::slice::from_raw_parts(row_ptr, self.width)
        }
    }

    /// Copies one column across every channel directly from the locked surface
    /// into `destination` without touching the other columns.
    pub fn copy_column(&self, column_index: usize, destination: &mut [u16]) {
        assert!(column_index < self.width);
        assert_eq!(destination.len(), self.channel_count);
        for (channel_index, slot) in destination.iter_mut().enumerate() {
            *slot = self.fp16_element(channel_index, column_index);
        }
    }
}

impl Drop for LockedOutputSurface<'_> {
    fn drop(&mut self) {
        // SAFETY: this guard holds the lock taken in `lock_output_surface` on
        // a handle that its borrow keeps alive, and releases it exactly once.
        unsafe {
            astronomical_core_ml_graph_unlock_output(
                self.program.native_program.as_ptr().cast_const(),
                self.output_index,
            );
        }
    }
}

impl CoreMlGraphProgram {
    /// Locks the named output IOSurface for reading without a host copy.
    pub fn lock_output_surface(
        &self,
        name: &str,
    ) -> Result<LockedOutputSurface<'_>, CoreMlProgramError> {
        let output_index = known_feature_index(self.interface.output_index(name), name)?;
        let feature = &self.interface.outputs()[output_index];
        let channel_count = feature.channel_count();
        let width = feature.width();
        let mut base_address = std::ptr::null();
        let mut bytes_per_row = 0_u64;
        // SAFETY: the handle is live, the output index is in range, and both
        // out-pointers are valid and exclusive; the bridge refuses while a
        // prediction is in flight.
        let status = unsafe {
            astronomical_core_ml_graph_lock_output(
                self.native_program.as_ptr().cast_const(),
                output_index as i32,
                &mut base_address,
                &mut bytes_per_row,
            )
        };
        if status != 0 {
            return Err(CoreMlProgramError::SurfaceLock);
        }
        Ok(LockedOutputSurface {
            program: self,
            output_index: output_index as i32,
            channel_count,
            width,
            base_address,
            bytes_per_row: bytes_per_row as usize,
        })
    }
}

impl CoreMlProgram {
    /// Locks the `projected` output IOSurface for reading without a host copy.
    pub fn lock_output_surface(&self) -> Result<LockedOutputSurface<'_>, CoreMlProgramError> {
        self.graph_program
            .lock_output_surface(PROJECTED_FEATURE_NAME)
    }

    /// Copies fp16 activations (`[input_channels][tokens]`) into the input
    /// IOSurface. Kept outside `predict` so the timing excludes host copies.
    pub fn write_activations(
        &mut self,
        fp16_activations: &[u16],
    ) -> Result<(), CoreMlProgramError> {
        self.graph_program
            .write_input(ACTIVATIONS_FEATURE_NAME, fp16_activations)
    }

    /// Copies the fp16 result (`[output_channels][tokens]`) out of the output
    /// IOSurface.
    pub fn read_projected(&self) -> Result<Vec<u16>, CoreMlProgramError> {
        let mut fp16_projected = vec![0_u16; self.shape.projected_element_count()];
        self.graph_program
            .read_output(PROJECTED_FEATURE_NAME, &mut fp16_projected)?;
        Ok(fp16_projected)
    }
}

fn is_contiguous_fp16_row(width: usize, bytes_per_row: usize) -> bool {
    bytes_per_row == width * size_of::<u16>()
}

#[cfg(test)]
#[path = "surfaces_tests.rs"]
mod tests;
