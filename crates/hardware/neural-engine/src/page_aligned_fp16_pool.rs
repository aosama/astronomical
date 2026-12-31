//! Reusable 16 KiB page-aligned fp16 slab pool for zero-copy MLX managed
//! output handoff from Apple Neural Engine IOSurfaces (issue #3661).
//!
//! Reading ANE output tiles directly into a 16 KiB-aligned slab and wrapping it
//! with `mlx_array_new_data_managed_payload` eliminates the redundant
//! `Vec<u16> -> mlx_array_new_data` host copy (`640 MB` per 4,096-token
//! 40-layer Qwen4 chunk) while keeping the downstream GPU transpose lazy (zero
//! post-ANE GPU synchronization barrier). Returning finished slabs to a small
//! bounded pool avoids per-layer macOS VM page faults (`mmap`/`munmap`).

// Allocates 16 KiB-aligned slabs and hands them to MLX-C managed arrays.
#![allow(unsafe_code)]

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use mlx_bridge::{MlxArray, MlxDtype, raw};

use crate::mlx_hand_off::MlxHandOffError;

/// Apple Silicon VM page size; Metal's `newBufferWithBytesNoCopy` requires both
/// base pointer and byte length to be page-aligned.
const APPLE_SILICON_PAGE_BYTES: usize = 16_384;

/// Keep at most 4 resident slabs per pool so steady-state layer-by-layer
/// prefill reuses already-faulted pages without pinning unbounded RAM.
const MAX_POOLED_SLABS: usize = 4;

struct RawAlignedSlab {
    pointer: NonNull<u16>,
    layout: Layout,
    element_capacity: usize,
}

// SAFETY: A `RawAlignedSlab` has unique ownership of its heap allocation; it is
// never aliased across threads while inside the pool or while owned by one
// `MlxArray`.
unsafe impl Send for RawAlignedSlab {}

impl RawAlignedSlab {
    fn allocate(element_count: usize) -> Self {
        let raw_bytes = element_count
            .checked_mul(std::mem::size_of::<u16>())
            .expect("aligned fp16 slab byte size overflow")
            .max(APPLE_SILICON_PAGE_BYTES);
        let padded_bytes = raw_bytes
            .checked_next_multiple_of(APPLE_SILICON_PAGE_BYTES)
            .expect("aligned fp16 slab page-rounding overflow");
        let layout = Layout::from_size_align(padded_bytes, APPLE_SILICON_PAGE_BYTES)
            .expect("valid page-aligned layout");
        // SAFETY: `layout` has non-zero page-aligned size.
        let raw_pointer = unsafe { alloc(layout) };
        let Some(pointer) = NonNull::new(raw_pointer.cast::<u16>()) else {
            handle_alloc_error(layout);
        };
        Self {
            pointer,
            layout,
            element_capacity: padded_bytes / std::mem::size_of::<u16>(),
        }
    }
}

impl Drop for RawAlignedSlab {
    fn drop(&mut self) {
        // SAFETY: `self.pointer` was allocated via `std::alloc::alloc(self.layout)`.
        unsafe { dealloc(self.pointer.as_ptr().cast::<u8>(), self.layout) };
    }
}

/// Thread-safe pool of page-aligned fp16 output slabs shared between
/// `NeuralEngineMixerOutOffload` and MLX's asynchronous buffer deleter.
#[derive(Debug, Default)]
pub struct PageAlignedFp16Pool {
    slabs: Mutex<Vec<RawAlignedSlab>>,
}

impl std::fmt::Debug for RawAlignedSlab {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RawAlignedSlab")
            .field("element_capacity", &self.element_capacity)
            .field("byte_size", &self.layout.size())
            .finish()
    }
}

impl PageAlignedFp16Pool {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            slabs: Mutex::new(Vec::new()),
        })
    }

    /// Checks out a page-aligned fp16 slab holding at least `element_count`
    /// elements, reusing an already-faulted slab when available.
    pub fn checkout(self: &Arc<Self>, element_count: usize) -> CheckedOutFp16Slab {
        let reused = {
            let mut guard = self.slabs.lock().expect("page-aligned slab pool lock");
            guard
                .iter()
                .position(|slab| slab.element_capacity >= element_count)
                .map(|index| guard.swap_remove(index))
        };
        let slab = reused.unwrap_or_else(|| RawAlignedSlab::allocate(element_count));
        CheckedOutFp16Slab {
            slab: Some(slab),
            element_count,
            pool: Arc::clone(self),
        }
    }

    /// Releases every currently idle pooled slab back to the OS allocator.
    pub fn clear(&self) {
        self.slabs
            .lock()
            .expect("page-aligned slab pool lock")
            .clear();
    }

    #[cfg(test)]
    pub(crate) fn pooled_slab_count(&self) -> usize {
        self.slabs
            .lock()
            .expect("page-aligned slab pool lock")
            .len()
    }

    fn return_slab(&self, slab: RawAlignedSlab) {
        let mut guard = self.slabs.lock().expect("page-aligned slab pool lock");
        if guard.len() < MAX_POOLED_SLABS {
            guard.push(slab);
        }
    }
}

/// Exclusively owned page-aligned fp16 buffer ready to receive ANE output rows
/// and transfer zero-copy ownership into an [`MlxArray`].
pub struct CheckedOutFp16Slab {
    slab: Option<RawAlignedSlab>,
    element_count: usize,
    pool: Arc<PageAlignedFp16Pool>,
}

struct ManagedPoolPayload {
    slab: RawAlignedSlab,
    pool: Arc<PageAlignedFp16Pool>,
}

unsafe extern "C" fn return_managed_slab_to_pool(payload_pointer: *mut c_void) {
    if payload_pointer.is_null() {
        return;
    }
    // SAFETY: `payload_pointer` was created by `Box::into_raw` in
    // `CheckedOutFp16Slab::into_mlx_array` and is invoked exactly once when
    // MLX drops its managed buffer.
    let boxed = unsafe { Box::from_raw(payload_pointer.cast::<ManagedPoolPayload>()) };
    boxed.pool.return_slab(boxed.slab);
}

/// Validates that `shape` has positive dimensions whose product equals
/// `element_count` without overflowing `usize`. Kept pure-Rust so unit tests in
/// `neural-engine` can verify shape rejection without linking native MLX.
fn validate_slab_shape(shape: &[i32], element_count: usize) -> Result<(), MlxHandOffError> {
    let expected_elements = shape
        .iter()
        .try_fold(1_usize, |acc, &dim| {
            usize::try_from(dim)
                .ok()
                .filter(|&positive| positive > 0)
                .and_then(|positive| acc.checked_mul(positive))
        })
        .ok_or(MlxHandOffError::PreparedActivationsNotContiguous)?;
    if expected_elements != element_count {
        return Err(MlxHandOffError::PreparedActivationsNotContiguous);
    }
    Ok(())
}

impl CheckedOutFp16Slab {
    /// Writable fp16 slice covering the requested `element_count` values.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u16] {
        let slab = self.slab.as_ref().expect("checked-out slab live");
        // SAFETY: `slab.element_capacity >= self.element_count`, uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(slab.pointer.as_ptr(), self.element_count) }
    }

    /// Transfers ownership of this page-aligned slab into an evaluated
    /// `Float16` [`MlxArray`] with `shape` (zero copy on Apple Silicon Metal).
    pub fn into_mlx_array(mut self, shape: &[i32]) -> Result<MlxArray, MlxHandOffError> {
        validate_slab_shape(shape, self.element_count)?;
        let slab = self.slab.take().expect("checked-out slab live");
        let data_pointer = slab.pointer.as_ptr().cast::<c_void>();
        let payload = Box::into_raw(Box::new(ManagedPoolPayload {
            slab,
            pool: Arc::clone(&self.pool),
        }));
        // SAFETY: `data_pointer` is 16 KiB-aligned for at least
        // `expected_elements * 2` bytes; MLX takes ownership via `payload` and
        // invokes `return_managed_slab_to_pool` once the Metal buffer finishes.
        unsafe {
            let handle = raw::mlx_array_new_data_managed_payload(
                data_pointer,
                shape.as_ptr(),
                shape.len() as i32,
                MlxDtype::Float16.to_raw(),
                payload.cast::<c_void>(),
                Some(return_managed_slab_to_pool),
            );
            let mut owned = MlxArray::from_bool(false);
            let status = raw::mlx_array_set(owned.raw_mut(), handle);
            raw::mlx_array_free(handle);
            if status != 0 {
                // `mlx_array_new_data_managed_payload` only invokes `dtor` when
                // a valid MLX array was constructed; if handle creation failed
                // (null `ctx`), reclaim `payload` directly.
                if handle.ctx.is_null() {
                    return_managed_slab_to_pool(payload.cast::<c_void>());
                }
                return Err(MlxHandOffError::SurfaceArrayRejected);
            }
            Ok(owned)
        }
    }
}

impl Drop for CheckedOutFp16Slab {
    fn drop(&mut self) {
        if let Some(slab) = self.slab.take() {
            self.pool.return_slab(slab);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_reuse_checked_out_page_aligned_slabs_and_clear_cleanly() {
        let pool = PageAlignedFp16Pool::new();
        assert_eq!(pool.pooled_slab_count(), 0);

        let mut first = pool.checkout(2 * 32 * 64);
        assert_eq!(first.as_mut_slice().len(), 2 * 32 * 64);
        let first_address = first.as_mut_slice().as_ptr() as usize;
        assert_eq!(first_address % APPLE_SILICON_PAGE_BYTES, 0);
        drop(first);
        assert_eq!(pool.pooled_slab_count(), 1);

        let mut second = pool.checkout(2 * 32 * 64);
        assert_eq!(pool.pooled_slab_count(), 0);
        assert_eq!(second.as_mut_slice().as_ptr() as usize, first_address);
        drop(second);
        assert_eq!(pool.pooled_slab_count(), 1);

        pool.clear();
        assert_eq!(pool.pooled_slab_count(), 0);
    }

    #[test]
    fn should_reject_mismatched_shape_and_return_slab_to_pool() {
        let pool = PageAlignedFp16Pool::new();
        let slab = pool.checkout(64);
        assert!(validate_slab_shape(&[2, 32], slab.element_count).is_ok());
        for invalid_shape in [&[2, 64][..], &[0, 64][..], &[-2, 32][..]] {
            let error = validate_slab_shape(invalid_shape, slab.element_count)
                .expect_err("invalid or mismatched shape must fail");
            assert!(matches!(
                error,
                MlxHandOffError::PreparedActivationsNotContiguous
            ));
        }
        drop(slab);
        assert_eq!(pool.pooled_slab_count(), 1);
    }
}
