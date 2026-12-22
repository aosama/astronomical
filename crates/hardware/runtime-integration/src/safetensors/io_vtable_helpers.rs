//! Shared C-ABI vtable allocation, lifetime, and seek helpers for MLX
//! custom safetensors readers and writers.

use std::{
    ffi::{c_int, c_void},
    sync::Mutex,
};

use mlx_bridge::raw;

use crate::MlxRuntimeError;

/// Hands a boxed reader state to MLX-C behind a fresh reader handle, freeing
/// the box if MLX rejects allocation.
///
/// # Safety
///
/// Every callback in `reader_vtable` must expect `Box<State>` as its context
/// pointer and release it via [`drop_boxed_state::<State>`] in `free`.
pub(super) unsafe fn allocate_mlx_io_reader<State>(
    reader_state: State,
    reader_vtable: raw::mlx_io_vtable,
    allocation_operation: &'static str,
) -> Result<raw::mlx_io_reader, MlxRuntimeError> {
    let descriptor = Box::into_raw(Box::new(reader_state)).cast::<c_void>();
    // SAFETY: Caller guarantees `reader_vtable` callbacks match `State` and the C ABI.
    let raw_reader = unsafe { raw::mlx_io_reader_new(descriptor, reader_vtable) };
    if raw_reader.ctx.is_null() {
        // SAFETY: A null handle leaves ownership of `descriptor` with this caller.
        unsafe {
            drop(Box::from_raw(descriptor.cast::<State>()));
        }
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: allocation_operation,
            description: "MLX returned an empty handle".to_owned(),
        });
    }
    Ok(raw_reader)
}

/// Hands a mutex-guarded boxed writer state to MLX-C behind a fresh writer
/// handle, returning both the handle and the non-owning state pointer used
/// before `Drop` releases the writer.
///
/// # Safety
///
/// Every callback in `writer_vtable` must expect `Box<Mutex<State>>` as its
/// context pointer and release it via [`drop_boxed_state::<Mutex<State>>`] in
/// `free`.
pub(super) unsafe fn allocate_mlx_io_writer<State>(
    writer_state: State,
    writer_vtable: raw::mlx_io_vtable,
    allocation_operation: &'static str,
) -> Result<(raw::mlx_io_writer, *mut Mutex<State>), MlxRuntimeError> {
    let boxed_state = Box::into_raw(Box::new(Mutex::new(writer_state)));
    // SAFETY: Caller guarantees `writer_vtable` callbacks match `Mutex<State>` and the C ABI.
    let raw_writer = unsafe { raw::mlx_io_writer_new(boxed_state.cast::<c_void>(), writer_vtable) };
    if raw_writer.ctx.is_null() {
        // SAFETY: MLX did not accept ownership when it returned an empty handle.
        unsafe {
            drop(Box::from_raw(boxed_state));
        }
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: allocation_operation,
            description: "MLX returned an empty handle".to_owned(),
        });
    }
    Ok((raw_writer, boxed_state))
}

pub(super) unsafe extern "C" fn io_descriptor_is_open(descriptor: *mut c_void) -> bool {
    !descriptor.is_null()
}

pub(super) unsafe extern "C" fn drop_boxed_state<State>(descriptor: *mut c_void) {
    if descriptor.is_null() {
        return;
    }
    // SAFETY: `descriptor` originated from `Box::into_raw` for `State`, and MLX
    // invokes `free` exactly once when the final handle drops.
    unsafe {
        drop(Box::from_raw(descriptor.cast::<State>()));
    }
}

pub(super) unsafe fn with_boxed_state<State, Output>(
    descriptor: *mut c_void,
    operation: impl FnOnce(&State) -> Output,
) -> Option<Output> {
    if descriptor.is_null() {
        return None;
    }
    // SAFETY: MLX retains the boxed state until `free` runs.
    let state = unsafe { &*descriptor.cast::<State>() };
    Some(operation(state))
}

pub(super) unsafe fn with_locked_boxed_state<State, Output>(
    descriptor: *mut c_void,
    operation: impl FnOnce(&mut State) -> Output,
) -> Option<Output> {
    // SAFETY: MLX retains the boxed mutex until `free` runs.
    unsafe {
        with_boxed_state::<Mutex<State>, Output>(descriptor, |state_mutex| {
            let mut locked_state = state_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            operation(&mut locked_state)
        })
    }
}

/// Computes a validated `u64` cursor position for a C-style `(offset, whence)`
/// seek in `i128` arithmetic so negative or overflowing targets fail cleanly.
pub(super) fn resolve_seek_u64(
    current_position_bytes: u64,
    end_position_bytes: impl FnOnce() -> Option<u64>,
    offset: i64,
    whence: c_int,
) -> Option<u64> {
    let base_position_bytes = match whence {
        libc::SEEK_SET => 0_i128,
        libc::SEEK_CUR => i128::from(current_position_bytes),
        libc::SEEK_END => i128::from(end_position_bytes()?),
        _ => return None,
    };
    u64::try_from(base_position_bytes + i128::from(offset)).ok()
}

#[cfg(test)]
#[path = "io_vtable_helpers_tests.rs"]
mod tests;
