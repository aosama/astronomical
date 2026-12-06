//! The steps every bridge owner repeats around a foreign call: a path made safe
//! to hand over, a returned handle checked, and a timed prediction read back.

// Invokes foreign Core ML prediction entry points through validated pointers.
#![allow(unsafe_code)]

use std::ffi::{CString, c_char};
use std::path::Path;
use std::ptr::NonNull;
use std::time::Duration;

use super::error::{CoreMlProgramError, NATIVE_ERROR_CAPACITY, nul_terminated_text};

/// A bridge entry point that runs one prediction, reports its wall time and
/// writes an error message on failure.
pub(super) type NativePredict<Handle> =
    unsafe extern "C" fn(*mut Handle, *mut u64, *mut c_char, u32) -> i32;

pub(super) fn native_path_text(model_path: &Path) -> Result<CString, CoreMlProgramError> {
    CString::new(model_path.to_string_lossy().as_bytes())
        .map_err(CoreMlProgramError::from_interior_nul)
}

/// The handle a load returned, or the bridge's reason for returning none.
pub(super) fn loaded_handle<Handle>(
    native_handle: *mut Handle,
    native_error: &[c_char],
) -> Result<NonNull<Handle>, CoreMlProgramError> {
    match NonNull::new(native_handle) {
        Some(native_handle) => Ok(native_handle),
        None => Err(CoreMlProgramError::Load(nul_terminated_text(native_error))),
    }
}

/// Runs `native_predict` on a live handle and returns Core ML's time for it.
pub(super) fn timed_native_prediction<Handle>(
    native_predict: NativePredict<Handle>,
    native_handle: NonNull<Handle>,
) -> Result<Duration, CoreMlProgramError> {
    let mut elapsed_nanoseconds = 0_u64;
    let mut native_error = [0 as c_char; NATIVE_ERROR_CAPACITY];
    // SAFETY: the caller owns the live handle for this call, both out-pointers
    // are valid and exclusive, and the error buffer is writable for its capacity.
    let status = unsafe {
        native_predict(
            native_handle.as_ptr(),
            &mut elapsed_nanoseconds,
            native_error.as_mut_ptr(),
            NATIVE_ERROR_CAPACITY as u32,
        )
    };
    if status == 0 {
        Ok(Duration::from_nanos(elapsed_nanoseconds))
    } else {
        Err(CoreMlProgramError::Prediction(nul_terminated_text(
            &native_error,
        )))
    }
}

#[cfg(test)]
#[path = "native_calls_tests.rs"]
mod tests;
