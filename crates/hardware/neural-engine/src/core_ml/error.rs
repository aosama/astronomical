//! What can go wrong in the runtime, and reading the bridge's error messages.

// Reads NUL-terminated error buffers populated by the native Core ML bridge.
#![allow(unsafe_code)]

use std::ffi::{CStr, c_char};
use std::time::Duration;

use thiserror::Error;

pub(super) const NATIVE_ERROR_CAPACITY: usize = 512;

#[derive(Debug, Error)]
pub enum CoreMlProgramError {
    #[error("could not place the compiled model files: {0}")]
    ModelFile(#[from] std::io::Error),
    #[error("the model path contains an interior NUL byte")]
    ModelPath,
    #[error("this program has no compiled model files to keep")]
    NoCompiledModelFiles,
    #[error("Core ML could not load the program: {0}")]
    Load(String),
    #[error("expected {expected} fp16 values, got {actual}")]
    ElementCountMismatch { expected: usize, actual: usize },
    #[error("the IOSurface copy failed")]
    SurfaceCopy,
    #[error("the output IOSurface could not be locked for reading")]
    SurfaceLock,
    #[error("could not alias input {input_name:?} to output {output_name:?}")]
    SurfaceAlias {
        input_name: String,
        output_name: String,
    },
    #[error("Core ML could not allocate model state: {0}")]
    StateAllocation(String),
    #[error("Core ML state operation failed for {0:?}")]
    StateAccess(String),
    #[error("Core ML prediction failed: {0}")]
    Prediction(String),
    #[error("the asynchronous prediction could not start")]
    PredictionStart,
    #[error("the asynchronous prediction did not finish within {0:?}")]
    PredictionTimeout(Duration),
    #[error("the feature name {0:?} cannot be passed to Core ML")]
    FeatureName(String),
    #[error("the graph program has no feature named {0:?}")]
    UnknownFeature(String),
    #[error("the compute plan could not report placement: {0}")]
    PlacementReport(String),
    #[error("the compute plan's placement line {0:?} is malformed")]
    MalformedPlacementLine(String),
}

impl CoreMlProgramError {
    pub(super) fn from_interior_nul(_interior_nul: std::ffi::NulError) -> Self {
        Self::ModelPath
    }
}

/// The text the bridge wrote into a NUL-terminated buffer: an error message or a
/// placement report.
pub(super) fn nul_terminated_text(native_text: &[c_char]) -> String {
    // SAFETY: the buffer is zero-initialized and the bridge always leaves its
    // last byte NUL, so a terminator exists inside the slice.
    let message = unsafe { CStr::from_ptr(native_text.as_ptr()) };
    message.to_string_lossy().into_owned()
}

#[cfg(test)]
#[path = "error_tests.rs"]
mod tests;
