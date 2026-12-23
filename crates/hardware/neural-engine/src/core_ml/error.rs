//! What can go wrong in the runtime, and reading the bridge's error messages.

// Reads NUL-terminated error buffers populated by the native Core ML bridge.
#![allow(unsafe_code)]

use std::ffi::{CStr, c_char};
use std::time::Duration;

use thiserror::Error;

pub(super) const NATIVE_ERROR_CAPACITY: usize = 512;

/// Approximate system-wide Apple Neural Engine loaded-program slot ceiling
/// measured across Apple Silicon Macs (`~115–127` shared by every process).
pub const APPROXIMATE_SYSTEM_ANE_PROGRAM_SLOT_LIMIT: usize = 115;

/// Threshold of live loaded programs in this process above which any Core ML
/// load failure warrants surfacing the ANE slot-ceiling diagnostic.
const HIGH_LOCAL_PROGRAM_SLOT_THRESHOLD: usize = 100;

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

/// Enriches a Core ML load failure with process-local loaded-program count and
/// system-wide ANE slot-ceiling guidance when the error indicates ANE resource
/// exhaustion or this process already holds many loaded programs (issue #3468).
pub(super) fn enrich_load_error_with_slot_diagnostics(
    raw_message: String,
    active_loaded_programs: usize,
) -> String {
    if !is_ane_slot_exhaustion_candidate(&raw_message, active_loaded_programs) {
        return raw_message;
    }
    format!(
        "{raw_message} (this process holds {active_loaded_programs} loaded Core ML programs; \
         macOS shares roughly {APPROXIMATE_SYSTEM_ANE_PROGRAM_SLOT_LIMIT}-127 loaded Neural \
         Engine program slots across all processes — unload unused models or tiers to free slots)"
    )
}

fn is_ane_slot_exhaustion_candidate(raw_message: &str, active_loaded_programs: usize) -> bool {
    if active_loaded_programs >= HIGH_LOCAL_PROGRAM_SLOT_THRESHOLD {
        return true;
    }
    let lowered = raw_message.to_ascii_lowercase();
    lowered.contains("no resources")
        || lowered.contains("code 13")
        || lowered.contains("code=13")
        || lowered.contains("e5rt")
        || lowered.contains("aneclient")
        || lowered.contains("programhandle")
}

#[cfg(test)]
#[path = "error_tests.rs"]
mod tests;
