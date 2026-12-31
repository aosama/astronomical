//! Shared error helper for family models implementing
//! `engine_core::speculative_decoding::dflash_drafter::DFlashDraftTarget`.
//!
//! Because each family owns its base model type, the `DFlashDraftTarget` trait
//! implementation lives in that family's crate and reuses this formatter so
//! runtime errors stay consistent across families.

use runtime_integration::MlxRuntimeError;

/// Wraps a family execution error as a `MlxRuntimeError` describing a failed
/// target row borrow for the hosted DFlash drafter.
pub fn drafter_target_runtime_error(execution_error: impl std::fmt::Display) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "lend the target's rows to the DFlash drafter",
        description: execution_error.to_string(),
    }
}
