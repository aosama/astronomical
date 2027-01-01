//! Shared error helper for family models implementing
//! `engine_core::speculative_decoding::dflash_drafter::DFlashDraftTarget`.
//!
//! Because each family owns its base model type, the `DFlashDraftTarget` trait
//! implementation lives in that family's crate and reuses this formatter so
//! runtime errors stay consistent across families.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

/// Wraps a family execution error as a `MlxRuntimeError` describing a failed
/// target row borrow for the hosted DFlash drafter.
pub fn drafter_target_runtime_error(execution_error: impl std::fmt::Display) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "lend the target's rows to the DFlash drafter",
        description: execution_error.to_string(),
    }
}

/// Casts unsigned/arbitrary token IDs to `Int32` and delegates embedding lookup
/// to the target family's embedding closure.
pub fn cast_and_embed_drafter_rows<Error: std::fmt::Display>(
    runtime: &MlxRuntime,
    token_ids: &MlxArray,
    embed: impl FnOnce(&MlxArray) -> Result<MlxArray, Error>,
) -> Result<MlxArray, MlxRuntimeError> {
    let signed_token_ids = runtime.astype(token_ids, MlxDtype::Int32)?;
    embed(&signed_token_ids).map_err(drafter_target_runtime_error)
}

/// Implements `DFlashDraftTarget` for a family model type by forwarding the
/// three row-lending methods to its own embedding and output-head helpers.
#[macro_export]
macro_rules! impl_dflash_draft_target {
    (
        $target_model:ty,
        runtime: $runtime_field:ident,
        embed_array: $embed_array:ident,
        embed_host_ids: $embed_host_ids:ident,
        head_logits: |$self_ident:ident, $hidden_rows:ident| $head_logits:expr $(,)?
    ) => {
        impl engine_core::speculative_decoding::dflash_drafter::DFlashDraftTarget
            for $target_model
        {
            fn embedded_rows(
                &self,
                _runtime: &runtime_integration::MlxRuntime,
                token_ids: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, runtime_integration::MlxRuntimeError> {
                $crate::speculative::drafter_target_rows::cast_and_embed_drafter_rows(
                    &self.$runtime_field,
                    token_ids,
                    |signed_ids| self.$embed_array(signed_ids),
                )
            }

            fn embedded_host_token_ids(
                &self,
                _runtime: &runtime_integration::MlxRuntime,
                token_ids: &[u32],
            ) -> Result<mlx_bridge::MlxArray, runtime_integration::MlxRuntimeError> {
                self.$embed_host_ids(token_ids).map_err(
                    $crate::speculative::drafter_target_rows::drafter_target_runtime_error,
                )
            }

            fn head_logits(
                &$self_ident,
                _runtime: &runtime_integration::MlxRuntime,
                $hidden_rows: &mlx_bridge::MlxArray,
            ) -> Result<mlx_bridge::MlxArray, runtime_integration::MlxRuntimeError> {
                $head_logits.map_err(
                    $crate::speculative::drafter_target_rows::drafter_target_runtime_error,
                )
            }
        }
    };
}
