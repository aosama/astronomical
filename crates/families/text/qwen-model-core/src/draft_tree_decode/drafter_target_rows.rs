//! The shared model as a DFlash drafter's target: the drafter borrows its
//! embedding rows and output head, so it has no vocabulary of its own and
//! its logits are the target's. The text model is this base.

use engine_core::speculative_decoding::dflash_drafter::DFlashDraftTarget;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};
use text_generation::speculative::drafter_target_rows::drafter_target_runtime_error;

use crate::model::Qwen3_5ModelBase;

impl DFlashDraftTarget for Qwen3_5ModelBase {
    fn embedded_rows(
        &self,
        _runtime: &MlxRuntime,
        token_ids: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let signed_token_ids = self.runtime.astype(token_ids, MlxDtype::Int32)?;
        self.context_free_token_meanings(&signed_token_ids)
            .map_err(drafter_target_runtime_error)
    }

    fn embedded_host_token_ids(
        &self,
        _runtime: &MlxRuntime,
        token_ids: &[u32],
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.context_free_token_meanings_for_host_ids(token_ids)
            .map_err(drafter_target_runtime_error)
    }

    fn head_logits(
        &self,
        _runtime: &MlxRuntime,
        hidden_rows: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.quantized_linear(hidden_rows, &self.weights.language_model_head_weights)
            .map_err(drafter_target_runtime_error)
    }
}
