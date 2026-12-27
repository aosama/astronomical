//! Pre-load startup placement seed for dense Qwen 3.5 models.
//!
//! Dense placement uses the memory governor's own ledger accounts (limit less
//! weights and the 2% safety margin before probing, then reconciled against
//! probed MLX working buffers and wired reserve once loaded, issue #2679).
//! Either way the unified text engine serves the model: it keeps the weights
//! in memory when they fit and reads decoder layers from the SSD when they do
//! not (issue #1985).

use memory_policy::ledger::ModelMemoryShape;

use crate::{EnginePlacement, ValidatedQwen3_5Artifact};

use super::qwen3_5_model_startup_error::Qwen3_5ModelStartupError;

/// Places a dense artifact using the memory governor's unprobed ledger seed.
///
/// # Errors
///
/// Fails when the artifact's text weight sizes cannot be read, rather than
/// placing the model on an undercount.
pub(super) fn place_dense_artifact(
    validated_artifact: &ValidatedQwen3_5Artifact,
    model_directory_path: &std::path::Path,
    active_memory_ceiling_bytes: usize,
) -> Result<EnginePlacement, Qwen3_5ModelStartupError> {
    let dense_text_weight_payload_bytes = match validated_artifact.text_weight_payload_bytes() {
        Some(text_weight_payload_bytes) if text_weight_payload_bytes > 0 => {
            text_weight_payload_bytes
        }
        _ => {
            return Err(Qwen3_5ModelStartupError::TextWeightPayloadUnreadable {
                model_directory: model_directory_path.to_path_buf(),
            });
        }
    };
    let engine_placement = place_dense_weights_under_ceiling(
        dense_text_weight_payload_bytes,
        u64::try_from(active_memory_ceiling_bytes).unwrap_or(u64::MAX),
    );
    tracing::info!(
        dense_text_weight_payload_bytes,
        active_memory_ceiling_bytes,
        engine_placement = engine_placement.log_label(),
        "Qwen3.5 dense pre-load startup placement seed (governor accounts)"
    );
    Ok(engine_placement)
}

/// Places dense text weights of `dense_text_weight_payload_bytes` under
/// `active_memory_ceiling_bytes` using the memory governor's own accounts.
#[must_use]
pub(super) fn place_dense_weights_under_ceiling(
    dense_text_weight_payload_bytes: u64,
    active_memory_ceiling_bytes: u64,
) -> EnginePlacement {
    EnginePlacement::from_unprobed_governor_limit(
        active_memory_ceiling_bytes,
        ModelMemoryShape {
            core_weight_bytes: 0,
            streamable_weight_bytes: dense_text_weight_payload_bytes,
            reading_prompt_stream_slot_bytes: 0,
            writing_reply_stream_slot_bytes: 0,
        },
    )
}
