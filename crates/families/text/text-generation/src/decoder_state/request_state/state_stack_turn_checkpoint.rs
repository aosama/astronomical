//! Lightweight handle-retained turn checkpoints for in-place multi-turn
//! rewind of a live `RequestDecoderStateStack`.
//!
//! Full-attention slabs rewind strictly by moving `offset` back to the
//! checkpoint token count with zero tensor copying; DeltaNet recurrent layers
//! retain array handles (`checkpoint()` / `restore_checkpoint()`) and the
//! family slot delegates to `FamilyDecoderState::capture_turn_checkpoint` /
//! `restore_turn_checkpoint`.

use runtime_integration::MlxRuntimeError;

use crate::astro_decoder_state_cache::{
    AstroDecoderStateCacheState, ConvolutionStateCheckpoint, GatedDeltaRecurrentStateCheckpoint,
};
use crate::decoder_state::family_decoder_state::FamilyTurnCheckpoint;

use super::state_stack::RequestDecoderStateStack;

/// Retained handle pair for one linear-attention layer at a turn boundary.
pub struct RecurrentLayerBoundarySnapshot {
    convolution: ConvolutionStateCheckpoint,
    recurrent: GatedDeltaRecurrentStateCheckpoint,
}

/// Retained multi-turn checkpoint of a live `RequestDecoderStateStack`.
pub struct RequestDecoderStateTurnCheckpoint {
    pub token_count: usize,
    recurrent_snapshots: Vec<Option<RecurrentLayerBoundarySnapshot>>,
    family_checkpoint: Option<Box<dyn FamilyTurnCheckpoint>>,
}

impl RequestDecoderStateStack {
    /// Returns a zero-allocation placeholder stack used when moving a live
    /// decoder stack into `RetainedLiveTurnSession` at request finalization.
    #[must_use]
    pub const fn empty_placeholder() -> Self {
        Self {
            layers: Vec::new(),
            family_state: None,
        }
    }

    /// Captures a handle-retained checkpoint at `token_count`. Returns
    /// `Ok(None)` when any composite layer is uninitialized or the family
    /// state declines rewind (such as SSD-offloaded sparse KV).
    pub fn capture_turn_checkpoint(
        &self,
        token_count: usize,
    ) -> Result<Option<RequestDecoderStateTurnCheckpoint>, MlxRuntimeError> {
        let mut recurrent_snapshots = Vec::with_capacity(self.layers.len());
        for layer_state in &self.layers {
            let layer_snapshot = match layer_state {
                AstroDecoderStateCacheState::AppendOnlyAttention { .. } => None,
                AstroDecoderStateCacheState::Composite {
                    convolution,
                    recurrent,
                } => {
                    let convolution_checkpoint = convolution.checkpoint()?;
                    let recurrent_checkpoint = recurrent.checkpoint()?;
                    if !convolution_checkpoint.is_present() || !recurrent_checkpoint.is_present() {
                        return Ok(None);
                    }
                    Some(RecurrentLayerBoundarySnapshot {
                        convolution: convolution_checkpoint,
                        recurrent: recurrent_checkpoint,
                    })
                }
            };
            recurrent_snapshots.push(layer_snapshot);
        }
        let family_checkpoint = match &self.family_state {
            Some(family_state) => {
                let Some(captured) = family_state.capture_turn_checkpoint()? else {
                    return Ok(None);
                };
                Some(captured)
            }
            None => None,
        };
        Ok(Some(RequestDecoderStateTurnCheckpoint {
            token_count,
            recurrent_snapshots,
            family_checkpoint,
        }))
    }

    /// Rewinds this stack in place to `checkpoint`. Returns `Ok(false)` when
    /// the layer geometry or family checkpoint is incompatible.
    pub fn restore_turn_checkpoint(
        &mut self,
        checkpoint: &RequestDecoderStateTurnCheckpoint,
    ) -> Result<bool, MlxRuntimeError> {
        if checkpoint.recurrent_snapshots.len() != self.layers.len() {
            return Ok(false);
        }
        let kept_token_offset = i32::try_from(checkpoint.token_count).map_err(|_| {
            MlxRuntimeError::RuntimeOperation {
                operation: "restore live turn checkpoint",
                description: "checkpoint token count exceeds Int32 range".to_owned(),
            }
        })?;
        for (layer_state, layer_snapshot) in
            self.layers.iter_mut().zip(&checkpoint.recurrent_snapshots)
        {
            match (layer_state, layer_snapshot) {
                (AstroDecoderStateCacheState::AppendOnlyAttention { attention }, None) => {
                    attention.truncate_to_offset(kept_token_offset)?;
                }
                (
                    AstroDecoderStateCacheState::Composite {
                        convolution,
                        recurrent,
                    },
                    Some(snapshot),
                ) => {
                    convolution.restore_checkpoint(snapshot.convolution.retain()?);
                    recurrent.restore_checkpoint(snapshot.recurrent.retain()?);
                }
                _ => return Ok(false),
            }
        }
        match (&mut self.family_state, &checkpoint.family_checkpoint) {
            (Some(family_state), Some(family_checkpoint)) => {
                family_state.restore_turn_checkpoint(family_checkpoint.as_ref())
            }
            (None, None) => Ok(true),
            _ => Ok(false),
        }
    }
}
