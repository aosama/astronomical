use runtime_integration::MlxRuntimeError;

use super::{
    ConvolutionState, ConvolutionStateCheckpoint, FullAttentionKeyValueState,
    FullAttentionKeyValueStateAllocationCheckpoint, GatedDeltaRecurrentState,
    GatedDeltaRecurrentStateCheckpoint, RotatingKeyValueState,
    RotatingKeyValueStateAllocationCheckpoint,
};

/// Attention for one visit that also keeps convolution windows.
pub enum ConvolvedAttentionOwner {
    /// Keys and values grow with the context.
    AppendOnly(FullAttentionKeyValueState),
    /// Keys and values stay inside a window.
    Rotating(RotatingKeyValueState),
}

/// Logical rollback for the attention half of a visit.
pub enum ConvolvedAttentionCheckpoint {
    /// Token offset of an append-only slab.
    AppendOnly { offset_tokens: i32 },
    /// Counters and slabs of a rotating window.
    Rotating(RotatingKeyValueStateAllocationCheckpoint),
}

/// Physical rollback for the attention half of a visit.
pub enum ConvolvedAttentionAllocationCheckpoint {
    /// Retained append-only slabs.
    AppendOnly(FullAttentionKeyValueStateAllocationCheckpoint),
    /// Retained rotating slabs and counters.
    Rotating(RotatingKeyValueStateAllocationCheckpoint),
}

/// One architecture-neutral in-memory astro decoder state cache state family.
pub enum AstroDecoderStateCacheState {
    /// Append-only attention keys and values.
    AppendOnlyAttention {
        attention: FullAttentionKeyValueState,
    },
    /// A hybrid layer combining rolling convolution and recurrent state.
    Composite {
        convolution: ConvolutionState,
        recurrent: GatedDeltaRecurrentState,
    },
    /// Attention plus the fixed convolution windows that visit keeps between tokens.
    ConvolvedAttention {
        attention: ConvolvedAttentionOwner,
        convolution_windows: Vec<ConvolutionState>,
    },
}

/// Logical rollback point for one architecture-neutral astro decoder state cache state entry.
pub enum AstroDecoderStateCacheStateCheckpoint {
    AppendOnlyAttention {
        offset_tokens: i32,
    },
    Composite {
        convolution: ConvolutionStateCheckpoint,
        recurrent: GatedDeltaRecurrentStateCheckpoint,
    },
    ConvolvedAttention {
        attention: ConvolvedAttentionCheckpoint,
        convolution_windows: Vec<ConvolutionStateCheckpoint>,
    },
}

/// Physical owner checkpoint for retrying one astro decoder state cache update.
pub enum AstroDecoderStateCacheStateAllocationCheckpoint {
    AppendOnlyAttention {
        attention: FullAttentionKeyValueStateAllocationCheckpoint,
    },
    Composite {
        convolution: ConvolutionStateCheckpoint,
        recurrent: GatedDeltaRecurrentStateCheckpoint,
    },
    ConvolvedAttention {
        attention: ConvolvedAttentionAllocationCheckpoint,
        convolution_windows: Vec<ConvolutionStateCheckpoint>,
    },
}

impl AstroDecoderStateCacheState {
    /// Returns whether paired state tensors are both absent or both present.
    #[must_use]
    pub fn tensors_are_allocated_consistently(&self) -> bool {
        match self {
            Self::AppendOnlyAttention { attention } => {
                attention.keys_state().is_some() == attention.values_state().is_some()
            }
            Self::Composite { .. } | Self::ConvolvedAttention { .. } => {
                self.fixed_tensors_are_allocated_consistently()
            }
        }
    }

    /// The same question for the layer kinds that hold fixed tensors.
    fn fixed_tensors_are_allocated_consistently(&self) -> bool {
        match self {
            Self::AppendOnlyAttention { .. } => true,
            Self::Composite {
                convolution,
                recurrent,
            } => convolution.is_unallocated() == recurrent.is_unallocated(),
            Self::ConvolvedAttention {
                attention,
                convolution_windows,
            } => {
                convolved_attention_is_consistent(attention)
                    && windows_are_consistent(convolution_windows)
            }
        }
    }

    /// The rolling convolution state of a hybrid layer: a lazy copy that
    /// branches from the layer's input, so the layer output never reaches it
    /// and evaluating it is the only way to release that input.
    #[must_use]
    pub fn convolution_state_array(&self) -> Option<&mlx_bridge::MlxArray> {
        match self {
            Self::AppendOnlyAttention { .. } | Self::ConvolvedAttention { .. } => None,
            Self::Composite { convolution, .. } => convolution.state(),
        }
    }

    /// Returns logical payload bytes owned by this state family.
    #[must_use]
    pub fn payload_byte_count(&self) -> u64 {
        match self {
            Self::AppendOnlyAttention { attention } => attention.payload_byte_count(),
            Self::Composite { .. } | Self::ConvolvedAttention { .. } => {
                self.fixed_tensor_payload_byte_count()
            }
        }
    }

    /// The payload of the layer kinds that hold fixed tensors.
    fn fixed_tensor_payload_byte_count(&self) -> u64 {
        match self {
            Self::AppendOnlyAttention { .. } => 0,
            Self::Composite {
                convolution,
                recurrent,
            } => convolution
                .payload_byte_count()
                .saturating_add(recurrent.payload_byte_count()),
            Self::ConvolvedAttention {
                attention,
                convolution_windows,
            } => convolved_attention_payload_byte_count(attention, convolution_windows),
        }
    }

    /// Captures this layer's current logical state for transactional rollback.
    pub fn checkpoint(&self) -> Result<AstroDecoderStateCacheStateCheckpoint, MlxRuntimeError> {
        match self {
            Self::AppendOnlyAttention { attention } => {
                Ok(AstroDecoderStateCacheStateCheckpoint::AppendOnlyAttention {
                    offset_tokens: attention.offset_tokens(),
                })
            }
            Self::Composite {
                convolution,
                recurrent,
            } => composite_checkpoint(convolution, recurrent),
            Self::ConvolvedAttention {
                attention,
                convolution_windows,
            } => convolved_attention_checkpoint(attention, convolution_windows),
        }
    }

    /// Retains physical state owners for an operation that may need a full retry.
    pub fn allocation_checkpoint(
        &self,
    ) -> Result<AstroDecoderStateCacheStateAllocationCheckpoint, MlxRuntimeError> {
        match self {
            Self::AppendOnlyAttention { attention } => Ok(
                AstroDecoderStateCacheStateAllocationCheckpoint::AppendOnlyAttention {
                    attention: attention.allocation_checkpoint()?,
                },
            ),
            Self::Composite {
                convolution,
                recurrent,
            } => composite_allocation_checkpoint(convolution, recurrent),
            Self::ConvolvedAttention {
                attention,
                convolution_windows,
            } => convolved_attention_allocation_checkpoint(attention, convolution_windows),
        }
    }

    /// Restores this layer to a transactional rollback point.
    pub fn restore_checkpoint(
        &mut self,
        checkpoint: AstroDecoderStateCacheStateCheckpoint,
    ) -> Result<(), MlxRuntimeError> {
        match (self, checkpoint) {
            (
                Self::AppendOnlyAttention { attention },
                AstroDecoderStateCacheStateCheckpoint::AppendOnlyAttention { offset_tokens },
            ) => attention.truncate_to_offset(offset_tokens),
            (fixed_tensor_state, checkpoint) => {
                fixed_tensor_state.restore_fixed_tensor_checkpoint(checkpoint)
            }
        }
    }

    /// Restores the layer kinds that hold fixed tensors, and refuses a
    /// checkpoint taken from another kind of layer.
    fn restore_fixed_tensor_checkpoint(
        &mut self,
        checkpoint: AstroDecoderStateCacheStateCheckpoint,
    ) -> Result<(), MlxRuntimeError> {
        match (self, checkpoint) {
            (
                Self::Composite {
                    convolution,
                    recurrent,
                },
                AstroDecoderStateCacheStateCheckpoint::Composite {
                    convolution: convolution_checkpoint,
                    recurrent: recurrent_checkpoint,
                },
            ) => {
                convolution.restore_checkpoint(convolution_checkpoint);
                recurrent.restore_checkpoint(recurrent_checkpoint);
                Ok(())
            }
            (
                Self::ConvolvedAttention {
                    attention,
                    convolution_windows,
                },
                AstroDecoderStateCacheStateCheckpoint::ConvolvedAttention {
                    attention: attention_checkpoint,
                    convolution_windows: window_checkpoint,
                },
            ) => restore_convolved_attention_checkpoint(
                attention,
                convolution_windows,
                attention_checkpoint,
                window_checkpoint,
            ),
            _ => Err(MlxRuntimeError::RuntimeOperation {
                operation: "restore astro-decoder-state-cache state checkpoint",
                description: "checkpoint layer type does not match the decoder state".to_owned(),
            }),
        }
    }

    /// Replaces every state owner with the retained pre-operation owner.
    pub fn restore_allocation_checkpoint(
        &mut self,
        allocation_checkpoint: AstroDecoderStateCacheStateAllocationCheckpoint,
    ) -> Result<(), MlxRuntimeError> {
        match (self, allocation_checkpoint) {
            (
                Self::AppendOnlyAttention { attention },
                AstroDecoderStateCacheStateAllocationCheckpoint::AppendOnlyAttention {
                    attention: attention_allocation_checkpoint,
                },
            ) => attention.restore_allocation_checkpoint(attention_allocation_checkpoint),
            (fixed_tensor_state, allocation_checkpoint) => {
                fixed_tensor_state.restore_fixed_tensor_allocation_checkpoint(allocation_checkpoint)
            }
        }
    }

    /// Replaces the owners of the layer kinds that hold fixed tensors, and
    /// refuses a checkpoint taken from another kind of layer.
    fn restore_fixed_tensor_allocation_checkpoint(
        &mut self,
        allocation_checkpoint: AstroDecoderStateCacheStateAllocationCheckpoint,
    ) -> Result<(), MlxRuntimeError> {
        match (self, allocation_checkpoint) {
            (
                Self::Composite {
                    convolution,
                    recurrent,
                },
                AstroDecoderStateCacheStateAllocationCheckpoint::Composite {
                    convolution: convolution_checkpoint,
                    recurrent: recurrent_checkpoint,
                },
            ) => {
                convolution.restore_checkpoint(convolution_checkpoint);
                recurrent.restore_checkpoint(recurrent_checkpoint);
                Ok(())
            }
            (
                Self::ConvolvedAttention {
                    attention,
                    convolution_windows,
                },
                AstroDecoderStateCacheStateAllocationCheckpoint::ConvolvedAttention {
                    attention: attention_checkpoint,
                    convolution_windows: window_checkpoint,
                },
            ) => restore_convolved_attention_allocation(
                attention,
                convolution_windows,
                attention_checkpoint,
                window_checkpoint,
            ),
            _ => Err(MlxRuntimeError::RuntimeOperation {
                operation: "restore astro-decoder-state-cache allocation checkpoint",
                description: "checkpoint layer type does not match the decoder state".to_owned(),
            }),
        }
    }
}

fn composite_checkpoint(
    convolution: &ConvolutionState,
    recurrent: &GatedDeltaRecurrentState,
) -> Result<AstroDecoderStateCacheStateCheckpoint, MlxRuntimeError> {
    Ok(AstroDecoderStateCacheStateCheckpoint::Composite {
        convolution: convolution.checkpoint()?,
        recurrent: recurrent.checkpoint()?,
    })
}

fn composite_allocation_checkpoint(
    convolution: &ConvolutionState,
    recurrent: &GatedDeltaRecurrentState,
) -> Result<AstroDecoderStateCacheStateAllocationCheckpoint, MlxRuntimeError> {
    Ok(AstroDecoderStateCacheStateAllocationCheckpoint::Composite {
        convolution: convolution.checkpoint()?,
        recurrent: recurrent.checkpoint()?,
    })
}

fn convolved_attention_checkpoint(
    attention: &ConvolvedAttentionOwner,
    convolution_windows: &[ConvolutionState],
) -> Result<AstroDecoderStateCacheStateCheckpoint, MlxRuntimeError> {
    Ok(AstroDecoderStateCacheStateCheckpoint::ConvolvedAttention {
        attention: attention_owner_checkpoint(attention)?,
        convolution_windows: window_checkpoints(convolution_windows)?,
    })
}

fn convolved_attention_allocation_checkpoint(
    attention: &ConvolvedAttentionOwner,
    convolution_windows: &[ConvolutionState],
) -> Result<AstroDecoderStateCacheStateAllocationCheckpoint, MlxRuntimeError> {
    Ok(
        AstroDecoderStateCacheStateAllocationCheckpoint::ConvolvedAttention {
            attention: attention_owner_allocation_checkpoint(attention)?,
            convolution_windows: window_checkpoints(convolution_windows)?,
        },
    )
}

/// The convolution windows of a visit are written together, so they are all present or
/// all absent.
fn windows_are_consistent(convolution_windows: &[ConvolutionState]) -> bool {
    let mut unallocated_ring_count = 0;
    for convolution_window in convolution_windows {
        if convolution_window.is_unallocated() {
            unallocated_ring_count += 1;
        }
    }
    unallocated_ring_count == 0 || unallocated_ring_count == convolution_windows.len()
}

fn convolved_attention_payload_byte_count(
    attention: &ConvolvedAttentionOwner,
    convolution_windows: &[ConvolutionState],
) -> u64 {
    let mut payload_byte_count = convolved_attention_payload(attention);
    for convolution_window in convolution_windows {
        payload_byte_count =
            payload_byte_count.saturating_add(convolution_window.payload_byte_count());
    }
    payload_byte_count
}

fn convolved_attention_is_consistent(attention: &ConvolvedAttentionOwner) -> bool {
    match attention {
        ConvolvedAttentionOwner::AppendOnly(attention) => {
            attention.keys_state().is_some() == attention.values_state().is_some()
        }
        ConvolvedAttentionOwner::Rotating(attention) => {
            attention.keys().is_some() == attention.values().is_some()
        }
    }
}

fn convolved_attention_payload(attention: &ConvolvedAttentionOwner) -> u64 {
    match attention {
        ConvolvedAttentionOwner::AppendOnly(attention) => attention.payload_byte_count(),
        ConvolvedAttentionOwner::Rotating(attention) => attention.payload_byte_count(),
    }
}

fn attention_owner_checkpoint(
    attention: &ConvolvedAttentionOwner,
) -> Result<ConvolvedAttentionCheckpoint, MlxRuntimeError> {
    match attention {
        ConvolvedAttentionOwner::AppendOnly(attention) => {
            Ok(ConvolvedAttentionCheckpoint::AppendOnly {
                offset_tokens: attention.offset_tokens(),
            })
        }
        ConvolvedAttentionOwner::Rotating(attention) => Ok(ConvolvedAttentionCheckpoint::Rotating(
            attention.allocation_checkpoint()?,
        )),
    }
}

fn attention_owner_allocation_checkpoint(
    attention: &ConvolvedAttentionOwner,
) -> Result<ConvolvedAttentionAllocationCheckpoint, MlxRuntimeError> {
    match attention {
        ConvolvedAttentionOwner::AppendOnly(attention) => Ok(
            ConvolvedAttentionAllocationCheckpoint::AppendOnly(attention.allocation_checkpoint()?),
        ),
        ConvolvedAttentionOwner::Rotating(attention) => Ok(
            ConvolvedAttentionAllocationCheckpoint::Rotating(attention.allocation_checkpoint()?),
        ),
    }
}

fn window_checkpoints(
    convolution_windows: &[ConvolutionState],
) -> Result<Vec<ConvolutionStateCheckpoint>, MlxRuntimeError> {
    let mut checkpoints = Vec::with_capacity(convolution_windows.len());
    for convolution_window in convolution_windows {
        checkpoints.push(convolution_window.checkpoint()?);
    }
    Ok(checkpoints)
}

fn restore_convolved_attention_checkpoint(
    attention: &mut ConvolvedAttentionOwner,
    convolution_windows: &mut [ConvolutionState],
    attention_checkpoint: ConvolvedAttentionCheckpoint,
    window_checkpoint: Vec<ConvolutionStateCheckpoint>,
) -> Result<(), MlxRuntimeError> {
    restore_attention_checkpoint(attention, attention_checkpoint)?;
    restore_window_checkpoints(convolution_windows, window_checkpoint)
}

fn restore_convolved_attention_allocation(
    attention: &mut ConvolvedAttentionOwner,
    convolution_windows: &mut [ConvolutionState],
    attention_checkpoint: ConvolvedAttentionAllocationCheckpoint,
    window_checkpoint: Vec<ConvolutionStateCheckpoint>,
) -> Result<(), MlxRuntimeError> {
    restore_attention_allocation(attention, attention_checkpoint)?;
    restore_window_checkpoints(convolution_windows, window_checkpoint)
}

fn restore_attention_checkpoint(
    attention: &mut ConvolvedAttentionOwner,
    checkpoint: ConvolvedAttentionCheckpoint,
) -> Result<(), MlxRuntimeError> {
    match (attention, checkpoint) {
        (
            ConvolvedAttentionOwner::AppendOnly(attention),
            ConvolvedAttentionCheckpoint::AppendOnly { offset_tokens },
        ) => attention.truncate_to_offset(offset_tokens),
        (
            ConvolvedAttentionOwner::Rotating(attention),
            ConvolvedAttentionCheckpoint::Rotating(checkpoint),
        ) => attention.restore_allocation_checkpoint(checkpoint),
        _ => Err(convolved_attention_checkpoint_mismatch()),
    }
}

fn restore_attention_allocation(
    attention: &mut ConvolvedAttentionOwner,
    checkpoint: ConvolvedAttentionAllocationCheckpoint,
) -> Result<(), MlxRuntimeError> {
    match (attention, checkpoint) {
        (
            ConvolvedAttentionOwner::AppendOnly(attention),
            ConvolvedAttentionAllocationCheckpoint::AppendOnly(checkpoint),
        ) => attention.restore_allocation_checkpoint(checkpoint),
        (
            ConvolvedAttentionOwner::Rotating(attention),
            ConvolvedAttentionAllocationCheckpoint::Rotating(checkpoint),
        ) => attention.restore_allocation_checkpoint(checkpoint),
        _ => Err(convolved_attention_checkpoint_mismatch()),
    }
}

fn restore_window_checkpoints(
    convolution_windows: &mut [ConvolutionState],
    checkpoints: Vec<ConvolutionStateCheckpoint>,
) -> Result<(), MlxRuntimeError> {
    if convolution_windows.len() != checkpoints.len() {
        return Err(convolved_attention_checkpoint_mismatch());
    }
    for (convolution_window, checkpoint) in convolution_windows.iter_mut().zip(checkpoints) {
        convolution_window.restore_checkpoint(checkpoint);
    }
    Ok(())
}

fn convolved_attention_checkpoint_mismatch() -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "restore astro-decoder-state-cache state checkpoint",
        description: "checkpoint layer type does not match the decoder state".to_owned(),
    }
}
