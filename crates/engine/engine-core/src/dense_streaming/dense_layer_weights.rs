//! Family-agnostic dense decoder-layer residency and streaming slot handles.

use std::rc::Rc;

use mlx_bridge::MlxArray;

use super::dense_streaming_slots::DenseStreamingSlotLease;
use super::error::DenseStreamingError;

/// Layers a streamed forward holds at once: the one computing and the one
/// being read for it next. A structural count, not a memory amount; the
/// bytes come from the measured layer sizes.
pub const DENSE_STREAMING_LAYER_SLOT_COUNT: u64 = 2;

/// What probing a dense model's streamed layer found.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DenseLayerProbe {
    /// The `mlx_working_buffers` one streamed layer's forward needs; `None`
    /// when the limit could not hold the probe.
    pub mlx_working_buffer_bytes: Option<u64>,
    /// What one streamed forward adds beyond the resident tensors: the
    /// layer slots and the `mlx_working_buffers`.
    pub streamed_forward_reserve_bytes: u64,
}

/// Where a forward finds one decoder layer, generic over the family's layer
/// weights type.
pub enum DenseLayerWeights<LayerWeights> {
    Kept(Rc<LayerWeights>),
    Streamed(Box<LayerWeights>),
    StreamedSlot {
        weights: Box<LayerWeights>,
        slot_lease: DenseStreamingSlotLease,
    },
}

impl<LayerWeights> DenseLayerWeights<LayerWeights> {
    #[must_use]
    pub fn decoder_layer_weights(&self) -> &LayerWeights {
        match self {
            Self::Kept(kept_layer_weights) => kept_layer_weights,
            Self::Streamed(streamed_layer_weights) => streamed_layer_weights,
            Self::StreamedSlot { weights, .. } => weights,
        }
    }

    /// Whether the forward must submit after this layer so its read bytes
    /// free before the next streamed layer arrives.
    #[must_use]
    pub const fn is_streamed(&self) -> bool {
        matches!(self, Self::Streamed(_) | Self::StreamedSlot { .. })
    }

    /// Whether this layer's tensors alias a pre-mapped reusable `UInt8` Metal
    /// slab whose in-flight GPU roots must be registered on submission.
    #[must_use]
    pub const fn uses_pre_mapped_slot(&self) -> bool {
        matches!(self, Self::StreamedSlot { .. })
    }

    /// Registers submitted GPU roots reading this layer's pre-mapped slab so
    /// the slot waits for them before any later layer overwrites its bytes.
    pub fn record_slot_in_flight_roots(
        &self,
        roots: &[&MlxArray],
    ) -> Result<(), DenseStreamingError> {
        let Self::StreamedSlot { slot_lease, .. } = self else {
            return Ok(());
        };
        slot_lease.record_in_flight_roots(roots)
    }
}
