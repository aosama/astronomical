//! Shape, attention layout, weight encoding, and error definitions for pure-ANE
//! DFlash2 speculative drafter packages (`drafter.mlmodelc`, issue #3506).

use thiserror::Error;

use crate::documents::decoder_layer::layer_error::DecoderLayerError;
use crate::documents::mil_graph::MilGraphError;
use crate::documents::mil_graph_quantization::SymmetricInt8WeightError;
use crate::graph_interface::GraphInterfaceError;

/// Default token batch width for bulk prompt-tail context ingestion into the
/// drafter's per-layer `MLState` KV caches (`ingest_context_64`).
pub const DRAFTER_INGEST_CONTEXT_WIDTH: usize = 64;

/// Extra KV slots reserved past `sliding_window` so `ingest_context_64` and
/// `draft_round_<W>` never overflow before host-side sliding-window compaction.
pub const DRAFTER_KV_COMPACTION_HEADROOM: usize = 256;

/// Per-layer attention span inside a DFlash2 drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterLayerAttentionKind {
    SlidingWindow,
    Full,
}

/// On-ANE weight encoding for drafter linear projections (`conv1x1`).
///
/// Every encoding uses output-channel-only grouping so Core ML keeps 100% of
/// operations on the Apple Neural Engine (`off_ane = 0`; see `mil_graph_compression.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterWeightEncoding {
    /// Per-output-channel symmetric signed int8 (`constexpr_blockwise_shift_scale`).
    SymmetricInt8,
    /// 4-bit `constexpr_lut_to_dense` with one 16-entry palette per `rows_per_table` output rows.
    Lut4OutputGroup { rows_per_table: usize },
    /// 6-bit `constexpr_lut_to_dense` with one 64-entry palette per `rows_per_table` output rows.
    Lut6OutputGroup { rows_per_table: usize },
    /// Uncompressed fp16 weights (for tiny unit tests or exact fp16 reference checks).
    Fp16,
}

/// Complete architectural shape of a DFlash2 drafter.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlashDrafterShape {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub attention_head_count: usize,
    pub key_value_head_count: usize,
    pub head_dimension: usize,
    pub block_size: usize,
    pub target_tap_count: usize,
    pub sliding_window: usize,
    pub kv_slot_count: usize,
    pub ingest_context_width: usize,
    pub layer_attention: Vec<DrafterLayerAttentionKind>,
    pub block_is_causal: bool,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: Option<usize>,
    pub rms_norm_epsilon: f32,
    pub rope_theta: f32,
}

impl DFlashDrafterShape {
    /// Validates all shape invariants required for pure-ANE execution.
    pub fn validate(&self) -> Result<(), DFlashDrafterError> {
        self.validate_dimensions()?;
        self.validate_sequence_and_conv()
    }

    fn validate_dimensions(&self) -> Result<(), DFlashDrafterError> {
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.attention_head_count == 0
            || self.key_value_head_count == 0
            || self.head_dimension == 0
            || !self.head_dimension.is_multiple_of(2)
            || !self
                .attention_head_count
                .is_multiple_of(self.key_value_head_count)
        {
            return Err(DFlashDrafterError::InvalidShape(
                "head, hidden, or intermediate dimensions are invalid",
            ));
        }
        Ok(())
    }

    fn validate_sequence_and_conv(&self) -> Result<(), DFlashDrafterError> {
        if self.block_size < 2 || self.target_tap_count == 0 || self.layer_attention.is_empty() {
            return Err(DFlashDrafterError::InvalidShape(
                "block_size must be >= 2 with at least one tap and one layer",
            ));
        }
        if self.conv_kernel_size == 0
            || self.conv_group_size == 0
            || !self.hidden_size.is_multiple_of(self.conv_group_size)
        {
            return Err(DFlashDrafterError::InvalidShape(
                "convolution group_size must evenly divide hidden_size",
            ));
        }
        let min_slots = self
            .sliding_window
            .max(self.ingest_context_width)
            .max(self.block_size);
        if self.kv_slot_count < min_slots || self.ingest_context_width == 0 {
            return Err(DFlashDrafterError::InvalidShape(
                "kv_slot_count must accommodate sliding_window, ingest_context_width, and block_size",
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layer_attention.len()
    }

    #[must_use]
    pub fn query_channels(&self) -> usize {
        self.attention_head_count * self.head_dimension
    }

    #[must_use]
    pub fn key_value_channels(&self) -> usize {
        self.key_value_head_count * self.head_dimension
    }

    #[must_use]
    pub fn queries_per_key_value_head(&self) -> usize {
        self.attention_head_count / self.key_value_head_count
    }

    #[must_use]
    pub fn rotary_pair_count(&self) -> usize {
        self.head_dimension / 2
    }

    #[must_use]
    pub fn conv_group_count(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    #[must_use]
    pub fn predicted_kernel_channels(&self) -> usize {
        2 * self.conv_kernel_size * self.conv_group_count()
    }

    #[must_use]
    pub fn proposal_slot_count(&self) -> usize {
        self.block_size - 1
    }

    #[must_use]
    pub fn has_full_attention_layer(&self) -> bool {
        self.layer_attention
            .contains(&DrafterLayerAttentionKind::Full)
    }

    #[must_use]
    pub fn has_sliding_attention_layer(&self) -> bool {
        self.layer_attention
            .contains(&DrafterLayerAttentionKind::SlidingWindow)
    }
}

/// Errors produced when validating or building a pure-ANE DFlash2 drafter package.
#[derive(Debug, Error)]
pub enum DFlashDrafterError {
    #[error("invalid DFlash2 drafter shape: {0}")]
    InvalidShape(&'static str),
    #[error("drafter weight `{name}` expected {expected} values, got {actual}")]
    WeightLength {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("expected {expected} drafter layers, got {actual}")]
    LayerCountMismatch { expected: usize, actual: usize },
    #[error("missing candidate selector projection weight for selector_rank {0}")]
    MissingSelectorProjection(usize),
    #[error(transparent)]
    Graph(#[from] MilGraphError),
    #[error(transparent)]
    Interface(#[from] GraphInterfaceError),
    #[error(transparent)]
    DecoderLayer(#[from] DecoderLayerError),
    #[error(transparent)]
    Quantization(#[from] SymmetricInt8WeightError),
}
