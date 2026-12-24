//! Why a decoder layer program could not be written.

use thiserror::Error;

use crate::documents::gated_delta_layout::GatedDeltaLayoutError;
use crate::documents::mil_graph::MilGraphError;
use crate::graph_interface::GraphInterfaceError;

#[derive(Debug, Error)]
pub enum DecoderLayerError {
    #[error(transparent)]
    Graph(#[from] MilGraphError),
    #[error(transparent)]
    Interface(#[from] GraphInterfaceError),
    #[error(transparent)]
    RecurrenceLayout(#[from] GatedDeltaLayoutError),
    #[error("the {weight_name} weight holds {actual} values where the layer needs {expected}")]
    WeightLength {
        weight_name: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("{channel_count} channels do not split into rotation blocks of {block_size}")]
    UnevenRotationBlocks {
        channel_count: usize,
        block_size: usize,
    },
    #[error("a rotation block of {block_size} is not a power of two")]
    RotationBlockNotPowerOfTwo { block_size: usize },
    #[error("rotation sign {sign_index} is {sign}, where a Prism rotation holds only +1 and −1")]
    RotationSignNotUnit { sign_index: usize, sign: f32 },
    #[error("{token_count} tokens are not whole recurrence chunks of {chunk_token_count}")]
    TokensNotWholeChunks {
        token_count: usize,
        chunk_token_count: usize,
    },
    #[error(
        "lexicon slice {slice_index} holds {slice_token_count} tokens, more than the \
         {maximum_token_count} one Neural Engine axis takes"
    )]
    LexiconSliceTooWide {
        slice_index: usize,
        slice_token_count: usize,
        maximum_token_count: usize,
    },
    #[error("the output head was given no lexicon slices, so it would score no token")]
    NoLexiconSlices,
    #[error("a stacked decoder program was given no layers")]
    EmptyDecoderStack,
    #[error(
        "{rotary_dimension} rotary dimensions do not pair up inside a head of {head_dimension}"
    )]
    RotaryDimensionsOutsideHead {
        rotary_dimension: usize,
        head_dimension: usize,
    },
    #[error(
        "{new_token_count} more tokens do not fit {slot_count} context slots holding \
         {held_token_count}"
    )]
    ContextSlotsFull {
        slot_count: usize,
        held_token_count: usize,
        new_token_count: usize,
    },
    #[error(
        "{key_count} key values and {value_count} value values are not whole tokens of \
         {key_value_channels} channels each"
    )]
    ContextTokensNotWhole {
        key_count: usize,
        value_count: usize,
        key_value_channels: usize,
    },
    #[error(
        "{query_head_count} query heads do not split evenly over {key_value_head_count} \
         key-value heads"
    )]
    UnevenQueryGroups {
        query_head_count: usize,
        key_value_head_count: usize,
    },
    #[error(
        "{value_head_count} DeltaNet value heads do not split evenly over {key_head_count} \
         key heads"
    )]
    UnevenDeltaNetKeyGroups {
        value_head_count: usize,
        key_head_count: usize,
    },
    #[error(
        "banked attention declared {archive_bank_count} archive banks without an archive bank mask"
    )]
    MissingArchiveBankMask { archive_bank_count: usize },
    #[error("residual_scale must be finite and within (0.0, 1.0], got {residual_scale}")]
    InvalidResidualScale { residual_scale: f32 },
    #[error("deltanet commit accepted_count={accepted_count} must lie in 1..={verify_width}")]
    InvalidCommitAcceptedCount {
        accepted_count: usize,
        verify_width: usize,
    },
    #[error(
        "deferred deltanet verification requires a single recurrence chunk (token_count > 1 and <= recurrence_chunk_token_count), got token_count={token_count}"
    )]
    DeferredDeltaNetVerifyUnsupportedWidth { token_count: usize },
    #[error(
        "the {weight_name} lookup tables cover {covered_inputs} inputs to {output_channels:?} \
         outputs, where the layer has {expected_inputs} inputs and {expected_outputs} outputs"
    )]
    ProjectionPartsMismatch {
        weight_name: &'static str,
        covered_inputs: usize,
        output_channels: Vec<usize>,
        expected_inputs: usize,
        expected_outputs: usize,
    },
}

/// Refuses a weight whose length is not what the layer's shape needs.
pub(crate) fn expect_length(
    weight_name: &'static str,
    weight_values: &[f32],
    expected: usize,
) -> Result<(), DecoderLayerError> {
    if weight_values.len() == expected {
        Ok(())
    } else {
        Err(DecoderLayerError::WeightLength {
            weight_name,
            expected,
            actual: weight_values.len(),
        })
    }
}
