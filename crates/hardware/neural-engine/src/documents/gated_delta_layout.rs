//! The shape, the feature names and the declared interface shared by the two
//! Gated DeltaNet programs of
//! issue #2900: the chunked one that reads a prompt and the one-token step that
//! writes a reply. Both keep the same recurrent state layout, so one program's
//! final state is the other's input.
//!
//! Every feature is channel-major `[1, channels, 1, width]`: the row
//! `head · dimension + d` holds one channel across the tokens, and the state's
//! row `head · value_dimension + dv` holds one value row across the key columns.
//! Both programs declare their features and clamp their log-decays here, so the
//! two cannot drift apart.

use thiserror::Error;

use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_operations::BinaryOperation;
use crate::graph_interface::GraphFeature;

pub const QUERIES_NAME: &str = "queries";
pub const KEYS_NAME: &str = "keys";
pub const VALUES_NAME: &str = "values";
pub const LOG_DECAYS_NAME: &str = "log_decays";
pub const UPDATE_RATES_NAME: &str = "update_rates";
pub const INITIAL_STATE_NAME: &str = "initial_state";
pub const RECURRENCE_OUTPUTS_NAME: &str = "recurrence_outputs";
pub const FINAL_STATE_NAME: &str = "final_state";

/// The heads of one DeltaNet layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedDeltaHeads {
    pub head_count: usize,
    pub key_dimension: usize,
    pub value_dimension: usize,
}

impl GatedDeltaHeads {
    #[must_use]
    pub fn key_channels(&self) -> usize {
        self.head_count * self.key_dimension
    }

    #[must_use]
    pub fn value_channels(&self) -> usize {
        self.head_count * self.value_dimension
    }
}

/// A prompt cut into `chunk_count` chunks of `chunk_token_count` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedDeltaChunking {
    heads: GatedDeltaHeads,
    chunk_token_count: usize,
    chunk_count: usize,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GatedDeltaLayoutError {
    #[error("every head, dimension and chunk count must be at least one, got {0:?}")]
    EmptyDimension(GatedDeltaHeads),
    #[error("a chunk of {0} tokens is not a power of two, which block doubling needs")]
    ChunkNotPowerOfTwo(usize),
}

impl GatedDeltaChunking {
    pub fn new(
        heads: GatedDeltaHeads,
        chunk_token_count: usize,
        chunk_count: usize,
    ) -> Result<Self, GatedDeltaLayoutError> {
        if heads.head_count == 0
            || heads.key_dimension == 0
            || heads.value_dimension == 0
            || chunk_count == 0
        {
            return Err(GatedDeltaLayoutError::EmptyDimension(heads));
        }
        if !chunk_token_count.is_power_of_two() {
            return Err(GatedDeltaLayoutError::ChunkNotPowerOfTwo(chunk_token_count));
        }
        Ok(Self {
            heads,
            chunk_token_count,
            chunk_count,
        })
    }

    #[must_use]
    pub fn heads(&self) -> GatedDeltaHeads {
        self.heads
    }

    #[must_use]
    pub fn chunk_token_count(&self) -> usize {
        self.chunk_token_count
    }

    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunk_count
    }

    #[must_use]
    pub fn token_count(&self) -> usize {
        self.chunk_token_count * self.chunk_count
    }
}

/// The lowest log-decay the programs pass on. `exp(−20)` is below fp16's
/// smallest value, so a stronger decay changes nothing, while a far larger
/// magnitude could reach infinity in a running sum and meet a zero mask entry
/// (`inf × 0` is NaN).
pub const LOWEST_LOG_DECAY: f32 = -20.0;

/// The six inputs both programs take, `width` tokens wide.
pub(crate) struct GatedDeltaGraphInputs {
    pub(crate) queries: GraphValue,
    pub(crate) keys: GraphValue,
    pub(crate) values: GraphValue,
    pub(crate) log_decays: GraphValue,
    pub(crate) update_rates: GraphValue,
    pub(crate) initial_state: GraphValue,
}

/// Single-chunk WY recurrence intermediates retained by speculative `verify_<W>`
/// graphs so `commit_delta_<W>` can materialize `S_a` for any accepted prefix
/// `1 <= a <= W` without re-running the layer.
pub(crate) struct GatedDeltaVerifyIntermediates {
    /// `[1, key_channels, 1, W]`
    pub(crate) keys_channel_major: GraphValue,
    /// `[1, value_channels, 1, W]`
    pub(crate) corrected_values_channel_major: GraphValue,
    /// `[1, head_count, 1, W]`
    pub(crate) cumulative_log_decays: GraphValue,
}

/// What either program's recurrence leaves: the outputs, channel-major
/// `[1, value_channels, 1, width]`, and the state in any shape holding
/// `value_channels × key_dimension` values.
pub(crate) struct GatedDeltaRecurrence {
    pub(crate) channel_major_outputs: GraphValue,
    pub(crate) final_state: GraphValue,
    pub(crate) verify_intermediates: Option<GatedDeltaVerifyIntermediates>,
}

pub(crate) fn declare_inputs(
    graph: &mut MilGraph,
    heads: GatedDeltaHeads,
    token_count: usize,
) -> Result<GatedDeltaGraphInputs, MilGraphError> {
    let key_channels = heads.key_channels();
    let value_channels = heads.value_channels();
    Ok(GatedDeltaGraphInputs {
        queries: graph.input(GraphFeature::new(QUERIES_NAME, key_channels, token_count)?),
        keys: graph.input(GraphFeature::new(KEYS_NAME, key_channels, token_count)?),
        values: graph.input(GraphFeature::new(VALUES_NAME, value_channels, token_count)?),
        log_decays: graph.input(GraphFeature::new(
            LOG_DECAYS_NAME,
            heads.head_count,
            token_count,
        )?),
        update_rates: graph.input(GraphFeature::new(
            UPDATE_RATES_NAME,
            heads.head_count,
            token_count,
        )?),
        initial_state: graph.input(GraphFeature::new(
            INITIAL_STATE_NAME,
            value_channels,
            heads.key_dimension,
        )?),
    })
}

/// Declares the outputs, `recurrence_outputs` already channel-major and the
/// state in any shape holding `value_channels × key_dimension` values.
pub(crate) fn declare_outputs(
    graph: &mut MilGraph,
    heads: GatedDeltaHeads,
    recurrence_outputs: &GraphValue,
    final_state: &GraphValue,
) -> Result<(), MilGraphError> {
    graph.output(RECURRENCE_OUTPUTS_NAME, recurrence_outputs)?;
    let final_state_feature = graph.reshape(
        final_state,
        &[1, heads.value_channels(), 1, heads.key_dimension],
    )?;
    graph.output(FINAL_STATE_NAME, &final_state_feature)
}

/// `log g` held to `[LOWEST_LOG_DECAY, 0]`.
pub(crate) fn clamped_log_decays(
    graph: &mut MilGraph,
    log_decays: &GraphValue,
) -> Result<GraphValue, MilGraphError> {
    let lowest_log_decay = graph.fp16_scalar(LOWEST_LOG_DECAY);
    let no_growth = graph.fp16_scalar(0.0);
    let floored = graph.binary(BinaryOperation::Maximum, log_decays, &lowest_log_decay)?;
    graph.binary(BinaryOperation::Minimum, &floored, &no_growth)
}

#[cfg(test)]
#[path = "gated_delta_layout_tests.rs"]
mod tests;
