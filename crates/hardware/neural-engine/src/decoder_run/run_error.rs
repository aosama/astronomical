//! Why a decoder layer program could not be run.

use thiserror::Error;

use super::metal_ternary_lm_head::MetalTernaryLmHeadError;
use super::packed_ternary_lexicon::PackedTernaryLexiconError;
use super::token_sampling::TokenSamplingError;
use super::vision_position_table::VisionPositionTableError;
use crate::core_ml::CoreMlProgramError;
use crate::documents::decoder_layer::layer_error::DecoderLayerError;

#[derive(Debug, Error)]
pub enum DecoderRunError {
    #[error(transparent)]
    CoreMl(#[from] CoreMlProgramError),
    #[error(transparent)]
    Layer(#[from] DecoderLayerError),
    #[error(transparent)]
    Sampling(#[from] TokenSamplingError),
    #[error(transparent)]
    Lexicon(#[from] PackedTernaryLexiconError),
    #[error(transparent)]
    MetalLmHead(#[from] MetalTernaryLmHeadError),
    #[error(transparent)]
    VisionPosition(#[from] VisionPositionTableError),
    #[error("vision encoder failed: {0}")]
    Vision(String),
    #[error("Mixer OUT Neural Engine runner failed: {0}")]
    MixerOut(String),
    #[error("Attention-IN Neural Engine runner failed: {0}")]
    AttentionIn(String),
    #[error("Concurrent Apple Neural Engine overlap failed: {0}")]
    ConcurrentOverlap(String),
    #[error("visual token splice ran out of embeddings at visual token {consumed} of {available}")]
    VisualEmbeddingCountMismatch { consumed: usize, available: usize },
    #[error("a stateful decoder stack requires at least one chunk")]
    EmptyChunkStack,
    #[error("chunk {chunk_index} has token widths {actual_widths:?}, expected {expected_widths:?}")]
    MismatchedChunkWidths {
        chunk_index: usize,
        expected_widths: Vec<usize>,
        actual_widths: Vec<usize>,
    },
    #[error("stateful decoder chunks must include a single-token (width 1) function")]
    MissingSingleTokenFunction,
    #[error("invalid context tier layout: {reason}")]
    InvalidContextTierLayout { reason: &'static str },
    #[error("chunk has no bucket for context tier {tier_slots} and token width {token_count}")]
    MissingTierBucket {
        tier_slots: usize,
        token_count: usize,
    },
    #[error(
        "bucket install received {actual_programs} compiled programs for a stack of {expected_chunks} chunks"
    )]
    BucketInstallChunkCountMismatch {
        expected_chunks: usize,
        actual_programs: usize,
    },
    #[error("the program has no {feature_name} output")]
    MissingOutput { feature_name: &'static str },
    #[error("the program has no feature {feature_name}")]
    MissingNamedFeature { feature_name: String },
    #[error("a {program_kind} program was handed the state of a {state_kind} layer")]
    StateOfAnotherLayerKind {
        program_kind: &'static str,
        state_kind: &'static str,
    },
    #[error(
        "the program reads {program_slot_count} context slots where the layer keeps {state_slot_count}"
    )]
    ContextSlotCountMismatch {
        program_slot_count: usize,
        state_slot_count: usize,
    },
    #[error(
        "the program reads neither a convolution window nor rotary cosines, so it is no decoder layer"
    )]
    ProgramOfNoLayerKind,
    #[error(
        "reading {read_token_count} more tokens after {held_token_count} would pass the {slot_count} context slots"
    )]
    ContextFull {
        held_token_count: usize,
        read_token_count: usize,
        slot_count: usize,
    },
    #[error("{state_count} layer states were given for a stack of {layer_count} layers")]
    LayerCountMismatch {
        layer_count: usize,
        state_count: usize,
    },
    #[error("chunk index {chunk_index} is out of range for a stack of {chunk_count} chunks")]
    ChunkIndexOutOfBounds {
        chunk_index: usize,
        chunk_count: usize,
    },
    #[error("invalid decoder state snapshot or restore span: {reason}")]
    InvalidStateSpan { reason: &'static str },
    #[error("decoder state payload has {actual} fp16 elements, expected {expected}")]
    StateElementCountMismatch { expected: usize, actual: usize },
}
