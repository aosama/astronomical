//! Why a decoder layer program could not be run.

use thiserror::Error;

use crate::core_ml::CoreMlProgramError;
use crate::documents::decoder_layer::layer_error::DecoderLayerError;

#[derive(Debug, Error)]
pub enum DecoderRunError {
    #[error(transparent)]
    CoreMl(#[from] CoreMlProgramError),
    #[error(transparent)]
    Layer(#[from] DecoderLayerError),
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
}
