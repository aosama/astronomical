//! One run of one decoder layer program: write the residual stream and what
//! the layer continues from, predict, read the stream back and keep what the
//! next run continues from.
//!
//! A program is told apart by its inputs: a Gated DeltaNet program reads a
//! convolution window, a full-attention program reads rotary cosines.

use super::layer_run_state::{DeltaNetCarry, LayerRunState};
use super::run_error::DecoderRunError;
use crate::core_ml::CoreMlGraphProgram;
use crate::documents::decoder_layer::attention_context_slots::AttentionContextSlots;
use crate::documents::decoder_layer::attention_layer::{
    CONTEXT_KEYS_NAME, CONTEXT_MASK_NAME, CONTEXT_VALUES_NAME, NEW_KEYS_NAME, NEW_VALUES_NAME,
    ROTARY_COSINES_NAME, ROTARY_SINES_NAME,
};
use crate::documents::decoder_layer::deltanet_layer::{
    CONVOLUTION_WINDOW_NAME, NEXT_CONVOLUTION_WINDOW_NAME,
};
use crate::documents::decoder_layer::layer_interface::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use crate::documents::decoder_layer::rotary_position::rotary_tables;
use crate::documents::gated_delta_layout::{FINAL_STATE_NAME, INITIAL_STATE_NAME};
use crate::weights::half_precision::f32_slice_to_f16_bits;

pub(crate) fn refuse_mismatched_context_slots(
    program_slot_count: usize,
    state_slot_count: usize,
) -> Result<(), DecoderRunError> {
    if program_slot_count != state_slot_count {
        return Err(DecoderRunError::ContextSlotCountMismatch {
            program_slot_count,
            state_slot_count,
        });
    }
    Ok(())
}

/// The base of a full-attention layer's rotary angles, which the CPU needs
/// to fill a program's cosines and sines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotaryPositions {
    pub base: f32,
}

/// Runs `program` over `hidden_states`, the `[hidden][tokens]` fp16 residual
/// stream of its tokens, from `state`, and returns the layer's output stream.
/// `state` then holds what the layer's next run continues from.
pub fn run_layer_program(
    program: &mut CoreMlGraphProgram,
    state: &mut LayerRunState,
    hidden_states: &[u16],
    rotary_positions: RotaryPositions,
) -> Result<Vec<u16>, DecoderRunError> {
    let reads_convolution_window = program
        .interface()
        .input_index(CONVOLUTION_WINDOW_NAME)
        .is_some();
    program.write_input(HIDDEN_STATES_NAME, hidden_states)?;
    match (state, reads_convolution_window) {
        (LayerRunState::DeltaNet(carry), true) => run_deltanet(program, carry)?,
        (LayerRunState::Attention(context), false) => {
            run_attention(program, context, rotary_positions)?;
        }
        (state, reads_convolution_window) => {
            return Err(DecoderRunError::StateOfAnotherLayerKind {
                program_kind: if reads_convolution_window {
                    "Gated DeltaNet"
                } else {
                    "full-attention"
                },
                state_kind: state.kind_name(),
            });
        }
    }
    read_output(program, LAYER_OUTPUTS_NAME)
}

fn run_deltanet(
    program: &mut CoreMlGraphProgram,
    carry: &mut DeltaNetCarry,
) -> Result<(), DecoderRunError> {
    program.write_input(CONVOLUTION_WINDOW_NAME, &carry.convolution_window)?;
    program.write_input(INITIAL_STATE_NAME, &carry.recurrent_state)?;
    program.predict()?;
    program.read_output(NEXT_CONVOLUTION_WINDOW_NAME, &mut carry.convolution_window)?;
    program.read_output(FINAL_STATE_NAME, &mut carry.recurrent_state)?;
    Ok(())
}

/// Fills the rotary tables for the positions after the tokens `context`
/// holds, runs the program and appends its tokens' keys and values.
fn run_attention(
    program: &mut CoreMlGraphProgram,
    context: &mut AttentionContextSlots,
    rotary_positions: RotaryPositions,
) -> Result<(), DecoderRunError> {
    let sizes = attention_program_sizes(program)?;
    let tables = rotary_tables(
        context.held_token_count(),
        sizes.token_count,
        sizes.rotary_pair_count,
        rotary_positions.base,
    );
    program.write_input(ROTARY_COSINES_NAME, &f32_slice_to_f16_bits(&tables.cosines))?;
    program.write_input(ROTARY_SINES_NAME, &f32_slice_to_f16_bits(&tables.sines))?;
    if let Some(program_slot_count) = sizes.context_slot_count {
        refuse_mismatched_context_slots(program_slot_count, context.slot_count())?;
        program.write_input(CONTEXT_KEYS_NAME, context.keys())?;
        program.write_input(CONTEXT_VALUES_NAME, context.values())?;
        program.write_input(CONTEXT_MASK_NAME, context.mask())?;
    }
    program.predict()?;
    let new_keys = read_output(program, NEW_KEYS_NAME)?;
    let new_values = read_output(program, NEW_VALUES_NAME)?;
    context.append(&new_keys, &new_values)?;
    Ok(())
}

/// Refuses a run that would leave `state` holding more tokens than it has
/// context slots. A stack asks this of every layer before running any, so a
/// read that cannot finish leaves no layer ahead of the others.
pub(super) fn refuse_a_run_past_the_context(
    program: &CoreMlGraphProgram,
    state: &LayerRunState,
) -> Result<(), DecoderRunError> {
    let LayerRunState::Attention(context) = state else {
        return Ok(());
    };
    let read_token_count = attention_program_sizes(program)?.token_count;
    if context.held_token_count() + read_token_count > context.slot_count() {
        return Err(DecoderRunError::ContextFull {
            held_token_count: context.held_token_count(),
            read_token_count,
            slot_count: context.slot_count(),
        });
    }
    Ok(())
}

/// What a full-attention program's inputs say about it.
struct AttentionProgramSizes {
    rotary_pair_count: usize,
    token_count: usize,
    /// `None` for a program written with no context slots.
    context_slot_count: Option<usize>,
}

fn attention_program_sizes(
    program: &CoreMlGraphProgram,
) -> Result<AttentionProgramSizes, DecoderRunError> {
    let interface = program.interface();
    let Some(cosines_index) = interface.input_index(ROTARY_COSINES_NAME) else {
        return Err(DecoderRunError::ProgramOfNoLayerKind);
    };
    let cosines_feature = &interface.inputs()[cosines_index];
    let mut context_slot_count = None;
    if let Some(mask_index) = interface.input_index(CONTEXT_MASK_NAME) {
        context_slot_count = Some(interface.inputs()[mask_index].channel_count());
    }
    Ok(AttentionProgramSizes {
        rotary_pair_count: cosines_feature.channel_count(),
        token_count: cosines_feature.width(),
        context_slot_count,
    })
}

fn read_output(
    program: &mut CoreMlGraphProgram,
    feature_name: &'static str,
) -> Result<Vec<u16>, DecoderRunError> {
    let Some(output_index) = program.interface().output_index(feature_name) else {
        return Err(DecoderRunError::MissingOutput { feature_name });
    };
    let mut fp16_values = vec![0_u16; program.interface().outputs()[output_index].element_count()];
    program.read_output(feature_name, &mut fp16_values)?;
    Ok(fp16_values)
}

#[cfg(test)]
#[path = "layer_program_run_tests.rs"]
mod tests;
