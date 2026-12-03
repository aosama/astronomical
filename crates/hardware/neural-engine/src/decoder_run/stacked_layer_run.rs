//! One prediction of a program that holds several decoder layers.
//!
//! The residual stream is written once and read once. Each layer's state is
//! still written and read, because it has to reach the next token, but it no
//! longer rides through the CPU between layers of the same token.

use super::layer_program_run::{RotaryPositions, refuse_mismatched_context_slots};
use super::layer_run_state::{DeltaNetCarry, LayerRunState};
use super::run_error::DecoderRunError;
use crate::core_ml::CoreMlGraphProgram;
use crate::documents::decoder_layer::attention_context_slots::AttentionContextSlots;
use crate::documents::decoder_layer::attention_layer::{
    CONTEXT_MASK_NAME, NEW_KEYS_NAME, NEW_VALUES_NAME, ROTARY_COSINES_NAME, ROTARY_SINES_NAME,
};
use crate::documents::decoder_layer::causal_attention::{CONTEXT_KEYS_NAME, CONTEXT_VALUES_NAME};
use crate::documents::decoder_layer::deltanet_layer::{
    CONVOLUTION_WINDOW_NAME, NEXT_CONVOLUTION_WINDOW_NAME,
};
use crate::documents::decoder_layer::feature_names::layer_feature_name;
use crate::documents::decoder_layer::layer_interface::{HIDDEN_STATES_NAME, LAYER_OUTPUTS_NAME};
use crate::documents::decoder_layer::rotary_position::rotary_tables;
use crate::documents::gated_delta_layout::{FINAL_STATE_NAME, INITIAL_STATE_NAME};
use crate::weights::half_precision::f32_slice_to_f16_bits;

#[cfg(test)]
#[path = "stacked_layer_run_tests.rs"]
mod tests;

/// Runs `program` over `hidden_states` through every layer in `states`, in
/// order, and returns the last layer's output. `states` then hold what the
/// next token continues from.
pub fn run_stacked_layers(
    program: &mut CoreMlGraphProgram,
    states: &mut [LayerRunState],
    hidden_states: &[u16],
    rotary_positions: RotaryPositions,
) -> Result<Vec<u16>, DecoderRunError> {
    let token_count = hidden_width(program)?;
    let layer_count = stacked_layer_count(program);
    if states.len() != layer_count {
        return Err(DecoderRunError::LayerCountMismatch {
            layer_count,
            state_count: states.len(),
        });
    }
    refuse_a_stacked_run_past_the_context(program, states, token_count)?;
    program.write_input(HIDDEN_STATES_NAME, hidden_states)?;
    write_every_layer(program, states, rotary_positions, token_count)?;
    program.predict()?;
    read_every_layer(program, states)?;
    read_named_output(program, LAYER_OUTPUTS_NAME)
}

fn write_every_layer(
    program: &mut CoreMlGraphProgram,
    states: &[LayerRunState],
    rotary_positions: RotaryPositions,
    token_count: usize,
) -> Result<(), DecoderRunError> {
    for (layer_index, state) in states.iter().enumerate() {
        match state {
            LayerRunState::DeltaNet(carry) => write_deltanet(program, layer_index, carry)?,
            LayerRunState::Attention(context) => {
                write_attention(program, layer_index, context, rotary_positions, token_count)?
            }
        }
    }
    Ok(())
}

fn read_every_layer(
    program: &mut CoreMlGraphProgram,
    states: &mut [LayerRunState],
) -> Result<(), DecoderRunError> {
    for (layer_index, state) in states.iter_mut().enumerate() {
        match state {
            LayerRunState::DeltaNet(carry) => read_deltanet(program, layer_index, carry)?,
            LayerRunState::Attention(context) => read_attention(program, layer_index, context)?,
        }
    }
    Ok(())
}

fn write_deltanet(
    program: &mut CoreMlGraphProgram,
    layer_index: usize,
    carry: &DeltaNetCarry,
) -> Result<(), DecoderRunError> {
    program.write_input(
        &layer_feature_name(CONVOLUTION_WINDOW_NAME, layer_index),
        &carry.convolution_window,
    )?;
    program.write_input(
        &layer_feature_name(INITIAL_STATE_NAME, layer_index),
        &carry.recurrent_state,
    )?;
    Ok(())
}

fn read_deltanet(
    program: &mut CoreMlGraphProgram,
    layer_index: usize,
    carry: &mut DeltaNetCarry,
) -> Result<(), DecoderRunError> {
    program.read_output(
        &layer_feature_name(NEXT_CONVOLUTION_WINDOW_NAME, layer_index),
        &mut carry.convolution_window,
    )?;
    program.read_output(
        &layer_feature_name(FINAL_STATE_NAME, layer_index),
        &mut carry.recurrent_state,
    )?;
    Ok(())
}

fn write_attention(
    program: &mut CoreMlGraphProgram,
    layer_index: usize,
    context: &AttentionContextSlots,
    rotary_positions: RotaryPositions,
    token_count: usize,
) -> Result<(), DecoderRunError> {
    let rotary_pair_count = feature_channel_count(
        program,
        &layer_feature_name(ROTARY_COSINES_NAME, layer_index),
        true,
    )?;
    let tables = rotary_tables(
        context.held_token_count(),
        token_count,
        rotary_pair_count,
        rotary_positions.base,
    );
    program.write_input(
        &layer_feature_name(ROTARY_COSINES_NAME, layer_index),
        &f32_slice_to_f16_bits(&tables.cosines),
    )?;
    program.write_input(
        &layer_feature_name(ROTARY_SINES_NAME, layer_index),
        &f32_slice_to_f16_bits(&tables.sines),
    )?;
    let mask_name = layer_feature_name(CONTEXT_MASK_NAME, layer_index);
    if program.interface().input_index(&mask_name).is_some() {
        let program_slot_count = feature_channel_count(program, &mask_name, true)?;
        refuse_mismatched_context_slots(program_slot_count, context.slot_count())?;
        program.write_input(
            &layer_feature_name(CONTEXT_KEYS_NAME, layer_index),
            context.keys(),
        )?;
        program.write_input(
            &layer_feature_name(CONTEXT_VALUES_NAME, layer_index),
            context.values(),
        )?;
        program.write_input(&mask_name, context.mask())?;
    }
    Ok(())
}

fn read_attention(
    program: &mut CoreMlGraphProgram,
    layer_index: usize,
    context: &mut AttentionContextSlots,
) -> Result<(), DecoderRunError> {
    let new_keys = read_named_output(program, &layer_feature_name(NEW_KEYS_NAME, layer_index))?;
    let new_values = read_named_output(program, &layer_feature_name(NEW_VALUES_NAME, layer_index))?;
    context.append(&new_keys, &new_values)?;
    Ok(())
}

fn refuse_a_stacked_run_past_the_context(
    program: &CoreMlGraphProgram,
    states: &[LayerRunState],
    token_count: usize,
) -> Result<(), DecoderRunError> {
    for (layer_index, state) in states.iter().enumerate() {
        let LayerRunState::Attention(context) = state else {
            continue;
        };
        let mask_name = layer_feature_name(CONTEXT_MASK_NAME, layer_index);
        if program.interface().input_index(&mask_name).is_none() {
            continue;
        }
        if context.held_token_count() + token_count > context.slot_count() {
            return Err(DecoderRunError::ContextFull {
                held_token_count: context.held_token_count(),
                read_token_count: token_count,
                slot_count: context.slot_count(),
            });
        }
    }
    Ok(())
}

/// How many indexed layers the program declares, counted until a layer index
/// has neither a convolution window nor rotary cosines.
fn stacked_layer_count(program: &CoreMlGraphProgram) -> usize {
    let mut layer_count = 0;
    loop {
        let convolution_name = layer_feature_name(CONVOLUTION_WINDOW_NAME, layer_count);
        let rotary_name = layer_feature_name(ROTARY_COSINES_NAME, layer_count);
        let interface = program.interface();
        let has_layer = interface.input_index(&convolution_name).is_some()
            || interface.input_index(&rotary_name).is_some();
        if !has_layer {
            return layer_count;
        }
        layer_count += 1;
    }
}

fn hidden_width(program: &CoreMlGraphProgram) -> Result<usize, DecoderRunError> {
    feature_width(program, HIDDEN_STATES_NAME, true)
}

fn feature_width(
    program: &CoreMlGraphProgram,
    feature_name: &str,
    is_input: bool,
) -> Result<usize, DecoderRunError> {
    Ok(named_feature(program, feature_name, is_input)?.width())
}

fn feature_channel_count(
    program: &CoreMlGraphProgram,
    feature_name: &str,
    is_input: bool,
) -> Result<usize, DecoderRunError> {
    Ok(named_feature(program, feature_name, is_input)?.channel_count())
}

fn named_feature<'program>(
    program: &'program CoreMlGraphProgram,
    feature_name: &str,
    is_input: bool,
) -> Result<&'program crate::graph_interface::GraphFeature, DecoderRunError> {
    let interface = program.interface();
    let feature_index = if is_input {
        interface.input_index(feature_name)
    } else {
        interface.output_index(feature_name)
    };
    let Some(feature_index) = feature_index else {
        return Err(DecoderRunError::MissingNamedFeature {
            feature_name: feature_name.to_owned(),
        });
    };
    let features = if is_input {
        interface.inputs()
    } else {
        interface.outputs()
    };
    Ok(&features[feature_index])
}

fn read_named_output(
    program: &mut CoreMlGraphProgram,
    feature_name: &str,
) -> Result<Vec<u16>, DecoderRunError> {
    let element_count = named_feature(program, feature_name, false)?.element_count();
    let mut fp16_values = vec![0_u16; element_count];
    program.read_output(feature_name, &mut fp16_values)?;
    Ok(fp16_values)
}
