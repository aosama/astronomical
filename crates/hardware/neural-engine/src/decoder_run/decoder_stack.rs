//! Every decoder layer of a model as loaded programs, run in order: a block
//! of prompt tokens through each layer's prompt program, or one token
//! through each layer's reply program. Each layer keeps its own state, so the
//! two kinds of run can follow each other in any order.

use super::layer_program_run::{RotaryPositions, refuse_a_run_past_the_context, run_layer_program};
use super::layer_run_state::LayerRunState;
use super::run_error::DecoderRunError;
use crate::core_ml::CoreMlGraphProgram;

/// One layer's two programs and the state they share.
pub struct LayerPrograms {
    /// Reads a block of prompt tokens.
    pub prompt: CoreMlGraphProgram,
    /// Reads one token.
    pub reply: CoreMlGraphProgram,
    pub state: LayerRunState,
}

/// The layers in order, first to last.
pub struct DecoderStack {
    layers: Vec<LayerPrograms>,
    rotary_positions: RotaryPositions,
}

impl DecoderStack {
    #[must_use]
    pub fn new(layers: Vec<LayerPrograms>, rotary_positions: RotaryPositions) -> Self {
        Self {
            layers,
            rotary_positions,
        }
    }

    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Reads one block of prompt tokens, `[hidden][block tokens]` fp16 token
    /// meanings, and returns the last layer's output for them.
    pub fn read_prompt_block(
        &mut self,
        token_meanings: &[u16],
    ) -> Result<Vec<u16>, DecoderRunError> {
        self.refuse_a_prompt_block_past_the_context()?;
        let mut hidden_states = token_meanings.to_vec();
        for layer in &mut self.layers {
            hidden_states = run_layer_program(
                &mut layer.prompt,
                &mut layer.state,
                &hidden_states,
                self.rotary_positions,
            )?;
        }
        Ok(hidden_states)
    }

    /// The same read, returning every layer's output in order, for a
    /// measurement that looks for the layer where the stack drifts.
    pub fn read_prompt_block_keeping_every_layer(
        &mut self,
        token_meanings: &[u16],
    ) -> Result<Vec<Vec<u16>>, DecoderRunError> {
        self.refuse_a_prompt_block_past_the_context()?;
        let mut layer_outputs: Vec<Vec<u16>> = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            let layer_input = match layer_outputs.last() {
                Some(previous_output) => previous_output.as_slice(),
                None => token_meanings,
            };
            let layer_output = run_layer_program(
                &mut layer.prompt,
                &mut layer.state,
                layer_input,
                self.rotary_positions,
            )?;
            layer_outputs.push(layer_output);
        }
        Ok(layer_outputs)
    }

    /// Reads one token's `[hidden]` fp16 meaning and returns the last
    /// layer's output for it.
    pub fn read_token(&mut self, token_meaning: &[u16]) -> Result<Vec<u16>, DecoderRunError> {
        for layer in &self.layers {
            refuse_a_run_past_the_context(&layer.reply, &layer.state)?;
        }
        let mut hidden_states = token_meaning.to_vec();
        for layer in &mut self.layers {
            hidden_states = run_layer_program(
                &mut layer.reply,
                &mut layer.state,
                &hidden_states,
                self.rotary_positions,
            )?;
        }
        Ok(hidden_states)
    }

    fn refuse_a_prompt_block_past_the_context(&self) -> Result<(), DecoderRunError> {
        for layer in &self.layers {
            refuse_a_run_past_the_context(&layer.prompt, &layer.state)?;
        }
        Ok(())
    }

    /// Puts every layer back where `empty_states` has it, one state a layer
    /// in order, so the same programs can read another prompt.
    pub fn restart(&mut self, empty_states: Vec<LayerRunState>) -> Result<(), DecoderRunError> {
        if empty_states.len() != self.layers.len() {
            return Err(DecoderRunError::LayerCountMismatch {
                layer_count: self.layers.len(),
                state_count: empty_states.len(),
            });
        }
        for (layer, empty_state) in self.layers.iter_mut().zip(empty_states) {
            layer.state = empty_state;
        }
        Ok(())
    }
}

/// The last token's `[channels]` column of channel-major `[channels][tokens]`
/// values: what the output head reads after a prompt block.
#[must_use]
pub fn last_token_column(channel_major: &[u16], token_count: usize) -> Vec<u16> {
    if token_count == 0 {
        return Vec::new();
    }
    let mut column = Vec::with_capacity(channel_major.len() / token_count);
    for channel_values in channel_major.chunks_exact(token_count) {
        column.push(channel_values[token_count - 1]);
    }
    column
}

#[cfg(test)]
#[path = "decoder_stack_tests.rs"]
mod tests;
