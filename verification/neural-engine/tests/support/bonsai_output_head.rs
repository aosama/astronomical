//! The loaded output head of Ternary-Bonsai-2-2B (issue #2900, rung 4): one
//! Neural Engine program from the last layer's output for one token to the
//! logits of every token in the lexicon, read back slice by slice.

use std::error::Error;
use std::path::Path;
use std::time::Duration;

use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::documents::vocabulary_head::{
    FINAL_HIDDEN_STATES_NAME, logits_slice_name, vocabulary_head_graph,
};
use neural_engine::weights::half_precision::f16_bits_slice_to_f32;

use super::bonsai_layer_weights::bonsai_layer_shape;
use super::bonsai_lexicon::{BonsaiLexicon, LEXICON_SLICE_COUNT};
use super::graph_program_loading::loaded_on_the_neural_engine;

const EXPECTED_COMPILE_DURATION: Duration = Duration::from_secs(120);

pub(crate) struct BonsaiOutputHead {
    pub(crate) program: CoreMlGraphProgram,
    slice_token_count: usize,
    /// Weights a lookup table could not hold exactly.
    pub(crate) merged_weight_count: usize,
}

impl BonsaiOutputHead {
    /// Encodes the lexicon, writes the head and loads it for the CPU and the
    /// Neural Engine.
    pub(crate) fn load(
        lexicon: &BonsaiLexicon,
        directory: &Path,
        log_label: &str,
    ) -> Result<Self, Box<dyn Error>> {
        let head_slices = lexicon.head_slices();
        let graph =
            vocabulary_head_graph(bonsai_layer_shape(1), &lexicon.head_weights(&head_slices))?;
        let program = loaded_on_the_neural_engine(
            graph,
            directory,
            "bonsai_output_head",
            log_label,
            EXPECTED_COMPILE_DURATION,
        )?;
        Ok(Self {
            program,
            slice_token_count: lexicon.token_count() / LEXICON_SLICE_COUNT,
            merged_weight_count: head_slices.merged_weight_count,
        })
    }

    /// The logits of every token after the one whose `[hidden]` fp16 output
    /// of the last layer is `final_hidden_states`.
    pub(crate) fn logits(
        &mut self,
        final_hidden_states: &[u16],
    ) -> Result<Vec<f32>, Box<dyn Error>> {
        self.program
            .write_input(FINAL_HIDDEN_STATES_NAME, final_hidden_states)?;
        self.program.predict()?;
        let mut logits = Vec::with_capacity(self.slice_token_count * LEXICON_SLICE_COUNT);
        let mut slice_logits = vec![0_u16; self.slice_token_count];
        for slice_index in 0..LEXICON_SLICE_COUNT {
            self.program
                .read_output(&logits_slice_name(slice_index), &mut slice_logits)?;
            logits.extend(f16_bits_slice_to_f32(&slice_logits));
        }
        Ok(logits)
    }
}
