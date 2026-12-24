//! The output head of a Prism ternary checkpoint as one ML Program (issue
//! #2900): the final normalization, the Prism rotation and the ternary
//! projection onto the vocabulary, for each token of the last layer's output
//! it is written for (one, when only the next token is wanted).
//!
//! ```text
//! logits = W R rms_norm(x)
//! ```
//!
//! `W` is the token lexicon the embedding lookup also reads. It has a row a
//! token, far more than one Neural Engine axis holds, so the program takes it
//! as slices of rows and returns one output a slice. The CPU reads the slices
//! end to end to pick the next token.

use super::decoder_layer::hadamard_rotation::hadamard_rotated;
use super::decoder_layer::layer_error::{DecoderLayerError, expect_length};
use super::decoder_layer::layer_shape::DecoderLayerShape;
use super::decoder_layer::root_mean_square_norm::weighted_root_mean_square_norm;
use super::decoder_layer::ternary_projection::lookup_table_projection;
use super::mil_graph::MilGraph;
use super::mil_multi_function::{MilMultiFunctionProgram, MultiFunctionInterfaces};
use super::package_layout::MlProgramPackageContents;
use crate::graph_interface::{GraphFeature, GraphInterface};
use crate::weights::shared_lookup_tables::SharedLookupTables;

pub const FINAL_HIDDEN_STATES_NAME: &str = "final_hidden_states";
/// The widest axis a Neural Engine tensor may have, which bounds a slice's rows.
pub const MAXIMUM_SLICE_TOKEN_COUNT: usize = 16_384;

const CHANNEL_AXIS: usize = 1;

/// The head's weights, the lexicon in lookup-table form. Each output slice holds
/// one or more contraction parts across `hidden_channels` so wide heads
/// (`hidden_channels > 2048`, e.g. 4B and 9B) keep each LUT under 256 distinct
/// entries and under ANE's 32 MiB SRAM comfort zone.
#[derive(Clone, Copy, Debug)]
pub struct VocabularyHeadWeights<'weights> {
    pub final_norm_gain: &'weights [f32],
    /// The rotation in front of the lexicon.
    pub hidden_signs: &'weights [f32],
    /// `[slice tokens][part inputs]` contraction parts for each slice, in token order.
    pub lexicon_slices: &'weights [Vec<SharedLookupTables>],
}

/// The name of the output holding slice `slice_index`'s logits.
#[must_use]
pub fn logits_slice_name(slice_index: usize) -> String {
    format!("logits_slice_{slice_index}")
}

/// Reconstructs the [`GraphInterface`] declared by a pre-compiled vocabulary
/// head without rebuilding its MIL graph.
pub fn vocabulary_head_interface(
    hidden_channels: usize,
    token_count: usize,
    vocabulary_size: usize,
    slice_count: usize,
) -> Result<GraphInterface, DecoderLayerError> {
    if slice_count == 0 || !vocabulary_size.is_multiple_of(slice_count) {
        return Err(DecoderLayerError::NoLexiconSlices);
    }
    let slice_token_count = vocabulary_size / slice_count;
    let inputs = vec![GraphFeature::new(
        FINAL_HIDDEN_STATES_NAME,
        hidden_channels,
        token_count,
    )?];
    let mut outputs = Vec::with_capacity(slice_count);
    for slice_index in 0..slice_count {
        outputs.push(GraphFeature::new(
            &logits_slice_name(slice_index),
            slice_token_count,
            token_count,
        )?);
    }
    Ok(GraphInterface::new(inputs, outputs)?)
}

/// Writes the head for `layer_shape.token_count` tokens of the last layer's
/// output, one `[1, slice tokens, 1, tokens]` output a lexicon slice.
pub fn vocabulary_head_graph(
    layer_shape: DecoderLayerShape,
    weights: &VocabularyHeadWeights<'_>,
) -> Result<MilGraph, DecoderLayerError> {
    vocabulary_head_graph_with_projections(layer_shape, weights, false)
}

/// Function descriptor inside a multifunction vocabulary output head package.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VocabularyHeadFunctionSpec<'name> {
    pub name: &'name str,
    pub token_count: usize,
    /// `true` for target hidden states (`main`, `verify_<W>`); `false` for
    /// DFlash2 drafter proposal hidden states (`draft_<W-1>`), which are
    /// already normalized by the drafter's own final RMSNorm.
    pub apply_final_norm: bool,
}

/// Builds a multifunction `output_head` Core ML package whose functions share
/// one deduplicated `weights/weight.bin` (for example `main` at `T = 1`,
/// `verify_<W>` at `T = W`, and `draft_<W-1>` at `T = W - 1` without
/// `final_norm`).
pub fn vocabulary_head_multifunction_package(
    base_layer_shape: DecoderLayerShape,
    weights: &VocabularyHeadWeights<'_>,
    function_specs: &[VocabularyHeadFunctionSpec<'_>],
    default_function_name: &str,
    use_convolution_projections: bool,
) -> Result<(MultiFunctionInterfaces, MlProgramPackageContents), DecoderLayerError> {
    if function_specs.is_empty() {
        return Err(DecoderLayerError::EmptyDecoderStack);
    }
    let mut multi_program = MilMultiFunctionProgram::new();
    for spec in function_specs {
        let mut graph = multi_program.start_function();
        if use_convolution_projections {
            graph.use_convolution_projections();
        }
        let shape = DecoderLayerShape {
            token_count: spec.token_count,
            ..base_layer_shape
        };
        write_vocabulary_head_graph(&mut graph, shape, weights, spec.apply_final_norm)?;
        multi_program.commit_function(spec.name, graph)?;
    }
    Ok(multi_program.finish(default_function_name)?)
}

/// Same as [`vocabulary_head_graph`], with a choice of 1x1 convolution or
/// matmul for the lexicon slice projections.
pub fn vocabulary_head_graph_with_projections(
    layer_shape: DecoderLayerShape,
    weights: &VocabularyHeadWeights<'_>,
    use_convolution_projections: bool,
) -> Result<MilGraph, DecoderLayerError> {
    let mut graph = MilGraph::new();
    if use_convolution_projections {
        graph.use_convolution_projections();
    }
    write_vocabulary_head_graph(&mut graph, layer_shape, weights, true)?;
    Ok(graph)
}

fn write_vocabulary_head_graph(
    graph: &mut MilGraph,
    layer_shape: DecoderLayerShape,
    weights: &VocabularyHeadWeights<'_>,
    apply_final_norm: bool,
) -> Result<(), DecoderLayerError> {
    if apply_final_norm {
        expect_length(
            "final norm gain",
            weights.final_norm_gain,
            layer_shape.hidden_channels,
        )?;
    }
    if weights.lexicon_slices.is_empty() {
        return Err(DecoderLayerError::NoLexiconSlices);
    }
    let final_hidden_states = graph.input(GraphFeature::new(
        FINAL_HIDDEN_STATES_NAME,
        layer_shape.hidden_channels,
        layer_shape.token_count,
    )?);
    let head_input = if apply_final_norm {
        weighted_root_mean_square_norm(
            graph,
            &final_hidden_states,
            CHANNEL_AXIS,
            weights.final_norm_gain,
            layer_shape.rms_norm_epsilon,
        )?
    } else {
        final_hidden_states
    };
    let rotated = hadamard_rotated(
        graph,
        &head_input,
        weights.hidden_signs,
        layer_shape.rotation_block_size,
    )?;
    for (slice_index, slice_parts) in weights.lexicon_slices.iter().enumerate() {
        let Some(first_part) = slice_parts.first() else {
            return Err(DecoderLayerError::NoLexiconSlices);
        };
        if first_part.output_channels > MAXIMUM_SLICE_TOKEN_COUNT {
            return Err(DecoderLayerError::LexiconSliceTooWide {
                slice_index,
                slice_token_count: first_part.output_channels,
                maximum_token_count: MAXIMUM_SLICE_TOKEN_COUNT,
            });
        }
        let slice_logits = lookup_table_projection(
            graph,
            &rotated,
            "lexicon slice",
            slice_parts,
            first_part.output_channels,
        )?;
        graph.output(&logits_slice_name(slice_index), &slice_logits)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "vocabulary_head_tests.rs"]
mod tests;
