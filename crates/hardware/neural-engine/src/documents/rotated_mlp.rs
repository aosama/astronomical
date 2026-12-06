//! Writes one whole dense MLP of a folded ternary checkpoint as a single Core ML
//! ML Program: `down(rotate(silu(gate(x)) · up(x)))`.
//!
//! Folded packs store their weights in a Hadamard-rotated basis, so the
//! activation must be rotated before each projection. The first rotation stays
//! on the GPU, because the GPU already rotates the same activations for its own
//! tokens. The second sits between the activation and `down`, so it has to run
//! inside the program: leaving it on the GPU would cost a second hand-off per
//! layer, which is the cost the token split exists to avoid.
//!
//! The rotation is written as one dense 1 × 1 convolution per Hadamard block,
//! all sharing one weight constant. A fast Walsh-Hadamard transform would take
//! fewer operations, but its radix passes need reshapes between stages, and this
//! convolution is the form already proven on the Neural Engine. It adds about 7
//! percent to the program's work at the 27B shape (17,408 × 1,024 against 267
//! million weights per layer).
//!
//! The rotation runs in fp16 here, where the upstream reference casts to fp32,
//! so this program is an approximation of the checkpoint's arithmetic. The
//! journeys measure how close it comes against the GPU.

use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::documents::mlp_stages::{
    ProjectionStage, StageWeightEncoding, encode_projection_stage, encode_silu_gating,
    validated_stage_shape,
};
use crate::documents::model_interface::{
    ACTIVATIONS_FEATURE_NAME, ModelDocumentError, PROJECTED_FEATURE_NAME,
};
use crate::documents::package_layout::MlProgramPackageContents;
use crate::graph_interface::GraphFeature;
use crate::program_shape::ProgramShape;
use crate::weights::half_precision::f32_to_f16_bits;

const CHANNEL_AXIS: usize = 1;
const ZERO_PADDING: [usize; 4] = [0, 0, 0, 0];

/// The shape of one rotated MLP program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotatedMlpLayout {
    /// `hidden → hidden` over this program's tokens.
    pub shape: ProgramShape,
    pub intermediate_channels: usize,
    pub contraction_part_width: usize,
    pub rotation_block_size: usize,
    pub weight_encoding: StageWeightEncoding,
}

/// Checkpoint weights, row-major `[output][input]`, in the rotated basis.
#[derive(Clone, Copy, Debug)]
pub struct RotatedMlpWeights<'weights> {
    /// `[2 · intermediate][hidden]`: the gate's rows, then the up projection's.
    pub gate_and_up: &'weights [u16],
    /// `[hidden][intermediate]`.
    pub down: &'weights [u16],
    /// The pack's explicit ±1 signs for the intermediate width, as fp16.
    pub intermediate_signs: &'weights [u16],
}

/// The normalized Sylvester-ordered Walsh-Hadamard matrix, row-major fp16.
/// Entry `(row, column)` is `(−1)^popcount(row & column) / √size`.
#[must_use]
pub fn normalized_hadamard_fp16(block_size: usize) -> Vec<u16> {
    let positive_entry = f32_to_f16_bits(1.0 / (block_size as f32).sqrt());
    let negative_entry = f32_to_f16_bits(-1.0 / (block_size as f32).sqrt());
    let mut matrix = Vec::with_capacity(block_size * block_size);
    for row_index in 0..block_size {
        for column_index in 0..block_size {
            let is_positive = (row_index & column_index).count_ones().is_multiple_of(2);
            matrix.push(if is_positive {
                positive_entry
            } else {
                negative_entry
            });
        }
    }
    matrix
}

pub fn encode_ml_program_rotated_mlp(
    layout: RotatedMlpLayout,
    weights: RotatedMlpWeights<'_>,
) -> Result<MlProgramPackageContents, ModelDocumentError> {
    let token_count = layout.shape.token_count();
    let hidden_channels = layout.shape.input_channels();
    let intermediate_channels = layout.intermediate_channels;
    let part_width = layout.contraction_part_width;
    validate_rotation(layout, weights.intermediate_signs.len())?;
    let gate_and_up_shape = validated_stage_shape(
        hidden_channels,
        2 * intermediate_channels,
        token_count,
        weights.gate_and_up,
        part_width,
    )?;
    let down_shape = validated_stage_shape(
        intermediate_channels,
        layout.shape.output_channels(),
        token_count,
        weights.down,
        part_width,
    )?;
    let mut graph = MilGraph::new();
    let activations_feature =
        GraphFeature::new(ACTIVATIONS_FEATURE_NAME, hidden_channels, token_count)
            .expect("ProgramShape guarantees positive dimensions that fit Core ML");
    let activations = graph.input(activations_feature);
    let gate_and_up = encode_projection_stage(
        &mut graph,
        &activations,
        &ProjectionStage {
            shape: gate_and_up_shape,
            fp16_weights: weights.gate_and_up,
            part_count: hidden_channels / part_width,
            weight_encoding: layout.weight_encoding,
        },
    )?;
    let gated = encode_silu_gating(&mut graph, &gate_and_up);
    let rotated_gated =
        encode_rotation_stage(&mut graph, &gated, layout, weights.intermediate_signs);
    let projected = encode_projection_stage(
        &mut graph,
        &rotated_gated,
        &ProjectionStage {
            shape: down_shape,
            fp16_weights: weights.down,
            part_count: intermediate_channels / part_width,
            weight_encoding: layout.weight_encoding,
        },
    )?;
    graph
        .output(PROJECTED_FEATURE_NAME, &projected)
        .expect("rotated MLP output matches the declared feature shape");
    let (_interface, package_contents) = graph
        .finish()
        .expect("validated rotated MLP graph produces a valid ML Program");
    Ok(package_contents)
}

fn validate_rotation(
    layout: RotatedMlpLayout,
    sign_count: usize,
) -> Result<(), ModelDocumentError> {
    let intermediate_channels = layout.intermediate_channels;
    let block_size = layout.rotation_block_size;
    // The popcount rule only yields an orthogonal matrix at powers of two; any
    // other size would encode and run while silently corrupting the activations.
    if !block_size.is_power_of_two() || !intermediate_channels.is_multiple_of(block_size) {
        return Err(ModelDocumentError::UnevenRotationBlocks {
            channel_count: intermediate_channels,
            block_size,
        });
    }
    if sign_count != intermediate_channels {
        return Err(ModelDocumentError::WeightCountMismatch {
            expected: intermediate_channels,
            actual: sign_count,
        });
    }
    Ok(())
}

/// Signs, then one convolution per Hadamard block, then the concatenation.
fn encode_rotation_stage(
    graph: &mut MilGraph,
    gated: &GraphValue,
    layout: RotatedMlpLayout,
    intermediate_signs: &[u16],
) -> GraphValue {
    let block_size = layout.rotation_block_size;
    let block_count = layout.intermediate_channels / block_size;
    let signs = graph
        .fp16_weight_blob(&[1, layout.intermediate_channels, 1, 1], intermediate_signs)
        .expect("validated signs match intermediate channels");
    let hadamard_weight = graph
        .fp16_weight_blob(
            &[block_size, block_size, 1, 1],
            &normalized_hadamard_fp16(block_size),
        )
        .expect("Hadamard matrix matches block_size x block_size");
    let signed_gated = graph
        .binary(BinaryOperation::Multiply, gated, &signs)
        .expect("signs broadcast over gated activations");
    let signed_blocks = graph
        .split(&signed_gated, CHANNEL_AXIS, block_count)
        .expect("validated rotation block_size divides intermediate channels");
    let mut rotated_blocks = Vec::with_capacity(block_count);
    for signed_block in &signed_blocks {
        let rotated_block = graph
            .convolution(signed_block, &hadamard_weight, ZERO_PADDING, 1)
            .expect("Hadamard kernel matches block channels");
        rotated_blocks.push(rotated_block);
    }
    if rotated_blocks.len() == 1 {
        return rotated_blocks.remove(0);
    }
    let mut rotated_block_refs = Vec::with_capacity(rotated_blocks.len());
    for rotated_block in &rotated_blocks {
        rotated_block_refs.push(rotated_block);
    }
    graph
        .concat(&rotated_block_refs, CHANNEL_AXIS)
        .expect("rotated Hadamard blocks concatenate back to intermediate channels")
}

#[cfg(test)]
#[path = "rotated_mlp_tests.rs"]
mod tests;
