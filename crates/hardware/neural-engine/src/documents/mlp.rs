//! Writes one whole dense MLP as a single Core ML ML Program:
//! `down(silu(gate(x)) · up(x))`, the form `hidden_act: silu` names.
//!
//! Splitting one projection's output channels between the engines costs a
//! hand-off per projection, and the hand-off journeys measured that taking
//! most of the gain (issue #161). Running the chain on the Neural Engine for a
//! slice of tokens needs one hand-off per MLP instead, because `gate`, `up`, the
//! activation, and `down` stay inside the program.
//!
//! `silu` is written as `gate · sigmoid(gate)`: MIL also has a `silu`
//! operation, but this two-operation form is the one whose Neural Engine
//! placement was proven here, and `silu` has not been tried. Each projection is
//! cut into contraction parts ([`crate::documents::mlp_stages`]) because the
//! Neural Engine runs a 2,048-deep contraction at 18.6 TFLOP/s and a 4,096-deep
//! one at 9.7 (shape sweep, issue #161).

use crate::documents::mil_graph::{GraphValue, MilGraph};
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

/// The fp16 weights of one MLP, row-major `[output][input]`.
#[derive(Clone, Copy, Debug)]
pub struct MlpFp16Weights<'weights> {
    /// `[2 · intermediate][hidden]`: the gate's rows, then the up projection's.
    /// One fused convolution, because both read the same input.
    pub gate_and_up: &'weights [u16],
    /// `[hidden][intermediate]`.
    pub down: &'weights [u16],
}

/// Encodes the chain with fp16 weights. `shape` is the whole program's
/// `hidden → hidden` over its tokens; `contraction_part_width` must divide both
/// contraction depths.
pub fn encode_ml_program_mlp(
    shape: ProgramShape,
    intermediate_channels: usize,
    weights: MlpFp16Weights<'_>,
    contraction_part_width: usize,
) -> Result<MlProgramPackageContents, ModelDocumentError> {
    encode_ml_program_mlp_with_encoding(
        shape,
        intermediate_channels,
        weights,
        contraction_part_width,
        StageWeightEncoding::Fp16,
    )
}

/// Encodes the chain with both projections stored as `weight_encoding`.
///
/// A program's file size and the size of the chip-format copy macOS keeps for it both
/// follow the bytes this choice writes: 8-bit lookup tables halve them against fp16,
/// while the chip compilation on a first load takes the same time either way (issue
/// #2064). Serving uses fp16, because the lookup-table builder was made for ternary
/// checkpoints: on dense weights it moved them by 37 percent (relative RMS) at 16 rows
/// per table and 1.4 percent at one row per table, and one row per table runs about
/// 14 times slower on the Neural Engine. This entry point exists so the bench can
/// measure an encoding before serving adopts it.
pub fn encode_ml_program_mlp_with_encoding(
    shape: ProgramShape,
    intermediate_channels: usize,
    weights: MlpFp16Weights<'_>,
    contraction_part_width: usize,
    weight_encoding: StageWeightEncoding,
) -> Result<MlProgramPackageContents, ModelDocumentError> {
    encode_mlp_with_gated_transform(
        shape,
        intermediate_channels,
        weights,
        contraction_part_width,
        weight_encoding,
        |_graph, gated| gated,
    )
}

pub(crate) fn encode_mlp_with_gated_transform(
    shape: ProgramShape,
    intermediate_channels: usize,
    weights: MlpFp16Weights<'_>,
    contraction_part_width: usize,
    weight_encoding: StageWeightEncoding,
    transform_gated: impl FnOnce(&mut MilGraph, GraphValue) -> GraphValue,
) -> Result<MlProgramPackageContents, ModelDocumentError> {
    let hidden_channels = shape.input_channels();
    let gate_and_up_shape = validated_stage_shape(
        hidden_channels,
        2 * intermediate_channels,
        shape.token_count(),
        weights.gate_and_up,
        contraction_part_width,
    )?;
    let down_shape = validated_stage_shape(
        intermediate_channels,
        shape.output_channels(),
        shape.token_count(),
        weights.down,
        contraction_part_width,
    )?;
    let mut graph = MilGraph::new();
    let activations_feature = GraphFeature::new(
        ACTIVATIONS_FEATURE_NAME,
        hidden_channels,
        shape.token_count(),
    )
    .expect("ProgramShape guarantees positive dimensions that fit Core ML");
    let activations = graph.input(activations_feature);
    let gate_and_up = encode_projection_stage(
        &mut graph,
        &activations,
        &ProjectionStage {
            shape: gate_and_up_shape,
            fp16_weights: weights.gate_and_up,
            part_count: hidden_channels / contraction_part_width,
            weight_encoding,
        },
    )?;
    let gated = encode_silu_gating(&mut graph, &gate_and_up);
    let down_input = transform_gated(&mut graph, gated);
    let projected = encode_projection_stage(
        &mut graph,
        &down_input,
        &ProjectionStage {
            shape: down_shape,
            fp16_weights: weights.down,
            part_count: intermediate_channels / contraction_part_width,
            weight_encoding,
        },
    )?;
    graph
        .output(PROJECTED_FEATURE_NAME, &projected)
        .expect("MLP output matches the declared feature shape");
    let (_interface, package_contents) = graph
        .finish()
        .expect("validated MLP graph produces a valid ML Program");
    Ok(package_contents)
}

#[cfg(test)]
#[path = "mlp_tests.rs"]
mod tests;
