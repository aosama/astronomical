//! One projection of an MLP chain, cut into contraction parts, and the `silu`
//! gating between projections. Both whole-MLP documents are built on `MilGraph`
//! from these stages.

use crate::documents::mil_graph::{GraphValue, MilGraph, MilGraphError};
use crate::documents::mil_graph_operations::{BinaryOperation, UnaryOperation};
use crate::documents::model_interface::ModelDocumentError;
use crate::documents::projection::sum_partial_outputs;
use crate::program_shape::ProgramShape;
use crate::weights::row_major_block::row_block;
use crate::weights::shared_lookup_tables::SharedLookupTables;

const CHANNEL_AXIS: usize = 1;
const ZERO_PADDING: [usize; 4] = [0, 0, 0, 0];

/// How a stage stores each part's weights in the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageWeightEncoding {
    Fp16,
    /// 8-bit codes into tables that each span this many output rows.
    SharedLookupTables {
        rows_per_table: usize,
    },
}

/// One projection of the chain, cut into contraction parts.
pub(crate) struct ProjectionStage<'stage> {
    pub(crate) shape: ProgramShape,
    pub(crate) fp16_weights: &'stage [u16],
    pub(crate) part_count: usize,
    pub(crate) weight_encoding: StageWeightEncoding,
}

pub(crate) fn validated_stage_shape(
    input_channels: usize,
    output_channels: usize,
    token_count: usize,
    fp16_weights: &[u16],
    contraction_part_width: usize,
) -> Result<ProgramShape, ModelDocumentError> {
    if contraction_part_width == 0 || !input_channels.is_multiple_of(contraction_part_width) {
        return Err(ModelDocumentError::UnevenContractionPartWidth {
            input_channels,
            contraction_part_width,
        });
    }
    // A zero dimension leaves no weights to place, so it is reported as that.
    let Ok(stage_shape) = ProgramShape::new(input_channels, output_channels, token_count) else {
        return Err(ModelDocumentError::WeightCountMismatch {
            expected: 0,
            actual: fp16_weights.len(),
        });
    };
    if fp16_weights.len() != stage_shape.weight_element_count() {
        return Err(ModelDocumentError::WeightCountMismatch {
            expected: stage_shape.weight_element_count(),
            actual: fp16_weights.len(),
        });
    }
    Ok(stage_shape)
}

fn encode_stage_part_weight(
    graph: &mut MilGraph,
    stage: &ProjectionStage<'_>,
    part_index: usize,
) -> Result<GraphValue, ModelDocumentError> {
    let part_width = stage.shape.input_channels() / stage.part_count;
    let part_weights = row_block(
        stage.fp16_weights,
        stage.shape.input_channels(),
        part_index * part_width,
        part_width,
    );
    if let StageWeightEncoding::SharedLookupTables { rows_per_table } = stage.weight_encoding {
        let tables = SharedLookupTables::from_fp16_weights(
            &part_weights,
            stage.shape.output_channels(),
            part_width,
            rows_per_table,
        )?;
        return match graph.lookup_table_weight(&tables) {
            Ok(weight_value) => Ok(weight_value),
            Err(MilGraphError::Weights(weight_error)) => Err(weight_error),
            Err(unexpected_error) => {
                unreachable!("validated shared lookup tables cannot fail: {unexpected_error}")
            }
        };
    }
    Ok(graph
        .fp16_weight_blob(
            &[stage.shape.output_channels(), part_width, 1, 1],
            &part_weights,
        )
        .expect("validated part weights match the kernel shape"))
}

pub(crate) fn encode_projection_stage(
    graph: &mut MilGraph,
    input: &GraphValue,
    stage: &ProjectionStage<'_>,
) -> Result<GraphValue, ModelDocumentError> {
    let part_inputs = graph
        .split(input, CHANNEL_AXIS, stage.part_count)
        .expect("validated stage part_count divides input channels");
    let mut partial_outputs = Vec::with_capacity(stage.part_count);
    for (part_index, part_input) in part_inputs.iter().enumerate() {
        let part_weight = encode_stage_part_weight(graph, stage, part_index)?;
        let partial_output = graph
            .convolution(part_input, &part_weight, ZERO_PADDING, 1)
            .expect("stage input and 1x1 weight dimensions match");
        partial_outputs.push(partial_output);
    }
    Ok(sum_partial_outputs(graph, &partial_outputs))
}

/// Splits the fused result, then computes `gate · sigmoid(gate) · up`.
pub(crate) fn encode_silu_gating(graph: &mut MilGraph, gate_and_up: &GraphValue) -> GraphValue {
    let gate_and_up_parts = graph
        .split(gate_and_up, CHANNEL_AXIS, 2)
        .expect("fused gate_and_up has 2 * intermediate channels");
    let gate = &gate_and_up_parts[0];
    let up = &gate_and_up_parts[1];
    let gate_sigmoid = graph
        .unary(UnaryOperation::Sigmoid, gate)
        .expect("sigmoid preserves gate shape");
    let gate_silu = graph
        .binary(BinaryOperation::Multiply, gate, &gate_sigmoid)
        .expect("gate and sigmoid share identical shape");
    graph
        .binary(BinaryOperation::Multiply, &gate_silu, up)
        .expect("silu(gate) and up share identical shape")
}

#[cfg(test)]
#[path = "mlp_stages_tests.rs"]
mod tests;
