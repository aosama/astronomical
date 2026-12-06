//! Writes one prefill projection as a Core ML ML Program (iOS 18 opset), the
//! format that can keep weights compressed.
//!
//! The projection is expressed as a 1 × 1 convolution over a
//! `[1, input_channels, 1, tokens]` tensor because the Neural Engine runs
//! convolutions at roughly 1.8 times its general matrix-multiply rate on M5-class
//! silicon (18.8 versus 10.2 TFLOP/s measured in #540); the arithmetic is
//! identical to `weights · activations`. Each weight is an fp16 `const`, a
//! `constexpr_blockwise_shift_scale`, or a `constexpr_lut_to_dense` over
//! affine-quantized codes.
//!
//! Measured on the MLP gate and up projection (100.7 million weights, issue
//! #161): the ML Program format alone cuts the process-footprint growth of a
//! Neural Engine load from 1,493 MiB (the retired `NeuralNetwork` format, fp16,
//! which is why that format is no longer written) to 392 MiB, and
//! 8-bit lookup tables shared by 16 rows cut it to 155 MiB at the same speed.
//! Core ML places shift-scale weights on the CPU in every block shape, and
//! lookup tables on the Neural Engine only when each table spans several
//! rows (one table per row runs about 14 times slower), so the 4-bit
//! checkpoint's own 64-input blocks cannot stay 4-bit on the Neural Engine.

use crate::documents::mil_graph::{GraphValue, MilGraph};
use crate::documents::mil_graph_operations::BinaryOperation;
use crate::documents::model_interface::{
    ACTIVATIONS_FEATURE_NAME, ModelDocumentError, PROJECTED_FEATURE_NAME,
};
use crate::documents::package_layout::MlProgramPackageContents;
use crate::graph_interface::GraphFeature;
use crate::program_shape::ProgramShape;
use crate::weights::affine_quantized::AffineQuantizedWeights;
use crate::weights::row_major_block::row_block;

const CHANNEL_AXIS: usize = 1;
const ZERO_PADDING: [usize; 4] = [0, 0, 0, 0];

/// The weights an ML Program projection is built from.
#[derive(Clone, Copy, Debug)]
pub enum MlProgramWeights<'weights> {
    /// Row-major `[output_channels][input_channels]` fp16 bit patterns.
    Fp16(&'weights [u16]),
    /// Codes with one fp16 scale and offset per quantization block
    /// (`constexpr_blockwise_shift_scale`), kept compressed in the package.
    BlockwiseShiftScale(&'weights AffineQuantizedWeights),
    /// The same codes as indices into one fp16 lookup table per block
    /// (`constexpr_lut_to_dense`), which reproduces the checkpoint exactly;
    /// palettized weights are the form Apple documents for the Neural Engine.
    LookupTable(&'weights AffineQuantizedWeights),
}

pub fn encode_ml_program_projection(
    shape: ProgramShape,
    weights: MlProgramWeights<'_>,
    contraction_part_count: usize,
) -> Result<MlProgramPackageContents, ModelDocumentError> {
    validate_weights(shape, weights, contraction_part_count)?;
    let mut graph = MilGraph::new();
    let activations_feature = GraphFeature::new(
        ACTIVATIONS_FEATURE_NAME,
        shape.input_channels(),
        shape.token_count(),
    )
    .expect("ProgramShape guarantees positive dimensions that fit Core ML");
    let activations = graph.input(activations_feature);
    let projected = encode_projection_graph(
        &mut graph,
        &activations,
        shape,
        weights,
        contraction_part_count,
    );
    graph
        .output(PROJECTED_FEATURE_NAME, &projected)
        .expect("projection output matches the declared feature shape");
    let (_interface, package_contents) = graph
        .finish()
        .expect("validated projection graph produces a valid ML Program");
    Ok(package_contents)
}

fn validate_weights(
    shape: ProgramShape,
    weights: MlProgramWeights<'_>,
    contraction_part_count: usize,
) -> Result<(), ModelDocumentError> {
    if contraction_part_count == 0
        || !shape
            .input_channels()
            .is_multiple_of(contraction_part_count)
    {
        return Err(ModelDocumentError::UnevenContractionSplit {
            input_channels: shape.input_channels(),
            contraction_part_count,
        });
    }
    match weights {
        MlProgramWeights::Fp16(fp16_weights) => validate_fp16_weights(shape, fp16_weights),
        MlProgramWeights::BlockwiseShiftScale(quantized_weights)
        | MlProgramWeights::LookupTable(quantized_weights) => {
            validate_quantized_weights(shape, quantized_weights, contraction_part_count)
        }
    }
}

fn validate_fp16_weights(
    shape: ProgramShape,
    fp16_weights: &[u16],
) -> Result<(), ModelDocumentError> {
    if fp16_weights.len() == shape.weight_element_count() {
        return Ok(());
    }
    Err(ModelDocumentError::WeightCountMismatch {
        expected: shape.weight_element_count(),
        actual: fp16_weights.len(),
    })
}

fn validate_quantized_weights(
    shape: ProgramShape,
    quantized_weights: &AffineQuantizedWeights,
    contraction_part_count: usize,
) -> Result<(), ModelDocumentError> {
    if quantized_weights.output_channels() != shape.output_channels()
        || quantized_weights.input_channels() != shape.input_channels()
    {
        return Err(ModelDocumentError::QuantizedShapeMismatch {
            output_channels: quantized_weights.output_channels(),
            input_channels: quantized_weights.input_channels(),
        });
    }
    let part_width = shape.input_channels() / contraction_part_count;
    let block_input_columns = quantized_weights.layout().block_input_columns;
    if !part_width.is_multiple_of(block_input_columns) {
        return Err(ModelDocumentError::ContractionPartCutsQuantizationBlock {
            part_width,
            block_input_columns,
        });
    }
    Ok(())
}

fn encode_projection_graph(
    graph: &mut MilGraph,
    activations: &GraphValue,
    shape: ProgramShape,
    weights: MlProgramWeights<'_>,
    contraction_part_count: usize,
) -> GraphValue {
    let part_width = shape.input_channels() / contraction_part_count;
    let part_inputs = graph
        .split(activations, CHANNEL_AXIS, contraction_part_count)
        .expect("validated contraction_part_count divides input channels");
    let mut partial_outputs = Vec::with_capacity(contraction_part_count);
    for (part_index, part_input) in part_inputs.iter().enumerate() {
        let part_weight =
            encode_part_weight(graph, shape, weights, part_index * part_width, part_width);
        let partial_output = graph
            .convolution(part_input, &part_weight, ZERO_PADDING, 1)
            .expect("part input and 1x1 weight dimensions match");
        partial_outputs.push(partial_output);
    }
    sum_partial_outputs(graph, &partial_outputs)
}

fn encode_part_weight(
    graph: &mut MilGraph,
    shape: ProgramShape,
    weights: MlProgramWeights<'_>,
    first_input_channel: usize,
    part_width: usize,
) -> GraphValue {
    match weights {
        MlProgramWeights::Fp16(fp16_weights) => {
            let part_weights = row_block(
                fp16_weights,
                shape.input_channels(),
                first_input_channel,
                part_width,
            );
            graph
                .fp16_weight_blob(&[shape.output_channels(), part_width, 1, 1], &part_weights)
                .expect("part weights match the part convolution kernel shape")
        }
        MlProgramWeights::BlockwiseShiftScale(quantized_weights) => {
            let part_weights = quantized_weights.contraction_part(first_input_channel, part_width);
            graph.blockwise_shift_scale_weight(&part_weights)
        }
        MlProgramWeights::LookupTable(quantized_weights) => {
            let part_weights = quantized_weights.contraction_part(first_input_channel, part_width);
            graph.affine_lookup_table_weight(&part_weights)
        }
    }
}

pub(crate) fn sum_partial_outputs(
    graph: &mut MilGraph,
    partial_outputs: &[GraphValue],
) -> GraphValue {
    let mut running_sum = partial_outputs[0].clone();
    for partial_output in &partial_outputs[1..] {
        running_sum = graph
            .binary(BinaryOperation::Add, &running_sum, partial_output)
            .expect("partial projection outputs share identical shape");
    }
    running_sum
}

#[cfg(test)]
#[path = "projection_tests.rs"]
mod tests;
