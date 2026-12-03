//! The ML Program building blocks every model document shares: the program
//! envelope, the convolution that does the projecting, and the small constants
//! around it. Keeping them apart from any one document lets a new model shape
//! reuse them without depending on another shape's encoder.

use crate::documents::model_interface::{
    ACTIVATIONS_FEATURE_NAME, ModelDocumentError, PROJECTED_FEATURE_NAME,
};
use crate::program_shape::ProgramShape;
use crate::weights::shared_lookup_tables::{LOOKUP_TABLE_ENTRY_COUNT, SharedLookupTables};
use crate::wire::mil_program::{
    MilDataType, MilOperation, append_map_entry, blob_file_tensor_value, int32_tensor_value,
    named_value_type, string_scalar_value, tensor_value_type,
};
use crate::wire::protobuf::{append_bytes_field, append_string_field, append_varint_field};
use crate::wire::weight_blob::WeightBlobFile;

// Specification version 9 is iOS 18 / macOS 15, the first with block-wise
// 4-bit weights; its MIL opset is "CoreML8".
pub(crate) const SPECIFICATION_VERSION: u64 = 9;
const OPSET_NAME: &str = "CoreML8";
const MAIN_FUNCTION_NAME: &str = "main";

/// Where the program expects its weights, relative to the model package.
const WEIGHT_BLOB_FILE_NAME: &str = "@model_path/weights/weight.bin";

// A 1 × 1 kernel with unit stride and no padding is exactly a matrix
// multiply over channels; these are the values Apple's converter writes as
// conv defaults, emitted once and shared by every part.
const CONVOLUTION_PARAMETER_CONSTANTS: [&str; 5] = [
    "conv_strides",
    "conv_pad_type",
    "conv_pad",
    "conv_dilations",
    "conv_groups",
];

pub(crate) fn convolution_parameter_constants() -> Vec<Vec<u8>> {
    vec![
        constant_operation(
            "conv_strides",
            &int32_tensor_value(&[1, 1], &[2]),
            MilDataType::Int32,
            &[2],
        ),
        constant_operation(
            "conv_pad_type",
            &string_scalar_value("valid"),
            MilDataType::String,
            &[],
        ),
        constant_operation(
            "conv_pad",
            &int32_tensor_value(&[0, 0, 0, 0], &[4]),
            MilDataType::Int32,
            &[4],
        ),
        constant_operation(
            "conv_dilations",
            &int32_tensor_value(&[1, 1], &[2]),
            MilDataType::Int32,
            &[2],
        ),
        constant_operation(
            "conv_groups",
            &int32_tensor_value(&[1], &[]),
            MilDataType::Int32,
            &[],
        ),
    ]
}

pub(crate) fn constant_operation(
    constant_name: &str,
    encoded_value: &[u8],
    data_type: MilDataType,
    dimensions: &[usize],
) -> Vec<u8> {
    MilOperation::new("const", constant_name)
        .attribute("val", encoded_value)
        .output(constant_name, &tensor_value_type(data_type, dimensions))
        .into_bytes()
}

pub(crate) fn weight_blob_value(
    data_type: MilDataType,
    dimensions: &[usize],
    blob_offset: u64,
) -> Vec<u8> {
    blob_file_tensor_value(data_type, dimensions, WEIGHT_BLOB_FILE_NAME, blob_offset)
}

/// The shape a lookup-table weight is decoded into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LookupTableWeightShape {
    /// `[outputs, inputs, 1, 1]`, a 1 × 1 convolution's weight.
    ConvolutionKernel,
    /// `[outputs, inputs]`, a matmul's left operand. The Neural Engine refuses
    /// to reshape a decoded weight, so a matmul needs it decoded this way.
    Matrix,
}

/// `constexpr_lut_to_dense` over 8-bit codes, with one table per
/// `rows_per_table` rows spanning the whole weight. Both the MLP stages and the
/// graph builder store ternary weights this way, so the encoder lives here.
pub(crate) fn shared_lookup_table_operation(
    weight_name: &str,
    tables: &SharedLookupTables,
    weight_shape: LookupTableWeightShape,
    weight_blob_file: &mut WeightBlobFile,
) -> Result<Vec<u8>, ModelDocumentError> {
    // The fields are public, so a hand-built table set can disagree with itself;
    // refusing here keeps a zero divisor from panicking below.
    if tables.rows_per_table == 0 || !tables.output_channels.is_multiple_of(tables.rows_per_table) {
        return Err(ModelDocumentError::UnevenLookupTableRows {
            output_channels: tables.output_channels,
            rows_per_table: tables.rows_per_table,
        });
    }
    let table_count = tables.output_channels / tables.rows_per_table;
    // The table tensor has the weight's rank plus two: one table per row group
    // along the first axis, every other weight axis shared, then the entries.
    let (weight_dimensions, table_dimensions) = match weight_shape {
        LookupTableWeightShape::ConvolutionKernel => (
            vec![tables.output_channels, tables.input_channels, 1, 1],
            vec![table_count, 1, 1, 1, LOOKUP_TABLE_ENTRY_COUNT, 1],
        ),
        LookupTableWeightShape::Matrix => (
            vec![tables.output_channels, tables.input_channels],
            vec![table_count, 1, LOOKUP_TABLE_ENTRY_COUNT, 1],
        ),
    };
    let codes_offset = weight_blob_file.append_uint8(&tables.codes);
    let tables_offset = weight_blob_file.append_fp16(&tables.fp16_tables);
    Ok(MilOperation::new("constexpr_lut_to_dense", weight_name)
        .input_value(
            "indices",
            &weight_blob_value(MilDataType::UnsignedInt8, &weight_dimensions, codes_offset),
        )
        .input_value(
            "lut",
            &weight_blob_value(MilDataType::Float16, &table_dimensions, tables_offset),
        )
        .output(
            weight_name,
            &tensor_value_type(MilDataType::Float16, &weight_dimensions),
        )
        .into_bytes())
}

pub(crate) fn convolution_operation(
    shape: ProgramShape,
    input_name: &str,
    weight_name: &str,
    output_name: &str,
) -> Vec<u8> {
    let mut convolution = MilOperation::new("conv", output_name)
        .input_named("x", input_name)
        .input_named("weight", weight_name);
    for (parameter_name, constant_name) in ["strides", "pad_type", "pad", "dilations", "groups"]
        .iter()
        .zip(CONVOLUTION_PARAMETER_CONSTANTS)
    {
        convolution = convolution.input_named(parameter_name, constant_name);
    }
    convolution
        .output(
            output_name,
            &activation_type(shape.output_channels(), shape.token_count()),
        )
        .into_bytes()
}

/// `partial_0 + partial_1 + …` as a chain of binary adds ending in
/// `final_output_name`; MIL's `add` takes exactly two operands.
pub(crate) fn contraction_sum_operations(
    shape: ProgramShape,
    partial_projection_names: &[String],
    sum_name_prefix: &str,
    final_output_name: &str,
) -> Vec<Vec<u8>> {
    let projected_type = activation_type(shape.output_channels(), shape.token_count());
    let mut operations = Vec::new();
    let mut running_sum_name = partial_projection_names[0].clone();
    for (part_index, partial_projection_name) in partial_projection_names.iter().enumerate().skip(1)
    {
        let sum_name = if part_index + 1 == partial_projection_names.len() {
            final_output_name.to_owned()
        } else {
            format!("{sum_name_prefix}_{part_index}")
        };
        operations.push(
            MilOperation::new("add", &sum_name)
                .input_named("x", &running_sum_name)
                .input_named("y", partial_projection_name)
                .output(&sum_name, &projected_type)
                .into_bytes(),
        );
        running_sum_name = sum_name;
    }
    operations
}

pub(crate) fn activation_type(channel_count: usize, token_count: usize) -> Vec<u8> {
    tensor_value_type(MilDataType::Float16, &[1, channel_count, 1, token_count])
}

pub(crate) fn program(shape: ProgramShape, operations: &[Vec<u8>]) -> Vec<u8> {
    ml_program_envelope(
        &[(
            ACTIVATIONS_FEATURE_NAME,
            activation_type(shape.input_channels(), shape.token_count()),
        )],
        &[PROJECTED_FEATURE_NAME],
        operations,
    )
}

/// One `main` function taking `function_inputs` (name and value type) and
/// returning `output_names` from a block of `operations`.
pub(crate) fn ml_program_envelope(
    function_inputs: &[(&str, Vec<u8>)],
    output_names: &[&str],
    operations: &[Vec<u8>],
) -> Vec<u8> {
    let mut block = Vec::new();
    for output_name in output_names {
        append_string_field(&mut block, 2, output_name);
    }
    for operation in operations {
        append_bytes_field(&mut block, 3, operation);
    }
    let mut function = Vec::new();
    for (input_name, input_type) in function_inputs {
        append_bytes_field(&mut function, 1, &named_value_type(input_name, input_type));
    }
    append_string_field(&mut function, 2, OPSET_NAME);
    append_map_entry(&mut function, 3, OPSET_NAME, &block);
    let mut program = Vec::new();
    append_varint_field(&mut program, 1, 1);
    append_map_entry(&mut program, 2, MAIN_FUNCTION_NAME, &function);
    program
}

pub(crate) fn split_axis_constant(axis_name: &str) -> Vec<u8> {
    constant_operation(
        axis_name,
        &int32_tensor_value(&[1], &[]),
        MilDataType::Int32,
        &[],
    )
}

pub(crate) fn split_count_constant(count_name: &str, split_count: usize) -> Vec<u8> {
    constant_operation(
        count_name,
        &int32_tensor_value(&[split_count as i32], &[]),
        MilDataType::Int32,
        &[],
    )
}

#[cfg(test)]
#[path = "mil_operations_tests.rs"]
mod tests;
