//! The low-level MIL wire helpers shared by [`super::mil_graph::MilGraph`]: the
//! program envelope, constant emission, weight-blob references, and the shared
//! lookup-table weight decoder.

use crate::documents::model_interface::ModelDocumentError;
use crate::weights::shared_lookup_tables::{LookupTableBits, SharedLookupTables};
use crate::wire::mil_program::{
    MilDataType, MilOperation, append_map_entry, blob_file_tensor_value, named_value_type,
    tensor_value_type,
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
/// `rows_per_table` rows spanning the whole weight.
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
    let entry_count = tables.code_bits.entry_count();
    // The table tensor has the weight's rank plus two: one table per row group
    // along the first axis, every other weight axis shared, then the entries.
    let (weight_dimensions, table_dimensions) = match weight_shape {
        LookupTableWeightShape::ConvolutionKernel => (
            vec![tables.output_channels, tables.input_channels, 1, 1],
            vec![table_count, 1, 1, 1, entry_count, 1],
        ),
        LookupTableWeightShape::Matrix => (
            vec![tables.output_channels, tables.input_channels],
            vec![table_count, 1, entry_count, 1],
        ),
    };
    let (code_type, codes_offset) = match tables.code_bits {
        LookupTableBits::Bits4 => (
            MilDataType::UnsignedInt4,
            weight_blob_file.append_uint4(&tables.codes),
        ),
        LookupTableBits::Bits6 => (
            MilDataType::UnsignedInt6,
            weight_blob_file.append_uint6(&tables.codes),
        ),
        LookupTableBits::Bits8 => (
            MilDataType::UnsignedInt8,
            weight_blob_file.append_uint8(&tables.codes),
        ),
    };
    let tables_offset = weight_blob_file.append_fp16(&tables.fp16_tables);
    Ok(MilOperation::new("constexpr_lut_to_dense", weight_name)
        .input_value(
            "indices",
            &weight_blob_value(code_type, &weight_dimensions, codes_offset),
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

/// One function inside a `MILSpec.Program`.
pub(crate) struct MilFunctionBody<'function> {
    pub(crate) name: &'function str,
    pub(crate) inputs: &'function [(&'function str, Vec<u8>)],
    pub(crate) output_names: &'function [&'function str],
    pub(crate) operations: &'function [Vec<u8>],
}

/// One `main` function taking `function_inputs` (name and value type) and
/// returning `output_names` from a block of `operations`.
pub(crate) fn ml_program_envelope(
    function_inputs: &[(&str, Vec<u8>)],
    output_names: &[&str],
    operations: &[Vec<u8>],
) -> Vec<u8> {
    ml_program_functions_envelope(&[MilFunctionBody {
        name: MAIN_FUNCTION_NAME,
        inputs: function_inputs,
        output_names,
        operations,
    }])
}

/// Encodes one or more named functions into a single `MILSpec.Program`.
pub(crate) fn ml_program_functions_envelope(functions: &[MilFunctionBody<'_>]) -> Vec<u8> {
    let mut program = Vec::new();
    append_varint_field(&mut program, 1, 1);
    for function_body in functions {
        let encoded_function = encode_mil_function(function_body);
        append_map_entry(&mut program, 2, function_body.name, &encoded_function);
    }
    program
}

fn encode_mil_function(function_body: &MilFunctionBody<'_>) -> Vec<u8> {
    let mut block = Vec::new();
    for output_name in function_body.output_names {
        append_string_field(&mut block, 2, output_name);
    }
    for operation in function_body.operations {
        append_bytes_field(&mut block, 3, operation);
    }
    let mut function = Vec::new();
    for (input_name, input_type) in function_body.inputs {
        append_bytes_field(&mut function, 1, &named_value_type(input_name, input_type));
    }
    append_string_field(&mut function, 2, OPSET_NAME);
    append_map_entry(&mut function, 3, OPSET_NAME, &block);
    function
}

#[cfg(test)]
#[path = "mil_operations_tests.rs"]
mod tests;
