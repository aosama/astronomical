//! A typed builder for ML Programs with one or many inputs, outputs and
//! operations, shared by single projections, whole MLPs, and whole decoder
//! layers (issues #2900, #2999).
//!
//! This builder hands out typed values, writes each operation's parameter
//! constants itself, works out every output shape (see `mil_graph_shapes`) and
//! keeps the weights in one blob file. The operations live in
//! `mil_graph_operations`; this file holds the program's envelope, its
//! constants and its inputs and outputs.

use thiserror::Error;

use super::mil_graph_shapes::GraphShapeError;
use super::mil_operations::{
    SPECIFICATION_VERSION, constant_operation, ml_program_envelope, weight_blob_value,
};
use super::model_interface::{ModelDocumentError, graph_model_description};
use super::package_layout::MlProgramPackageContents;
use crate::graph_interface::{GraphFeature, GraphInterface, GraphInterfaceError};
use crate::weights::half_precision::f32_to_f16_bits;
use crate::wire::mil_program::{
    MilDataType, MilOperation, bool_scalar_value, fp16_tensor_value, int32_tensor_value,
    string_scalar_value, tensor_value_type,
};
use crate::wire::protobuf::{append_bytes_field, append_varint_field};
use crate::wire::weight_blob::WeightBlobFile;

// Above this many elements a constant goes to the weight blob instead of the
// program text, which keeps the model document small enough to read when a
// compile fails.
const LARGEST_IMMEDIATE_ELEMENT_COUNT: usize = 64;

/// A value produced by an input, a constant or an operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphValue {
    name: String,
    data_type: MilDataType,
    dimensions: Vec<usize>,
}

impl GraphValue {
    pub(crate) fn new(name: String, data_type: MilDataType, dimensions: Vec<usize>) -> Self {
        Self {
            name,
            data_type,
            dimensions,
        }
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions
    }

    #[must_use]
    pub fn element_count(&self) -> usize {
        self.dimensions.iter().product()
    }

    pub(crate) fn data_type(&self) -> MilDataType {
        self.data_type
    }

    pub(crate) fn value_type(&self) -> Vec<u8> {
        tensor_value_type(self.data_type, &self.dimensions)
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum MilGraphError {
    #[error(transparent)]
    Shape(#[from] GraphShapeError),
    #[error(transparent)]
    Interface(#[from] GraphInterfaceError),
    #[error(transparent)]
    Weights(#[from] ModelDocumentError),
    #[error("a constant of shape {dimensions:?} needs {expected} values, got {actual}")]
    ConstantValueCount {
        dimensions: Vec<usize>,
        expected: usize,
        actual: usize,
    },
    #[error("the parameter {0} does not fit the int32 MIL takes")]
    ParameterTooLarge(usize),
    #[error("output {name:?} must be an fp16 [1, channels, 1, width] value, got {dimensions:?}")]
    OutputNotFeatureShaped {
        name: String,
        dimensions: Vec<usize>,
    },
}

/// An ML Program under construction. Values are named `v<number>` in the order
/// they are made, so a written program is the same bytes every time.
pub struct MilGraph {
    operations: Vec<Vec<u8>>,
    weight_blob_file: WeightBlobFile,
    inputs: Vec<GraphFeature>,
    outputs: Vec<GraphFeature>,
    next_value_number: usize,
    /// Forces add/subtract stages even when the matmul is faster.
    staged_hadamard: bool,
    /// Forces the matmul even for one token, where the stages are faster.
    matmul_hadamard: bool,
}

impl Default for MilGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl MilGraph {
    #[must_use]
    pub fn new() -> Self {
        Self {
            operations: Vec::new(),
            weight_blob_file: WeightBlobFile::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            next_value_number: 0,
            staged_hadamard: false,
            matmul_hadamard: false,
        }
    }

    /// Writes later Hadamard rotations as add/subtract stages.
    pub(crate) fn use_staged_hadamard(&mut self) {
        self.staged_hadamard = true;
    }

    /// Writes later Hadamard rotations as the ±1 matmul.
    pub(crate) fn use_matmul_hadamard(&mut self) {
        self.matmul_hadamard = true;
    }

    /// One token uses the stages: inside a Bonsai 2B DeltaNet layer that was
    /// 0.73 ms against 0.95 ms for the matmul, both entirely on the Neural
    /// Engine. At 512 tokens the matmul was 11.57 ms against 12.17 ms, so a
    /// wider program keeps it. The two force flags exist so a timing can
    /// build either form at either width.
    #[must_use]
    pub(crate) fn rotates_in_stages(&self, token_count: usize) -> bool {
        if self.matmul_hadamard {
            return false;
        }
        self.staged_hadamard || token_count == 1
    }

    /// Declares an fp16 `[1, channels, 1, width]` input and returns its value.
    pub fn input(&mut self, feature: GraphFeature) -> GraphValue {
        let input_value = GraphValue {
            name: feature.name().to_owned(),
            data_type: MilDataType::Float16,
            dimensions: feature.dimensions().to_vec(),
        };
        self.inputs.push(feature);
        input_value
    }

    /// Declares `value` as the output feature `feature_name`.
    pub fn output(&mut self, feature_name: &str, value: &GraphValue) -> Result<(), MilGraphError> {
        let [1, channel_count, 1, width] = value.dimensions[..] else {
            return Err(MilGraphError::OutputNotFeatureShaped {
                name: feature_name.to_owned(),
                dimensions: value.dimensions.clone(),
            });
        };
        if value.data_type != MilDataType::Float16 {
            return Err(MilGraphError::OutputNotFeatureShaped {
                name: feature_name.to_owned(),
                dimensions: value.dimensions.clone(),
            });
        }
        let feature = GraphFeature::new(feature_name, channel_count, width)?;
        // A block output names a value, so the output gets its feature's name
        // through an identity, which Core ML's compiler folds away.
        self.operations.push(
            MilOperation::new("identity", feature_name)
                .input_named("x", &value.name)
                .output(feature_name, &value.value_type())
                .into_bytes(),
        );
        self.outputs.push(feature);
        Ok(())
    }

    /// The written program and the interface the bridge binds to it.
    pub fn finish(self) -> Result<(GraphInterface, MlProgramPackageContents), MilGraphError> {
        let interface = GraphInterface::new(self.inputs, self.outputs)?;
        let mut model_document = Vec::new();
        append_varint_field(&mut model_document, 1, SPECIFICATION_VERSION);
        append_bytes_field(&mut model_document, 2, &graph_model_description(&interface));
        append_bytes_field(
            &mut model_document,
            502,
            &graph_program(&interface, &self.operations),
        );
        let contents = MlProgramPackageContents {
            model_document,
            weight_blob_file: self.weight_blob_file.into_bytes(),
        };
        Ok((interface, contents))
    }

    #[must_use]
    pub fn operation_count(&self) -> usize {
        self.operations.len()
    }

    /// An fp16 scalar constant.
    pub fn fp16_scalar(&mut self, scalar: f32) -> GraphValue {
        let constant_name = self.fresh_name();
        self.operations.push(constant_operation(
            &constant_name,
            &fp16_tensor_value(&[f32_to_f16_bits(scalar)], &[]),
            MilDataType::Float16,
            &[],
        ));
        GraphValue::new(constant_name, MilDataType::Float16, Vec::new())
    }

    /// An fp16 constant tensor; large ones are stored in the weight blob.
    pub fn fp16_constant(
        &mut self,
        dimensions: &[usize],
        fp16_values: &[u16],
    ) -> Result<GraphValue, MilGraphError> {
        let expected_element_count = validated_constant_element_count(dimensions, fp16_values)?;
        if expected_element_count <= LARGEST_IMMEDIATE_ELEMENT_COUNT {
            let constant_name = self.fresh_name();
            self.operations.push(constant_operation(
                &constant_name,
                &fp16_tensor_value(fp16_values, dimensions),
                MilDataType::Float16,
                dimensions,
            ));
            return Ok(GraphValue::new(
                constant_name,
                MilDataType::Float16,
                dimensions.to_vec(),
            ));
        }
        self.fp16_weight_blob(dimensions, fp16_values)
    }

    /// An fp16 weight tensor stored in the weight blob file regardless of size.
    pub fn fp16_weight_blob(
        &mut self,
        dimensions: &[usize],
        fp16_values: &[u16],
    ) -> Result<GraphValue, MilGraphError> {
        validated_constant_element_count(dimensions, fp16_values)?;
        let constant_name = self.fresh_name();
        let blob_offset = self.weight_blob_file.append_fp16(fp16_values);
        let encoded_value = weight_blob_value(MilDataType::Float16, dimensions, blob_offset);
        self.operations.push(constant_operation(
            &constant_name,
            &encoded_value,
            MilDataType::Float16,
            dimensions,
        ));
        Ok(GraphValue::new(
            constant_name,
            MilDataType::Float16,
            dimensions.to_vec(),
        ))
    }

    pub(crate) fn int32_list_constant(&mut self, int32_values: &[i32]) -> String {
        let constant_name = self.fresh_name();
        self.operations.push(constant_operation(
            &constant_name,
            &int32_tensor_value(int32_values, &[int32_values.len()]),
            MilDataType::Int32,
            &[int32_values.len()],
        ));
        constant_name
    }

    /// Sizes, offsets and permutations as an int32 list, refusing any that do not fit.
    pub(crate) fn size_list_constant(&mut self, sizes: &[usize]) -> Result<String, MilGraphError> {
        let mut int32_values = Vec::with_capacity(sizes.len());
        for size in sizes {
            int32_values.push(int32_parameter(*size)?);
        }
        Ok(self.int32_list_constant(&int32_values))
    }

    pub(crate) fn size_scalar_constant(&mut self, size: usize) -> Result<String, MilGraphError> {
        let int32_value = int32_parameter(size)?;
        Ok(self.int32_scalar_constant(int32_value))
    }

    pub(crate) fn int32_scalar_constant(&mut self, int32_value: i32) -> String {
        let constant_name = self.fresh_name();
        self.operations.push(constant_operation(
            &constant_name,
            &int32_tensor_value(&[int32_value], &[]),
            MilDataType::Int32,
            &[],
        ));
        constant_name
    }

    pub(crate) fn bool_constant(&mut self, bool_value: bool) -> String {
        let constant_name = self.fresh_name();
        self.operations.push(constant_operation(
            &constant_name,
            &bool_scalar_value(bool_value),
            MilDataType::Bool,
            &[],
        ));
        constant_name
    }

    pub(crate) fn string_constant(&mut self, text: &str) -> String {
        let constant_name = self.fresh_name();
        self.operations.push(constant_operation(
            &constant_name,
            &string_scalar_value(text),
            MilDataType::String,
            &[],
        ));
        constant_name
    }

    pub(crate) fn weight_blob_file(&mut self) -> &mut WeightBlobFile {
        &mut self.weight_blob_file
    }

    pub(crate) fn fresh_name(&mut self) -> String {
        let value_name = format!("v{}", self.next_value_number);
        self.next_value_number += 1;
        value_name
    }

    pub(crate) fn push_operation(&mut self, encoded_operation: Vec<u8>) {
        self.operations.push(encoded_operation);
    }
}

fn validated_constant_element_count(
    dimensions: &[usize],
    fp16_values: &[u16],
) -> Result<usize, MilGraphError> {
    let expected_element_count: usize = dimensions.iter().product();
    if fp16_values.len() != expected_element_count {
        return Err(MilGraphError::ConstantValueCount {
            dimensions: dimensions.to_vec(),
            expected: expected_element_count,
            actual: fp16_values.len(),
        });
    }
    Ok(expected_element_count)
}

fn int32_parameter(size: usize) -> Result<i32, MilGraphError> {
    match i32::try_from(size) {
        Ok(int32_value) => Ok(int32_value),
        Err(_) => Err(MilGraphError::ParameterTooLarge(size)),
    }
}

fn graph_program(interface: &GraphInterface, operations: &[Vec<u8>]) -> Vec<u8> {
    let mut function_inputs = Vec::new();
    for input in interface.inputs() {
        function_inputs.push((
            input.name(),
            tensor_value_type(MilDataType::Float16, &input.dimensions()),
        ));
    }
    let mut output_names = Vec::new();
    for output in interface.outputs() {
        output_names.push(output.name());
    }
    ml_program_envelope(&function_inputs, &output_names, operations)
}

#[cfg(test)]
#[path = "mil_graph_tests.rs"]
mod tests;
