//! A typed builder for ML Programs with one or many inputs, outputs and
//! operations, shared by single projections, whole MLPs, and whole decoder
//! layers (issues #2900, #2999).
//!
//! This builder hands out typed values, writes each operation's parameter
//! constants itself, works out every output shape (see `mil_graph_shapes`) and
//! keeps the weights in one blob file. The operations live in
//! `mil_graph_operations`; this file holds the program's envelope, its
//! constants and its inputs and outputs.

use std::collections::HashMap;

use thiserror::Error;

use super::ane_preflight::{
    AnePreflightSummary, tensor_byte_size, validate_function_port_count,
    validate_tensor_shape_for_ane,
};
use super::decoder_layer::residual_scale::ResidualStreamScale;
use super::mil_graph_shapes::GraphShapeError;
use super::mil_operations::{
    SPECIFICATION_VERSION, constant_operation, ml_program_envelope, weight_blob_value,
};
use super::model_interface::{ModelDocumentError, graph_model_description};
use super::package_layout::MlProgramPackageContents;
use crate::graph_interface::{
    GraphFeature, GraphInt32Input, GraphInterface, GraphInterfaceError, GraphState,
};
use crate::weights::half_precision::f32_to_f16_bits;
use crate::wire::mil_program::{
    MilDataType, MilOperation, bool_scalar_value, bool_tensor_value, fp16_tensor_value,
    int32_tensor_value, state_value_type, string_scalar_value, tensor_value_type,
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

/// A handle to a persistent fp16 `MLState` tensor declared on a [`MilGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphStateHandle {
    name: String,
    dimensions: [usize; 4],
}

impl GraphStateHandle {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions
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
    #[error("state {name:?} expects fp16 tensor of shape {expected:?}, got {actual:?}")]
    StateShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error(
        "slice_update requires rank-{expected_rank} int32 bounds, got begin {begin_dimensions:?} and end {end_dimensions:?}"
    )]
    InvalidSliceUpdateBounds {
        expected_rank: usize,
        begin_dimensions: Vec<usize>,
        end_dimensions: Vec<usize>,
    },
    #[error(
        "{operation}: tensor rank {rank} exceeds Apple Neural Engine maximum rank {maximum_rank}"
    )]
    TensorRankExceeded {
        operation: String,
        rank: usize,
        maximum_rank: usize,
    },
    #[error(
        "{operation}: axis {axis} extent {extent} exceeds Apple Neural Engine maximum extent {maximum_extent}"
    )]
    AxisExtentExceeded {
        operation: String,
        axis: usize,
        extent: usize,
        maximum_extent: usize,
    },
    #[error(
        "MIL function declares {port_count} total ports (inputs + states + outputs), exceeding Apple Neural Engine maximum {maximum_ports}"
    )]
    FunctionPortLimitExceeded {
        port_count: usize,
        maximum_ports: usize,
    },
    #[error("{operation}: quantization scale must be finite and positive, got {scale_bits:#010x}")]
    InvalidQuantizationScale {
        operation: &'static str,
        scale_bits: u32,
    },
    #[error("{operation}: expected {expected:?} input tensor, got {actual:?}")]
    QuantizationTypeMismatch {
        operation: &'static str,
        expected: MilDataType,
        actual: MilDataType,
    },
}

/// An ML Program under construction. Values are named `v<number>` in the order
/// they are made, so a written program is the same bytes every time.
pub struct MilGraph {
    operations: Vec<Vec<u8>>,
    weight_blob_file: WeightBlobFile,
    inputs: Vec<GraphFeature>,
    int32_inputs: Vec<GraphInt32Input>,
    states: Vec<GraphState>,
    outputs: Vec<GraphFeature>,
    next_value_number: usize,
    /// Forces add/subtract stages even when the matmul is faster.
    staged_hadamard: bool,
    /// Forces the matmul even for one token, where the stages are faster.
    matmul_hadamard: bool,
    /// Constant residual-stream scale factor `s` in `(0.0, 1.0]` (issue #3469).
    residual_stream_scale: ResidualStreamScale,
    /// Emits ternary lookup-table projections as 1x1 convolutions instead of matmuls.
    convolution_projections: bool,
    /// Running ANE structural preflight metrics updated as ops are emitted.
    preflight_summary: AnePreflightSummary,
    /// `blob_reference_count` on `weight_blob_file` when this graph started,
    /// isolating this function's `BLOBFILE` count inside multifunction packages.
    initial_blob_reference_count: usize,
    /// Activation byte footprint per emitted or declared value name.
    activation_bytes_by_name: HashMap<String, u64>,
}

impl Default for MilGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl MilGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::with_weight_blob_file(WeightBlobFile::new())
    }

    /// Starts a graph that appends its weights to an existing `WeightBlobFile`,
    /// allowing several functions in one multifunction package to share blobs.
    #[must_use]
    pub fn with_weight_blob_file(weight_blob_file: WeightBlobFile) -> Self {
        let initial_blob_reference_count = weight_blob_file.blob_reference_count();
        Self {
            operations: Vec::new(),
            weight_blob_file,
            inputs: Vec::new(),
            int32_inputs: Vec::new(),
            states: Vec::new(),
            outputs: Vec::new(),
            next_value_number: 0,
            staged_hadamard: false,
            matmul_hadamard: false,
            residual_stream_scale: ResidualStreamScale::IDENTITY,
            convolution_projections: false,
            preflight_summary: AnePreflightSummary::default(),
            initial_blob_reference_count,
            activation_bytes_by_name: HashMap::new(),
        }
    }

    /// Returns static ANE structural metrics collected across all operations
    /// and declared ports in this graph so far.
    #[must_use]
    pub fn preflight_summary(&self) -> AnePreflightSummary {
        let mut summary = self.preflight_summary;
        summary.function_port_count = self.total_port_count();
        summary.blobfile_tensor_count = self
            .weight_blob_file
            .blob_reference_count()
            .saturating_sub(self.initial_blob_reference_count);
        summary
    }

    pub(crate) fn record_tensor_shape(&mut self, dimensions: &[usize]) {
        self.preflight_summary.maximum_rank =
            self.preflight_summary.maximum_rank.max(dimensions.len());
        if let Some(&widest_axis) = dimensions.iter().max() {
            self.preflight_summary.maximum_axis_extent =
                self.preflight_summary.maximum_axis_extent.max(widest_axis);
        }
    }

    pub(crate) fn record_matmul_macs(&mut self, mac_count: u64) {
        self.preflight_summary.largest_matmul_macs =
            self.preflight_summary.largest_matmul_macs.max(mac_count);
    }

    pub(crate) fn record_scalar_binary_op(&mut self) {
        self.preflight_summary.has_scalar_binary_ops = true;
    }

    pub(crate) fn record_activation_footprint(
        &mut self,
        value_name: &str,
        data_type: MilDataType,
        dimensions: &[usize],
        input_value_names: &[&str],
    ) {
        let output_bytes = tensor_byte_size(data_type, dimensions);
        self.preflight_summary.largest_activation_bytes = self
            .preflight_summary
            .largest_activation_bytes
            .max(output_bytes);
        let mut working_set_bytes = output_bytes;
        let mut seen_inputs: Vec<&str> = Vec::with_capacity(input_value_names.len());
        for &input_name in input_value_names {
            if seen_inputs.contains(&input_name) {
                continue;
            }
            seen_inputs.push(input_name);
            if let Some(&input_bytes) = self.activation_bytes_by_name.get(input_name) {
                working_set_bytes = working_set_bytes.saturating_add(input_bytes);
            }
        }
        self.preflight_summary.estimated_peak_working_set_bytes = self
            .preflight_summary
            .estimated_peak_working_set_bytes
            .max(working_set_bytes);
        self.activation_bytes_by_name
            .insert(value_name.to_owned(), output_bytes);
    }

    fn total_port_count(&self) -> usize {
        self.inputs.len() + self.int32_inputs.len() + self.states.len() + self.outputs.len()
    }

    /// Writes ternary lookup-table projections as 1x1 convolutions over
    /// `[1, channels, 1, tokens]` instead of 2D matmuls.
    pub fn use_convolution_projections(&mut self) {
        self.convolution_projections = true;
    }

    /// Configures a constant residual-stream scale factor `s` in `(0.0, 1.0]`
    /// for pre-norm decoder layers written into this graph (issue #3469).
    pub fn set_residual_stream_scale(&mut self, residual_stream_scale: ResidualStreamScale) {
        self.residual_stream_scale = residual_stream_scale;
    }

    #[must_use]
    pub fn residual_stream_scale(&self) -> ResidualStreamScale {
        self.residual_stream_scale
    }

    #[must_use]
    pub(crate) fn uses_convolution_projections(&self) -> bool {
        self.convolution_projections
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
    pub(crate) fn forces_staged_hadamard(&self) -> bool {
        self.staged_hadamard
    }

    #[must_use]
    pub(crate) fn rotates_in_stages(&self, token_count: usize) -> bool {
        if self.matmul_hadamard {
            return false;
        }
        self.staged_hadamard || token_count == 1
    }

    /// Declares an fp16 `[1, channels, 1, width]` input and returns its value.
    pub fn input(&mut self, feature: GraphFeature) -> GraphValue {
        let dimensions = feature.dimensions().to_vec();
        self.record_tensor_shape(&dimensions);
        self.record_activation_footprint(feature.name(), MilDataType::Float16, &dimensions, &[]);
        let input_value = GraphValue {
            name: feature.name().to_owned(),
            data_type: MilDataType::Float16,
            dimensions,
        };
        self.inputs.push(feature);
        input_value
    }

    /// Declares a rank-1 `[length]` int32 input and returns its value.
    pub fn int32_input(&mut self, input: GraphInt32Input) -> GraphValue {
        let dimensions = vec![input.length()];
        self.record_tensor_shape(&dimensions);
        self.record_activation_footprint(input.name(), MilDataType::Int32, &dimensions, &[]);
        let input_value = GraphValue {
            name: input.name().to_owned(),
            data_type: MilDataType::Int32,
            dimensions,
        };
        self.int32_inputs.push(input);
        input_value
    }

    /// Declares a persistent fp16 `[1, channels, 1, width]` `MLState` tensor
    /// and returns a handle for [`Self::read_state`] and [`Self::write_state`].
    pub fn state(&mut self, state: GraphState) -> GraphStateHandle {
        let handle = GraphStateHandle {
            name: state.name().to_owned(),
            dimensions: state.dimensions(),
        };
        self.states.push(state);
        handle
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
        let (interface, operations, weight_blob_file) = self.into_function_parts()?;
        let mut model_document = Vec::new();
        append_varint_field(&mut model_document, 1, SPECIFICATION_VERSION);
        append_bytes_field(&mut model_document, 2, &graph_model_description(&interface));
        append_bytes_field(
            &mut model_document,
            502,
            &graph_program(&interface, &operations),
        );
        let contents = MlProgramPackageContents {
            model_document,
            weight_blob_file: weight_blob_file.into_bytes(),
        };
        Ok((interface, contents))
    }

    /// Validates this graph as one MIL function and returns its interface,
    /// encoded operations, and accumulated weight blob file so a multifunction
    /// program can reuse the same weight blob across functions.
    pub(crate) fn into_function_parts(
        self,
    ) -> Result<(GraphInterface, Vec<Vec<u8>>, WeightBlobFile), MilGraphError> {
        validate_function_port_count(self.total_port_count())?;
        let interface = GraphInterface::with_int32_inputs_and_states(
            self.inputs,
            self.int32_inputs,
            self.states,
            self.outputs,
        )?;
        Ok((interface, self.operations, self.weight_blob_file))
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
        validate_tensor_shape_for_ane("const", dimensions)?;
        self.record_tensor_shape(dimensions);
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
        validate_tensor_shape_for_ane("const", dimensions)?;
        self.record_tensor_shape(dimensions);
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

    pub(crate) fn bool_list_constant(&mut self, bool_values: &[bool]) -> String {
        let constant_name = self.fresh_name();
        self.operations.push(constant_operation(
            &constant_name,
            &bool_tensor_value(bool_values, &[bool_values.len()]),
            MilDataType::Bool,
            &[bool_values.len()],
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

pub(crate) fn function_input_specs(interface: &GraphInterface) -> Vec<(&str, Vec<u8>)> {
    let mut function_inputs = Vec::new();
    for input in interface.inputs() {
        function_inputs.push((
            input.name(),
            tensor_value_type(MilDataType::Float16, &input.dimensions()),
        ));
    }
    for int32_input in interface.int32_inputs() {
        function_inputs.push((
            int32_input.name(),
            tensor_value_type(MilDataType::Int32, &[int32_input.length()]),
        ));
    }
    for state in interface.states() {
        function_inputs.push((
            state.name(),
            state_value_type(MilDataType::Float16, &state.dimensions()),
        ));
    }
    function_inputs
}

fn graph_program(interface: &GraphInterface, operations: &[Vec<u8>]) -> Vec<u8> {
    let function_inputs = function_input_specs(interface);
    let mut output_names = Vec::new();
    for output in interface.outputs() {
        output_names.push(output.name());
    }
    ml_program_envelope(&function_inputs, &output_names, operations)
}

#[cfg(test)]
#[path = "mil_graph_tests.rs"]
mod tests;
