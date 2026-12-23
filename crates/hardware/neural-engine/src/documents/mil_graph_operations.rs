//! The MIL operations a graph program is written with. Each one checks and
//! works out its output shape, writes the constants its parameters need, and
//! returns the new value.
//!
//! Parameter names and defaults follow the iOS 18 MIL opset ("CoreML8").

use super::ane_preflight::{matmul_mac_count, validate_tensor_shape_for_ane};
use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_shapes::GraphShapeError;
use super::mil_graph_shapes::{
    broadcast_dimensions, concatenated_dimensions, convolution_dimensions, matmul_dimensions,
    reduced_dimensions, reshaped_dimensions, resolved_axis, sliced_dimensions, split_dimensions,
    transposed_dimensions,
};
use super::mil_operations::{
    LookupTableWeightShape, shared_lookup_table_operation, weight_blob_value,
};
use crate::weights::affine_quantized::AffineQuantizedWeights;
use crate::weights::shared_lookup_tables::SharedLookupTables;
use crate::wire::mil_program::{MilDataType, MilOperation, tensor_value_type};
use crate::wire::weight_blob::WeightBlobFile;

/// Elementwise operations taking `x` and `y` with broadcasting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOperation {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
}

impl BinaryOperation {
    fn operator_name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Subtract => "sub",
            Self::Multiply => "mul",
            Self::Divide => "real_div",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
        }
    }
}

/// Elementwise operations taking only `x`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOperation {
    Exp,
    Sigmoid,
    Silu,
    Softplus,
    Sqrt,
    Square,
    Tanh,
    Relu,
    Abs,
}

impl UnaryOperation {
    fn operator_name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Sigmoid => "sigmoid",
            Self::Silu => "silu",
            Self::Softplus => "softplus",
            Self::Sqrt => "sqrt",
            Self::Square => "square",
            Self::Tanh => "tanh",
            Self::Relu => "relu",
            Self::Abs => "abs",
        }
    }
}

/// Reductions that keep the reduced axes as size one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Mean,
    Max,
}

/// Approximation mode for MIL's `gelu` activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeluMode {
    /// Exact error-function GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`).
    Exact,
    /// PyTorch tanh GELU approximation (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
    TanhApproximation,
}

impl GeluMode {
    fn mode_name(self) -> &'static str {
        match self {
            Self::Exact => "EXACT",
            Self::TanhApproximation => "TANH_APPROXIMATION",
        }
    }
}

impl Reduction {
    fn operator_name(self) -> &'static str {
        match self {
            Self::Sum => "reduce_sum",
            Self::Mean => "reduce_mean",
            Self::Max => "reduce_max",
        }
    }
}

impl MilGraph {
    pub fn binary(
        &mut self,
        operation: BinaryOperation,
        x: &GraphValue,
        y: &GraphValue,
    ) -> Result<GraphValue, MilGraphError> {
        let operator_name = operation.operator_name();
        let dimensions = broadcast_dimensions(operator_name, x.dimensions(), y.dimensions())?;
        Ok(self.emit(
            operator_name,
            &[("x", x.name()), ("y", y.name())],
            x.data_type(),
            dimensions,
        ))
    }

    /// `x` scaled by an fp16 constant.
    pub fn scale(&mut self, x: &GraphValue, factor: f32) -> Result<GraphValue, MilGraphError> {
        let factor_value = self.fp16_scalar(factor);
        self.binary(BinaryOperation::Multiply, x, &factor_value)
    }

    pub fn unary(
        &mut self,
        operation: UnaryOperation,
        x: &GraphValue,
    ) -> Result<GraphValue, MilGraphError> {
        let operator_name = operation.operator_name();
        Ok(self.emit(
            operator_name,
            &[("x", x.name())],
            x.data_type(),
            x.dimensions().to_vec(),
        ))
    }

    /// Gaussian Error Linear Unit (`gelu`) with either exact `erf` or PyTorch
    /// `tanh` approximation.
    pub fn gelu(&mut self, x: &GraphValue, mode: GeluMode) -> Result<GraphValue, MilGraphError> {
        let mode_constant = self.string_constant(mode.mode_name());
        Ok(self.emit(
            "gelu",
            &[("x", x.name()), ("mode", &mode_constant)],
            x.data_type(),
            x.dimensions().to_vec(),
        ))
    }

    /// `log(max(x, epsilon))` — MIL's natural logarithm requires an fp16
    /// `epsilon` parameter for numerical safety.
    pub fn log(&mut self, x: &GraphValue, epsilon: f32) -> Result<GraphValue, MilGraphError> {
        let epsilon_value = self.fp16_scalar(epsilon);
        Ok(self.emit(
            "log",
            &[("x", x.name()), ("epsilon", epsilon_value.name())],
            x.data_type(),
            x.dimensions().to_vec(),
        ))
    }

    /// `1 / sqrt(x + epsilon)`. The epsilon is an fp16 constant like `x`, so the
    /// model's 1e-6 is stored as a subnormal and anything below about 6e-8 as 0;
    /// both still keep a zero row finite as long as `x` itself is not exactly 0.
    pub fn rsqrt(&mut self, x: &GraphValue, epsilon: f32) -> Result<GraphValue, MilGraphError> {
        let epsilon_value = self.fp16_scalar(epsilon);
        Ok(self.emit(
            "rsqrt",
            &[("x", x.name()), ("epsilon", epsilon_value.name())],
            x.data_type(),
            x.dimensions().to_vec(),
        ))
    }

    pub fn reduce(
        &mut self,
        reduction: Reduction,
        x: &GraphValue,
        axes: &[i32],
    ) -> Result<GraphValue, MilGraphError> {
        let operator_name = reduction.operator_name();
        let dimensions = reduced_dimensions(operator_name, x.dimensions(), axes)?;
        let axes_constant = self.int32_list_constant(axes);
        let keep_dimensions_constant = self.bool_constant(true);
        Ok(self.emit(
            operator_name,
            &[
                ("x", x.name()),
                ("axes", &axes_constant),
                ("keep_dims", &keep_dimensions_constant),
            ],
            x.data_type(),
            dimensions,
        ))
    }

    pub fn softmax(&mut self, x: &GraphValue, axis: i32) -> Result<GraphValue, MilGraphError> {
        resolved_axis("softmax", axis, x.dimensions().len())?;
        let axis_constant = self.int32_scalar_constant(axis);
        Ok(self.emit(
            "softmax",
            &[("x", x.name()), ("axis", &axis_constant)],
            x.data_type(),
            x.dimensions().to_vec(),
        ))
    }

    /// Running sum along `axis`, the cumulative decay of a DeltaNet chunk.
    pub fn cumulative_sum(
        &mut self,
        x: &GraphValue,
        axis: i32,
    ) -> Result<GraphValue, MilGraphError> {
        resolved_axis("cumsum", axis, x.dimensions().len())?;
        let axis_constant = self.int32_scalar_constant(axis);
        let exclusive_constant = self.bool_constant(false);
        let reverse_constant = self.bool_constant(false);
        Ok(self.emit(
            "cumsum",
            &[
                ("x", x.name()),
                ("axis", &axis_constant),
                ("exclusive", &exclusive_constant),
                ("reverse", &reverse_constant),
            ],
            x.data_type(),
            x.dimensions().to_vec(),
        ))
    }

    pub fn reshape(
        &mut self,
        x: &GraphValue,
        dimensions: &[usize],
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions = reshaped_dimensions("reshape", x.dimensions(), dimensions)?;
        validate_tensor_shape_for_ane("reshape", &output_dimensions)?;
        let shape_constant = self.size_list_constant(dimensions)?;
        Ok(self.emit(
            "reshape",
            &[("x", x.name()), ("shape", &shape_constant)],
            x.data_type(),
            output_dimensions,
        ))
    }

    pub fn transpose(
        &mut self,
        x: &GraphValue,
        permutation: &[usize],
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions = transposed_dimensions("transpose", x.dimensions(), permutation)?;
        let permutation_constant = self.size_list_constant(permutation)?;
        Ok(self.emit(
            "transpose",
            &[("x", x.name()), ("perm", &permutation_constant)],
            x.data_type(),
            output_dimensions,
        ))
    }

    pub fn slice(
        &mut self,
        x: &GraphValue,
        begin: &[usize],
        size: &[usize],
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions = sliced_dimensions("slice_by_size", x.dimensions(), begin, size)?;
        let begin_constant = self.size_list_constant(begin)?;
        let size_constant = self.size_list_constant(size)?;
        Ok(self.emit(
            "slice_by_size",
            &[
                ("x", x.name()),
                ("begin", &begin_constant),
                ("size", &size_constant),
            ],
            x.data_type(),
            output_dimensions,
        ))
    }

    /// `x[..., first : first + count, ...]` along one axis.
    pub fn slice_axis(
        &mut self,
        x: &GraphValue,
        axis: usize,
        first: usize,
        count: usize,
    ) -> Result<GraphValue, MilGraphError> {
        let rank = x.dimensions().len();
        if axis >= rank {
            return Err(GraphShapeError::AxisOutOfRange {
                operation: "slice_by_size".to_owned(),
                axis: i32::try_from(axis).unwrap_or(i32::MAX),
                rank,
            }
            .into());
        }
        let mut begin = vec![0; rank];
        let mut size = x.dimensions().to_vec();
        begin[axis] = first;
        size[axis] = count;
        self.slice(x, &begin, &size)
    }

    /// Splits `x` into `split_count` equal parts along `axis`.
    pub fn split(
        &mut self,
        x: &GraphValue,
        axis: usize,
        split_count: usize,
    ) -> Result<Vec<GraphValue>, MilGraphError> {
        let part_dimensions = split_dimensions("split", x.dimensions(), axis, split_count)?;
        if split_count == 1 {
            return Ok(vec![x.clone()]);
        }
        let split_count_constant = self.size_scalar_constant(split_count)?;
        let axis_constant = self.size_scalar_constant(axis)?;
        let operation_name = self.fresh_name();
        let part_type = tensor_value_type(x.data_type(), &part_dimensions);
        let mut operation = MilOperation::new("split", &operation_name)
            .input_named("x", x.name())
            .input_named("num_splits", &split_count_constant)
            .input_named("axis", &axis_constant);
        let mut split_parts = Vec::with_capacity(split_count);
        for _ in 0..split_count {
            let part_name = self.fresh_name();
            operation = operation.output(&part_name, &part_type);
            split_parts.push(GraphValue::new(
                part_name,
                x.data_type(),
                part_dimensions.clone(),
            ));
        }
        self.push_operation(operation.into_bytes());
        Ok(split_parts)
    }

    pub fn concat(
        &mut self,
        parts: &[&GraphValue],
        axis: usize,
    ) -> Result<GraphValue, MilGraphError> {
        let mut part_dimensions = Vec::new();
        let mut part_names = Vec::new();
        for part in parts {
            part_dimensions.push(part.dimensions());
            part_names.push(part.name().to_owned());
        }
        let output_dimensions = concatenated_dimensions("concat", &part_dimensions, axis)?;
        validate_tensor_shape_for_ane("concat", &output_dimensions)?;
        self.record_tensor_shape(&output_dimensions);
        let axis_constant = self.size_scalar_constant(axis)?;
        let interleave_constant = self.bool_constant(false);
        let output_name = self.fresh_name();
        let operation = MilOperation::new("concat", &output_name)
            .input_named_list("values", &part_names)
            .input_named("axis", &axis_constant)
            .input_named("interleave", &interleave_constant)
            .output(
                &output_name,
                &tensor_value_type(parts[0].data_type(), &output_dimensions),
            );
        self.push_operation(operation.into_bytes());
        Ok(GraphValue::new(
            output_name,
            parts[0].data_type(),
            output_dimensions,
        ))
    }

    pub fn matmul(
        &mut self,
        x: &GraphValue,
        y: &GraphValue,
        transpose_x: bool,
        transpose_y: bool,
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions = matmul_dimensions(
            "matmul",
            x.dimensions(),
            y.dimensions(),
            transpose_x,
            transpose_y,
        )?;
        validate_tensor_shape_for_ane("matmul", &output_dimensions)?;
        self.record_matmul_macs(matmul_mac_count(
            x.dimensions(),
            &output_dimensions,
            transpose_x,
        ));
        let transpose_x_constant = self.bool_constant(transpose_x);
        let transpose_y_constant = self.bool_constant(transpose_y);
        Ok(self.emit(
            "matmul",
            &[
                ("x", x.name()),
                ("y", y.name()),
                ("transpose_x", &transpose_x_constant),
                ("transpose_y", &transpose_y_constant),
            ],
            x.data_type(),
            output_dimensions,
        ))
    }

    /// A stride-one convolution with `padding` `[top, bottom, left, right]`.
    pub fn convolution(
        &mut self,
        x: &GraphValue,
        weight: &GraphValue,
        padding: [usize; 4],
        groups: usize,
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions =
            convolution_dimensions("conv", x.dimensions(), weight.dimensions(), padding, groups)?;
        let strides_constant = self.int32_list_constant(&[1, 1]);
        let pad_type = if padding == [0, 0, 0, 0] {
            "valid"
        } else {
            "custom"
        };
        let pad_type_constant = self.string_constant(pad_type);
        let pad_constant = self.size_list_constant(&padding)?;
        let dilations_constant = self.int32_list_constant(&[1, 1]);
        let groups_constant = self.size_scalar_constant(groups)?;
        Ok(self.emit(
            "conv",
            &[
                ("x", x.name()),
                ("weight", weight.name()),
                ("strides", &strides_constant),
                ("pad_type", &pad_type_constant),
                ("pad", &pad_constant),
                ("dilations", &dilations_constant),
                ("groups", &groups_constant),
            ],
            x.data_type(),
            output_dimensions,
        ))
    }

    /// Layer normalization over `axes` without a gain or bias.
    pub fn layer_norm(
        &mut self,
        x: &GraphValue,
        axes: &[i32],
        epsilon: f32,
    ) -> Result<GraphValue, MilGraphError> {
        for axis in axes {
            resolved_axis("layer_norm", *axis, x.dimensions().len())?;
        }
        let axes_constant = self.int32_list_constant(axes);
        let epsilon_value = self.fp16_scalar(epsilon);
        Ok(self.emit(
            "layer_norm",
            &[
                ("x", x.name()),
                ("axes", &axes_constant),
                ("epsilon", epsilon_value.name()),
            ],
            x.data_type(),
            x.dimensions().to_vec(),
        ))
    }

    /// A `[output, input, 1, 1]` convolution weight decoded on the device from
    /// 8-bit codes and one table a `rows_per_table` rows, the form proven to
    /// stay on the Neural Engine for ternary weights.
    pub fn lookup_table_weight(
        &mut self,
        tables: &SharedLookupTables,
    ) -> Result<GraphValue, MilGraphError> {
        self.decoded_lookup_table(tables, LookupTableWeightShape::ConvolutionKernel)
    }

    /// The same weight decoded as an `[output, input]` matrix for a matmul,
    /// which sums wider than a convolution on the Neural Engine. The Neural
    /// Engine refuses to reshape a decoded weight, so the matrix is decoded
    /// in its own shape (issue #2900, rung 3).
    pub fn lookup_table_matrix(
        &mut self,
        tables: &SharedLookupTables,
    ) -> Result<GraphValue, MilGraphError> {
        self.decoded_lookup_table(tables, LookupTableWeightShape::Matrix)
    }

    fn decoded_lookup_table(
        &mut self,
        tables: &SharedLookupTables,
        weight_shape: LookupTableWeightShape,
    ) -> Result<GraphValue, MilGraphError> {
        let weight_name = self.fresh_name();
        let operation = shared_lookup_table_operation(
            &weight_name,
            tables,
            weight_shape,
            self.weight_blob_file(),
        )?;
        self.push_operation(operation);
        let dimensions = match weight_shape {
            LookupTableWeightShape::ConvolutionKernel => {
                vec![tables.output_channels, tables.input_channels, 1, 1]
            }
            LookupTableWeightShape::Matrix => vec![tables.output_channels, tables.input_channels],
        };
        Ok(GraphValue::new(
            weight_name,
            MilDataType::Float16,
            dimensions,
        ))
    }

    /// A `[output, input, 1, 1]` convolution weight decoded from affine-quantized
    /// codes and one per-block lookup table (`constexpr_lut_to_dense`).
    pub fn affine_lookup_table_weight(
        &mut self,
        part_weights: &AffineQuantizedWeights,
    ) -> GraphValue {
        let weight_name = self.fresh_name();
        let weight_dimensions = [
            part_weights.output_channels(),
            part_weights.input_channels(),
            1,
            1,
        ];
        let [block_rows, blocks_per_row] = part_weights.block_grid();
        let lookup_table_dimensions = [
            block_rows,
            blocks_per_row,
            1,
            1,
            part_weights.layout().code_count(),
            1,
        ];
        let (indices_type, indices_offset) =
            append_affine_codes(part_weights, self.weight_blob_file());
        let lookup_table_offset = self
            .weight_blob_file()
            .append_fp16(&part_weights.block_lookup_tables_fp16());
        let operation = MilOperation::new("constexpr_lut_to_dense", &weight_name)
            .input_value(
                "indices",
                &weight_blob_value(indices_type, &weight_dimensions, indices_offset),
            )
            .input_value(
                "lut",
                &weight_blob_value(
                    MilDataType::Float16,
                    &lookup_table_dimensions,
                    lookup_table_offset,
                ),
            )
            .output(
                &weight_name,
                &tensor_value_type(MilDataType::Float16, &weight_dimensions),
            )
            .into_bytes();
        self.push_operation(operation);
        GraphValue::new(
            weight_name,
            MilDataType::Float16,
            weight_dimensions.to_vec(),
        )
    }

    /// A `[output, input, 1, 1]` convolution weight decoded from affine-quantized
    /// codes with per-block scales and offsets (`constexpr_blockwise_shift_scale`).
    pub fn blockwise_shift_scale_weight(
        &mut self,
        part_weights: &AffineQuantizedWeights,
    ) -> GraphValue {
        let weight_name = self.fresh_name();
        let weight_dimensions = [
            part_weights.output_channels(),
            part_weights.input_channels(),
            1,
            1,
        ];
        let [block_rows, blocks_per_row] = part_weights.block_grid();
        let block_grid_dimensions = [block_rows, blocks_per_row, 1, 1];
        let (codes_type, codes_offset) = append_affine_codes(part_weights, self.weight_blob_file());
        let scales_offset = self
            .weight_blob_file()
            .append_fp16(part_weights.fp16_scales());
        let offsets_offset = self
            .weight_blob_file()
            .append_fp16(&part_weights.shift_scale_offsets_fp16());
        let operation = MilOperation::new("constexpr_blockwise_shift_scale", &weight_name)
            .input_value(
                "data",
                &weight_blob_value(codes_type, &weight_dimensions, codes_offset),
            )
            .input_value(
                "scale",
                &weight_blob_value(MilDataType::Float16, &block_grid_dimensions, scales_offset),
            )
            .input_value(
                "offset",
                &weight_blob_value(MilDataType::Float16, &block_grid_dimensions, offsets_offset),
            )
            .output(
                &weight_name,
                &tensor_value_type(MilDataType::Float16, &weight_dimensions),
            )
            .into_bytes();
        self.push_operation(operation);
        GraphValue::new(
            weight_name,
            MilDataType::Float16,
            weight_dimensions.to_vec(),
        )
    }

    /// Writes one operation, named by its fresh output, binding each parameter to
    /// a value or constant made earlier.
    pub(super) fn emit(
        &mut self,
        operator_name: &str,
        arguments: &[(&str, &str)],
        data_type: MilDataType,
        dimensions: Vec<usize>,
    ) -> GraphValue {
        self.record_tensor_shape(&dimensions);
        let output_name = self.fresh_name();
        let mut operation = MilOperation::new(operator_name, &output_name);
        for (parameter_name, bound_value_name) in arguments {
            operation = operation.input_named(parameter_name, bound_value_name);
        }
        let operation = operation.output(&output_name, &tensor_value_type(data_type, &dimensions));
        self.push_operation(operation.into_bytes());
        GraphValue::new(output_name, data_type, dimensions)
    }
}

fn append_affine_codes(
    part_weights: &AffineQuantizedWeights,
    weight_blob_file: &mut WeightBlobFile,
) -> (MilDataType, u64) {
    if part_weights.layout().code_bits == 8 {
        (
            MilDataType::UnsignedInt8,
            weight_blob_file.append_uint8(part_weights.codes()),
        )
    } else {
        (
            MilDataType::UnsignedInt4,
            weight_blob_file.append_uint4(part_weights.codes()),
        )
    }
}

#[cfg(test)]
#[path = "mil_graph_operations_tests.rs"]
mod tests;
