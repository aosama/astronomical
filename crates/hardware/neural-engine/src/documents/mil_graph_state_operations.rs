//! Persistent `MLState` and in-place `slice_update` operations on [`MilGraph`].

use super::mil_graph::{GraphStateHandle, GraphValue, MilGraph, MilGraphError};
use super::mil_graph_operations::BinaryOperation;
use crate::wire::mil_program::{MilDataType, MilOperation};

impl MilGraph {
    /// Reads the current fp16 tensor held in a persistent `MLState` buffer.
    pub fn read_state(&mut self, state: &GraphStateHandle) -> GraphValue {
        self.emit(
            "read_state",
            &[("input", state.name())],
            MilDataType::Float16,
            state.dimensions().to_vec(),
        )
    }

    /// Writes `new_value` into a persistent `MLState` buffer (producing no
    /// MIL output value).
    pub fn write_state(
        &mut self,
        state: &GraphStateHandle,
        new_value: &GraphValue,
    ) -> Result<(), MilGraphError> {
        if new_value.data_type() != MilDataType::Float16
            || new_value.dimensions() != state.dimensions()
        {
            return Err(MilGraphError::StateShapeMismatch {
                name: state.name().to_owned(),
                expected: state.dimensions().to_vec(),
                actual: new_value.dimensions().to_vec(),
            });
        }
        let operation_name = self.fresh_name();
        let operation = MilOperation::new("write_state", &operation_name)
            .input_named("input", state.name())
            .input_named("data", new_value.name())
            .into_bytes();
        self.push_operation(operation);
        Ok(())
    }

    /// Replaces `source[..., start : start + update.shape[axis], ...]` along
    /// `axis` with `update`, where `axis_start` is a rank-1 `[1]` int32 input
    /// holding the starting index on `axis`.
    ///
    /// Setting `begin_mask` and `end_mask` on every other axis and computing
    /// `end = axis_start + update.shape[axis]` lets Core ML prove the slice
    /// extent statically and fuse `read_state -> slice_update -> write_state`
    /// into an in-place update of the `MLState` buffer.
    pub fn slice_update_axis(
        &mut self,
        source: &GraphValue,
        update: &GraphValue,
        axis: usize,
        axis_start: &GraphValue,
    ) -> Result<GraphValue, MilGraphError> {
        let rank = source.dimensions().len();
        if axis >= rank
            || update.dimensions().len() != rank
            || axis_start.data_type() != MilDataType::Int32
            || axis_start.dimensions() != [1]
        {
            return Err(MilGraphError::InvalidSliceUpdateBounds {
                expected_rank: rank,
                begin_dimensions: axis_start.dimensions().to_vec(),
                end_dimensions: update.dimensions().to_vec(),
            });
        }
        let update_extent = i32::try_from(update.dimensions()[axis])
            .map_err(|_| MilGraphError::ParameterTooLarge(update.dimensions()[axis]))?;
        let extent_constant = self.int32_list_constant(&[update_extent]);
        let extent_value = GraphValue::new(extent_constant, MilDataType::Int32, vec![1]);
        let axis_end = self.binary(BinaryOperation::Add, axis_start, &extent_value)?;

        let zero_constant = self.int32_list_constant(&[0]);
        let zero_value = GraphValue::new(zero_constant, MilDataType::Int32, vec![1]);
        let mut begin_parts = Vec::with_capacity(rank);
        let mut end_parts = Vec::with_capacity(rank);
        let mut other_axes_mask = vec![true; rank];
        other_axes_mask[axis] = false;
        for dimension_index in 0..rank {
            if dimension_index == axis {
                begin_parts.push(axis_start);
                end_parts.push(&axis_end);
            } else {
                begin_parts.push(&zero_value);
                end_parts.push(&zero_value);
            }
        }
        let begin = self.concat(&begin_parts, 0)?;
        let end = self.concat(&end_parts, 0)?;

        let ones = vec![1_i32; rank];
        let falses = vec![false; rank];
        let stride_constant = self.int32_list_constant(&ones);
        let begin_mask_constant = self.bool_list_constant(&other_axes_mask);
        let end_mask_constant = self.bool_list_constant(&other_axes_mask);
        let squeeze_mask_constant = self.bool_list_constant(&falses);
        Ok(self.emit(
            "slice_update",
            &[
                ("x", source.name()),
                ("update", update.name()),
                ("begin", begin.name()),
                ("end", end.name()),
                ("stride", &stride_constant),
                ("begin_mask", &begin_mask_constant),
                ("end_mask", &end_mask_constant),
                ("squeeze_mask", &squeeze_mask_constant),
            ],
            source.data_type(),
            source.dimensions().to_vec(),
        ))
    }
}
