//! Safe `slice_by_size` lowering for Apple Neural Engine MIL graphs.
//!
//! On Apple Neural Engine hardware, emitting `slice_by_size` with a nonzero
//! `begin` offset along the last (width) axis hits two silicon/compiler hazards:
//! 1. On newer Apple silicon under macOS 27.2+, multiple width-offset slices
//!    feeding matmuls inside one fused graph can return wrong columns or fail
//!    compilation.
//! 2. On pre-A16 chips (M1–M3), the same path uses a Q.4 fixed-point crop-DMA
//!    that clamps magnitudes above 4,094 (`65,504 / 16`) to `±inf`.
//!
//! Any slice with `begin[last] > 0` is therefore lowered through a zero-offset
//! last-axis slice after moving the last axis off the trailing position (issue
//! #3467).

use super::mil_graph::{GraphValue, MilGraph, MilGraphError};
use super::mil_graph_shapes::{GraphShapeError, sliced_dimensions};

impl MilGraph {
    /// Slices `x` from `begin` taking `size` along every axis, routing any
    /// nonzero last-axis begin off the last axis so every emitted
    /// `slice_by_size` has `begin[last] == 0`.
    pub fn slice(
        &mut self,
        x: &GraphValue,
        begin: &[usize],
        size: &[usize],
    ) -> Result<GraphValue, MilGraphError> {
        let output_dimensions = sliced_dimensions("slice_by_size", x.dimensions(), begin, size)?;
        if begin.last().copied().unwrap_or(0) == 0 {
            return self.emit_slice_by_size(x, begin, size, output_dimensions);
        }
        self.slice_off_last_axis(x, begin, size)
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

    fn emit_slice_by_size(
        &mut self,
        x: &GraphValue,
        begin: &[usize],
        size: &[usize],
        output_dimensions: Vec<usize>,
    ) -> Result<GraphValue, MilGraphError> {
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

    fn slice_off_last_axis(
        &mut self,
        x: &GraphValue,
        begin: &[usize],
        size: &[usize],
    ) -> Result<GraphValue, MilGraphError> {
        let rank = x.dimensions().len();
        if rank == 1 {
            let expanded = self.reshape(x, &[x.dimensions()[0], 1])?;
            let sliced = self.emit_slice_by_size(
                &expanded,
                &[begin[0], 0],
                &[size[0], 1],
                vec![size[0], 1],
            )?;
            return self.reshape(&sliced, &[size[0]]);
        }
        let last_axis = rank - 1;
        let prepared = self.slice_leading_axes_if_needed(x, begin, size, last_axis)?;
        let swap_last_two = swap_last_two_axes_permutation(rank);
        let transposed = self.transpose(&prepared, &swap_last_two)?;
        let mut swapped_begin = vec![0; rank];
        let mut swapped_size = transposed.dimensions().to_vec();
        swapped_begin[last_axis - 1] = begin[last_axis];
        swapped_size[last_axis - 1] = size[last_axis];
        let sliced = self.emit_slice_by_size(
            &transposed,
            &swapped_begin,
            &swapped_size,
            swapped_size.clone(),
        )?;
        self.transpose(&sliced, &swap_last_two)
    }

    fn slice_leading_axes_if_needed(
        &mut self,
        x: &GraphValue,
        begin: &[usize],
        size: &[usize],
        last_axis: usize,
    ) -> Result<GraphValue, MilGraphError> {
        let has_leading_slice = (0..last_axis).any(|axis_index| {
            begin[axis_index] > 0 || size[axis_index] < x.dimensions()[axis_index]
        });
        if !has_leading_slice {
            return Ok(x.clone());
        }
        let mut leading_begin = begin.to_vec();
        let mut leading_size = size.to_vec();
        leading_begin[last_axis] = 0;
        leading_size[last_axis] = x.dimensions()[last_axis];
        self.emit_slice_by_size(x, &leading_begin, &leading_size, leading_size.clone())
    }
}

fn swap_last_two_axes_permutation(rank: usize) -> Vec<usize> {
    let mut permutation: Vec<usize> = (0..rank).collect();
    permutation.swap(rank - 2, rank - 1);
    permutation
}
