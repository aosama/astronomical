//! Output shapes of the MIL operations a graph program uses, worked out when the
//! graph is written. An ML Program states every value's type, and a wrong one is
//! refused by Core ML's compiler with little said about where; catching it here
//! names the operation.

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GraphShapeError {
    #[error("{operation}: shapes {left:?} and {right:?} do not broadcast")]
    NotBroadcastable {
        operation: String,
        left: Vec<usize>,
        right: Vec<usize>,
    },
    #[error("{operation}: axis {axis} is outside rank {rank}")]
    AxisOutOfRange {
        operation: String,
        axis: i32,
        rank: usize,
    },
    #[error("{operation}: {detail}")]
    Mismatch { operation: String, detail: String },
}

/// NumPy broadcasting, which MIL's elementwise operations follow.
pub fn broadcast_dimensions(
    operation: &str,
    left: &[usize],
    right: &[usize],
) -> Result<Vec<usize>, GraphShapeError> {
    let output_rank = left.len().max(right.len());
    let mut output_dimensions = Vec::with_capacity(output_rank);
    for output_axis in 0..output_rank {
        let left_size = aligned_dimension(left, output_rank, output_axis);
        let right_size = aligned_dimension(right, output_rank, output_axis);
        output_dimensions.push(if left_size == right_size || right_size == 1 {
            left_size
        } else if left_size == 1 {
            right_size
        } else {
            return Err(GraphShapeError::NotBroadcastable {
                operation: operation.to_owned(),
                left: left.to_vec(),
                right: right.to_vec(),
            });
        });
    }
    Ok(output_dimensions)
}

fn aligned_dimension(dimensions: &[usize], output_rank: usize, output_axis: usize) -> usize {
    let leading_count = output_rank - dimensions.len();
    if output_axis < leading_count {
        1
    } else {
        dimensions[output_axis - leading_count]
    }
}

/// A MIL axis, which may count from the end, as an index into `rank` axes.
pub fn resolved_axis(operation: &str, axis: i32, rank: usize) -> Result<usize, GraphShapeError> {
    let resolved = if axis < 0 {
        rank as i64 + i64::from(axis)
    } else {
        i64::from(axis)
    };
    if resolved < 0 || resolved >= rank as i64 {
        return Err(GraphShapeError::AxisOutOfRange {
            operation: operation.to_owned(),
            axis,
            rank,
        });
    }
    Ok(resolved as usize)
}

/// A reduction that keeps its reduced axes as size one.
pub fn reduced_dimensions(
    operation: &str,
    dimensions: &[usize],
    axes: &[i32],
) -> Result<Vec<usize>, GraphShapeError> {
    let mut output_dimensions = dimensions.to_vec();
    for axis in axes {
        output_dimensions[resolved_axis(operation, *axis, dimensions.len())?] = 1;
    }
    Ok(output_dimensions)
}

/// `matmul` over the last two axes with the leading axes broadcast.
pub fn matmul_dimensions(
    operation: &str,
    left: &[usize],
    right: &[usize],
    transpose_left: bool,
    transpose_right: bool,
) -> Result<Vec<usize>, GraphShapeError> {
    if left.len() < 2 || right.len() < 2 {
        return Err(mismatch(operation, "matmul needs rank two or more"));
    }
    let (left_rows, left_inner) = last_two(left, transpose_left);
    let (right_inner, right_columns) = last_two(right, transpose_right);
    if left_inner != right_inner {
        return Err(mismatch(
            operation,
            &format!("inner sizes {left_inner} and {right_inner} differ"),
        ));
    }
    let mut output_dimensions = broadcast_dimensions(
        operation,
        &left[..left.len() - 2],
        &right[..right.len() - 2],
    )?;
    output_dimensions.push(left_rows);
    output_dimensions.push(right_columns);
    Ok(output_dimensions)
}

fn last_two(dimensions: &[usize], is_transposed: bool) -> (usize, usize) {
    let rows = dimensions[dimensions.len() - 2];
    let columns = dimensions[dimensions.len() - 1];
    if is_transposed {
        (columns, rows)
    } else {
        (rows, columns)
    }
}

/// `reshape` keeps the element count.
pub fn reshaped_dimensions(
    operation: &str,
    dimensions: &[usize],
    new_dimensions: &[usize],
) -> Result<Vec<usize>, GraphShapeError> {
    let element_count: usize = dimensions.iter().product();
    let new_element_count: usize = new_dimensions.iter().product();
    if element_count != new_element_count {
        return Err(mismatch(
            operation,
            &format!("cannot reshape {dimensions:?} into {new_dimensions:?}"),
        ));
    }
    Ok(new_dimensions.to_vec())
}

/// `transpose` with `permutation` naming, for each output axis, its input axis.
pub fn transposed_dimensions(
    operation: &str,
    dimensions: &[usize],
    permutation: &[usize],
) -> Result<Vec<usize>, GraphShapeError> {
    let mut is_used = vec![false; dimensions.len()];
    let mut output_dimensions = Vec::with_capacity(dimensions.len());
    for input_axis in permutation {
        if *input_axis >= dimensions.len() || is_used[*input_axis] {
            return Err(mismatch(
                operation,
                &format!(
                    "{permutation:?} is not a permutation of rank {}",
                    dimensions.len()
                ),
            ));
        }
        is_used[*input_axis] = true;
        output_dimensions.push(dimensions[*input_axis]);
    }
    if output_dimensions.len() != dimensions.len() {
        return Err(mismatch(operation, "the permutation's rank differs"));
    }
    Ok(output_dimensions)
}

/// `slice_by_size` from `begin` taking `size` along every axis.
pub fn sliced_dimensions(
    operation: &str,
    dimensions: &[usize],
    begin: &[usize],
    size: &[usize],
) -> Result<Vec<usize>, GraphShapeError> {
    if begin.len() != dimensions.len() || size.len() != dimensions.len() {
        return Err(mismatch(
            operation,
            "begin and size need one entry per axis",
        ));
    }
    for axis_index in 0..dimensions.len() {
        if size[axis_index] == 0 || begin[axis_index] + size[axis_index] > dimensions[axis_index] {
            return Err(mismatch(
                operation,
                &format!("slice {begin:?} + {size:?} leaves {dimensions:?}"),
            ));
        }
    }
    Ok(size.to_vec())
}

/// `split` into `split_count` equal parts along `axis`.
pub fn split_dimensions(
    operation: &str,
    dimensions: &[usize],
    axis: usize,
    split_count: usize,
) -> Result<Vec<usize>, GraphShapeError> {
    if axis >= dimensions.len() {
        return Err(GraphShapeError::AxisOutOfRange {
            operation: operation.to_owned(),
            axis: i32::try_from(axis).unwrap_or(i32::MAX),
            rank: dimensions.len(),
        });
    }
    if split_count == 0 || !dimensions[axis].is_multiple_of(split_count) {
        return Err(mismatch(
            operation,
            &format!(
                "axis {axis} of length {} does not divide into {split_count} equal parts",
                dimensions[axis]
            ),
        ));
    }
    let mut part_dimensions = dimensions.to_vec();
    part_dimensions[axis] /= split_count;
    Ok(part_dimensions)
}

/// `concat` along `axis`; every other axis must agree.
pub fn concatenated_dimensions(
    operation: &str,
    parts: &[&[usize]],
    axis: usize,
) -> Result<Vec<usize>, GraphShapeError> {
    let Some(first_part) = parts.first() else {
        return Err(mismatch(operation, "nothing to concatenate"));
    };
    let mut output_dimensions = first_part.to_vec();
    if axis >= output_dimensions.len() {
        return Err(mismatch(operation, "the axis is outside the rank"));
    }
    output_dimensions[axis] = 0;
    for part in parts {
        let mut is_aligned_with_first_part = part.len() == first_part.len();
        for axis_index in 0..part.len().min(first_part.len()) {
            is_aligned_with_first_part &=
                axis_index == axis || part[axis_index] == first_part[axis_index];
        }
        if !is_aligned_with_first_part {
            return Err(mismatch(
                operation,
                &format!("{part:?} does not line up with {first_part:?}"),
            ));
        }
        output_dimensions[axis] += part[axis];
    }
    Ok(output_dimensions)
}

/// A stride-one convolution over `[batch, channels, height, width]` with the
/// given padding `[top, bottom, left, right]` and `groups`.
pub fn convolution_dimensions(
    operation: &str,
    input: &[usize],
    weight: &[usize],
    padding: [usize; 4],
    groups: usize,
) -> Result<Vec<usize>, GraphShapeError> {
    if input.len() != 4 || weight.len() != 4 {
        return Err(mismatch(operation, "conv needs rank-four input and weight"));
    }
    // MIL conv weights are [output channels, input channels per group, height, width].
    let kernel_height = weight[2];
    let kernel_width = weight[3];
    let padded_height = input[2] + padding[0] + padding[1];
    let padded_width = input[3] + padding[2] + padding[3];
    if groups == 0
        || !input[1].is_multiple_of(groups)
        || !weight[0].is_multiple_of(groups)
        || input[1] / groups != weight[1]
        || padded_height < kernel_height
        || padded_width < kernel_width
    {
        return Err(mismatch(
            operation,
            &format!("input {input:?} does not fit weight {weight:?} in {groups} groups"),
        ));
    }
    Ok(vec![
        input[0],
        weight[0],
        padded_height - kernel_height + 1,
        padded_width - kernel_width + 1,
    ])
}

fn mismatch(operation: &str, detail: &str) -> GraphShapeError {
    GraphShapeError::Mismatch {
        operation: operation.to_owned(),
        detail: detail.to_owned(),
    }
}

#[cfg(test)]
#[path = "mil_graph_shapes_tests.rs"]
mod tests;
