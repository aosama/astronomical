//! Closed-form ridge least-squares solver (`(M^T W M + Lambda) * Delta_U = M^T W T`) and
//! `EngramEdit` Eq. (4) per-row RMS projection.

use crate::error::Qwen4NgramCompilerError;

/// One weighted linear equation in the expression×N-gram mapping matrix `M`.
#[derive(Clone, Debug)]
pub struct MappingIncidenceRow {
    /// Sparse `(row_slot, coefficient)` entries summed to form the expression's representation delta.
    pub row_weights: Vec<(usize, f32)>,
    /// Positive importance weight `w_i` for this occurrence.
    pub equation_weight: f32,
    /// Target unscaled delta vector of length `row_width`.
    pub target_delta: Vec<f32>,
}

/// Solves `(M^T W M + diag(regularization)) * Delta_U = M^T W T` over `slot_count` rows of width
/// `row_width`. Uses an O(N * row_width) diagonal fast path when every equation hits a single row,
/// and exact Cholesky `L L^T` factorization whenever equations sum-aggregate multiple rows.
pub fn solve_ridge_mapping_system(
    equations: &[MappingIncidenceRow],
    slot_count: usize,
    regularization_by_slot: &[f32],
    row_width: usize,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    if slot_count == 0 || row_width == 0 {
        return Ok(Vec::new());
    }
    if regularization_by_slot.len() != slot_count
        || regularization_by_slot
            .iter()
            .any(|&lambda| lambda < 0.0 || !lambda.is_finite())
    {
        return Err(Qwen4NgramCompilerError::InvalidInput {
            reason: "regularization_by_slot must provide one finite non-negative weight per slot"
                .to_owned(),
        });
    }
    let is_pure_diagonal = equations
        .iter()
        .all(|equation| equation.row_weights.len() <= 1);
    if is_pure_diagonal {
        return solve_diagonal_ridge_system(
            equations,
            slot_count,
            regularization_by_slot,
            row_width,
        );
    }
    solve_coupled_cholesky_ridge_system(equations, slot_count, regularization_by_slot, row_width)
}

fn solve_diagonal_ridge_system(
    equations: &[MappingIncidenceRow],
    slot_count: usize,
    regularization_by_slot: &[f32],
    row_width: usize,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let mut denom_by_slot: Vec<f64> = regularization_by_slot
        .iter()
        .map(|&lambda| f64::from(lambda))
        .collect();
    let mut rhs_flat = vec![0.0_f64; slot_count * row_width];
    for equation in equations {
        let Some(&(slot_index, coeff)) = equation.row_weights.first() else {
            continue;
        };
        if slot_index >= slot_count || equation.target_delta.len() != row_width {
            return Err(Qwen4NgramCompilerError::InvalidInput {
                reason: "mapping equation slot or target width out of bounds".to_owned(),
            });
        }
        let weight = f64::from(equation.equation_weight);
        let coeff_f64 = f64::from(coeff);
        denom_by_slot[slot_index] += weight * coeff_f64 * coeff_f64;
        let scaled_weight = weight * coeff_f64;
        let rhs_slice = &mut rhs_flat[slot_index * row_width..(slot_index + 1) * row_width];
        for (rhs_elem, &target_val) in rhs_slice.iter_mut().zip(&equation.target_delta) {
            *rhs_elem += scaled_weight * f64::from(target_val);
        }
    }
    let mut solution_flat = vec![0.0_f32; slot_count * row_width];
    for (slot_index, &denom) in denom_by_slot.iter().enumerate() {
        if denom <= 1e-12 {
            continue;
        }
        let inv_denom = 1.0 / denom;
        for col_index in 0..row_width {
            let flat_pos = slot_index * row_width + col_index;
            solution_flat[flat_pos] = (rhs_flat[flat_pos] * inv_denom) as f32;
        }
    }
    Ok(solution_flat)
}

fn solve_coupled_cholesky_ridge_system(
    equations: &[MappingIncidenceRow],
    slot_count: usize,
    regularization_by_slot: &[f32],
    row_width: usize,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let (normal_matrix, rhs_flat) =
        assemble_normal_equations(equations, slot_count, regularization_by_slot, row_width)?;
    let cholesky_lower = factor_spd_cholesky(&normal_matrix, slot_count)?;
    solve_cholesky_multi_rhs(&cholesky_lower, &rhs_flat, slot_count, row_width)
}

fn assemble_normal_equations(
    equations: &[MappingIncidenceRow],
    slot_count: usize,
    regularization_by_slot: &[f32],
    row_width: usize,
) -> Result<(Vec<f64>, Vec<f64>), Qwen4NgramCompilerError> {
    let mut normal_matrix = vec![0.0_f64; slot_count * slot_count];
    for (slot_index, &lambda) in regularization_by_slot.iter().enumerate() {
        normal_matrix[slot_index * slot_count + slot_index] = f64::from(lambda).max(1e-9);
    }
    let mut rhs_flat = vec![0.0_f64; slot_count * row_width];
    for equation in equations {
        if equation.target_delta.len() != row_width {
            return Err(Qwen4NgramCompilerError::InvalidInput {
                reason: "mapping equation target width mismatch".to_owned(),
            });
        }
        accumulate_coupled_equation(
            equation,
            slot_count,
            row_width,
            &mut normal_matrix,
            &mut rhs_flat,
        )?;
    }
    Ok((normal_matrix, rhs_flat))
}

fn accumulate_coupled_equation(
    equation: &MappingIncidenceRow,
    slot_count: usize,
    row_width: usize,
    normal_matrix: &mut [f64],
    rhs_flat: &mut [f64],
) -> Result<(), Qwen4NgramCompilerError> {
    let weight = f64::from(equation.equation_weight);
    for &(row_slot, row_coeff) in &equation.row_weights {
        if row_slot >= slot_count {
            return Err(Qwen4NgramCompilerError::InvalidInput {
                reason: "mapping equation row slot out of bounds".to_owned(),
            });
        }
        let weighted_row = weight * f64::from(row_coeff);
        for &(col_slot, col_coeff) in &equation.row_weights {
            if col_slot >= slot_count {
                return Err(Qwen4NgramCompilerError::InvalidInput {
                    reason: "mapping equation col slot out of bounds".to_owned(),
                });
            }
            normal_matrix[row_slot * slot_count + col_slot] += weighted_row * f64::from(col_coeff);
        }
        let rhs_slice = &mut rhs_flat[row_slot * row_width..(row_slot + 1) * row_width];
        for (rhs_elem, &target_val) in rhs_slice.iter_mut().zip(&equation.target_delta) {
            *rhs_elem += weighted_row * f64::from(target_val);
        }
    }
    Ok(())
}

fn factor_spd_cholesky(
    normal_matrix: &[f64],
    dimension: usize,
) -> Result<Vec<f64>, Qwen4NgramCompilerError> {
    let mut lower = vec![0.0_f64; dimension * dimension];
    for row_index in 0..dimension {
        for col_index in 0..=row_index {
            let mut inner_sum = 0.0_f64;
            for pivot_index in 0..col_index {
                inner_sum += lower[row_index * dimension + pivot_index]
                    * lower[col_index * dimension + pivot_index];
            }
            let residual = normal_matrix[row_index * dimension + col_index] - inner_sum;
            if row_index == col_index {
                if residual <= 1e-12 {
                    return Err(Qwen4NgramCompilerError::InvalidInput {
                        reason: "normal matrix is not strictly positive definite".to_owned(),
                    });
                }
                lower[row_index * dimension + col_index] = residual.sqrt();
            } else {
                lower[row_index * dimension + col_index] =
                    residual / lower[col_index * dimension + col_index];
            }
        }
    }
    Ok(lower)
}

fn solve_cholesky_multi_rhs(
    lower: &[f64],
    rhs_flat: &[f64],
    dimension: usize,
    row_width: usize,
) -> Result<Vec<f32>, Qwen4NgramCompilerError> {
    let mut solution_flat = vec![0.0_f32; dimension * row_width];
    let mut forward_y = vec![0.0_f64; dimension];
    let mut backward_x = vec![0.0_f64; dimension];
    for col_index in 0..row_width {
        for row_index in 0..dimension {
            let mut sum = rhs_flat[row_index * row_width + col_index];
            for prev_index in 0..row_index {
                sum -= lower[row_index * dimension + prev_index] * forward_y[prev_index];
            }
            forward_y[row_index] = sum / lower[row_index * dimension + row_index];
        }
        for row_index in (0..dimension).rev() {
            let mut sum = forward_y[row_index];
            for next_index in (row_index + 1)..dimension {
                sum -= lower[next_index * dimension + row_index] * backward_x[next_index];
            }
            backward_x[row_index] = sum / lower[row_index * dimension + row_index];
            solution_flat[row_index * row_width + col_index] = backward_x[row_index] as f32;
        }
    }
    Ok(solution_flat)
}

/// Projects each updated row onto the `EngramEdit` Eq. (4) RMS ball around its pre-edit baseline.
pub fn clamp_row_deltas_rms(
    current_flat: &mut [f32],
    baseline_flat: &[f32],
    row_width: usize,
    max_delta_rms: f32,
) {
    if row_width == 0 || current_flat.len() != baseline_flat.len() || max_delta_rms <= 0.0 {
        return;
    }
    for (cur_row, base_row) in current_flat
        .chunks_mut(row_width)
        .zip(baseline_flat.chunks(row_width))
    {
        let delta_rms = compute_delta_rms(cur_row, base_row);
        if delta_rms > max_delta_rms {
            let scale = max_delta_rms / delta_rms;
            for (cur_elem, &base_elem) in cur_row.iter_mut().zip(base_row) {
                *cur_elem = base_elem + (*cur_elem - base_elem) * scale;
            }
        }
    }
}

pub(crate) fn compute_delta_rms(current_row: &[f32], baseline_row: &[f32]) -> f32 {
    if current_row.is_empty() {
        return 0.0;
    }
    let mean_sq_delta = current_row
        .iter()
        .zip(baseline_row)
        .map(|(&cur, &base)| (cur - base) * (cur - base))
        .sum::<f32>()
        / current_row.len() as f32;
    mean_sq_delta.sqrt()
}
