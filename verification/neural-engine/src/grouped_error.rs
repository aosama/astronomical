//! How far a candidate sits from a reference, measured the way a later
//! normalization feels it (issue #2900, rung 3).
//!
//! A cosine over a whole tensor hides a small vector that is badly wrong: the
//! large vectors beside it carry the dot product. A decoder layer normalizes
//! each head's vector on its own, which turns a small vector's error into a
//! full-sized one. So the error is also taken per group, a run of channels at
//! one token (a head's vector), relative to that group's own length, and the
//! worst group is reported beside the overall figure.

use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroupedRelativeError {
    /// `‖candidate − reference‖ / ‖reference‖` over every value.
    pub overall: f64,
    /// The largest `‖candidate − reference‖ / ‖reference‖` of one group.
    pub worst_group: f64,
    /// The worst group's first channel and its token.
    pub worst_group_first_channel: usize,
    pub worst_group_token: usize,
    /// The median over groups, the typical vector's error.
    pub median_group: f64,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GroupedErrorError {
    #[error("reference has {reference_count} values but candidate has {candidate_count}")]
    LengthMismatch {
        reference_count: usize,
        candidate_count: usize,
    },
    #[error(
        "{value_count} values do not divide into tokens of {token_count} and groups of {group_channels} channels"
    )]
    UnevenGroups {
        value_count: usize,
        token_count: usize,
        group_channels: usize,
    },
}

/// Compares channel-major `[channels][tokens]` values in groups of
/// `group_channels` channels at one token. A group whose reference is all
/// zero counts as error 0 when the candidate is zero too, and as infinite
/// otherwise.
pub fn grouped_relative_error(
    reference: &[f32],
    candidate: &[f32],
    token_count: usize,
    group_channels: usize,
) -> Result<GroupedRelativeError, GroupedErrorError> {
    if reference.len() != candidate.len() {
        return Err(GroupedErrorError::LengthMismatch {
            reference_count: reference.len(),
            candidate_count: candidate.len(),
        });
    }
    let group_values = token_count * group_channels;
    if group_values == 0 || reference.is_empty() || !reference.len().is_multiple_of(group_values) {
        return Err(GroupedErrorError::UnevenGroups {
            value_count: reference.len(),
            token_count,
            group_channels,
        });
    }
    let mut group_errors = Vec::with_capacity(reference.len() / group_channels);
    let mut worst = (0.0_f64, 0_usize, 0_usize);
    let (mut error_energy, mut reference_energy) = (0.0_f64, 0.0_f64);
    for (group_index, (reference_group, candidate_group)) in reference
        .chunks_exact(group_values)
        .zip(candidate.chunks_exact(group_values))
        .enumerate()
    {
        for token_index in 0..token_count {
            let (group_error_energy, group_reference_energy) =
                token_energies(reference_group, candidate_group, token_count, token_index);
            error_energy += group_error_energy;
            reference_energy += group_reference_energy;
            let group_error = relative(group_error_energy, group_reference_energy);
            if group_error > worst.0 {
                worst = (group_error, group_index * group_channels, token_index);
            }
            group_errors.push(group_error);
        }
    }
    group_errors.sort_by(f64::total_cmp);
    Ok(GroupedRelativeError {
        overall: relative(error_energy, reference_energy),
        worst_group: worst.0,
        worst_group_first_channel: worst.1,
        worst_group_token: worst.2,
        median_group: group_errors[group_errors.len() / 2],
    })
}

/// One run of channels over every token: a head across the whole prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelGroupError {
    /// The reference's root-mean-square value in this group.
    pub reference_rms: f64,
    /// `‖candidate − reference‖ / ‖reference‖` over the group.
    pub relative_error: f64,
}

/// The error of each run of `group_channels` channels over all its tokens,
/// in channel order: which head is wrong, and whether it is a quiet one.
pub fn channel_group_errors(
    reference: &[f32],
    candidate: &[f32],
    token_count: usize,
    group_channels: usize,
) -> Result<Vec<ChannelGroupError>, GroupedErrorError> {
    // Checks the lengths and the division into groups.
    grouped_relative_error(reference, candidate, token_count, group_channels)?;
    let group_values = token_count * group_channels;
    let mut group_errors = Vec::with_capacity(reference.len() / group_values);
    for (reference_group, candidate_group) in reference
        .chunks_exact(group_values)
        .zip(candidate.chunks_exact(group_values))
    {
        let (mut error_energy, mut reference_energy) = (0.0_f64, 0.0_f64);
        for (reference_value, candidate_value) in reference_group.iter().zip(candidate_group) {
            let difference = f64::from(*candidate_value) - f64::from(*reference_value);
            error_energy += difference * difference;
            reference_energy += f64::from(*reference_value) * f64::from(*reference_value);
        }
        group_errors.push(ChannelGroupError {
            reference_rms: (reference_energy / group_values as f64).sqrt(),
            relative_error: relative(error_energy, reference_energy),
        });
    }
    Ok(group_errors)
}

/// `(Σ (candidate − reference)², Σ reference²)` over one group's channels at
/// `token_index`.
fn token_energies(
    reference_group: &[f32],
    candidate_group: &[f32],
    token_count: usize,
    token_index: usize,
) -> (f64, f64) {
    let (mut error_energy, mut reference_energy) = (0.0_f64, 0.0_f64);
    for (reference_row, candidate_row) in reference_group
        .chunks_exact(token_count)
        .zip(candidate_group.chunks_exact(token_count))
    {
        let reference_value = f64::from(reference_row[token_index]);
        let difference = f64::from(candidate_row[token_index]) - reference_value;
        error_energy += difference * difference;
        reference_energy += reference_value * reference_value;
    }
    (error_energy, reference_energy)
}

fn relative(error_energy: f64, reference_energy: f64) -> f64 {
    if error_energy == 0.0 {
        0.0
    } else if reference_energy == 0.0 || !error_energy.is_finite() {
        f64::INFINITY
    } else {
        (error_energy / reference_energy).sqrt()
    }
}

#[cfg(test)]
#[path = "grouped_error_tests.rs"]
mod tests;
