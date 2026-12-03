//! The exact fp32 Gated DeltaNet recurrence, token by token, as the reference the
//! Neural Engine's chunked fp16 programs are judged against (issue #2900).
//!
//! Per head, with the state `S` of `value_dimension × key_dimension`:
//!
//! ```text
//! S_t = g_t · S_{t−1} + β_t · (v_t − g_t · S_{t−1} k_t) k_tᵀ
//! o_t = S_t q_t
//! ```
//!
//! which is what the GPU engine's `qwen3_5_gated_delta_step` computes in fp32.
//! Every tensor is channel-major, the layout of the programs' surfaces: row
//! `head · dimension + d` holds one channel across all tokens, and the state's
//! row `head · value_dimension + dv` holds one value row across the key columns.

use thiserror::Error;

/// The shape of one layer's recurrence over a run of tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedDeltaShape {
    pub head_count: usize,
    pub key_dimension: usize,
    pub value_dimension: usize,
    pub token_count: usize,
}

impl GatedDeltaShape {
    #[must_use]
    pub fn key_element_count(&self) -> usize {
        self.head_count * self.key_dimension * self.token_count
    }

    #[must_use]
    pub fn value_element_count(&self) -> usize {
        self.head_count * self.value_dimension * self.token_count
    }

    #[must_use]
    pub fn gate_element_count(&self) -> usize {
        self.head_count * self.token_count
    }

    #[must_use]
    pub fn state_element_count(&self) -> usize {
        self.head_count * self.value_dimension * self.key_dimension
    }
}

/// One run's inputs, channel-major. `log_decays` are `ln g_t ≤ 0` and
/// `update_rates` are `β_t`, one row per head.
pub struct GatedDeltaInputs<'inputs> {
    pub queries: &'inputs [f32],
    pub keys: &'inputs [f32],
    pub values: &'inputs [f32],
    pub log_decays: &'inputs [f32],
    pub update_rates: &'inputs [f32],
    pub initial_state: &'inputs [f32],
}

pub struct GatedDeltaOutputs {
    pub outputs: Vec<f32>,
    pub final_state: Vec<f32>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GatedDeltaReferenceError {
    #[error("{input} holds {actual} values where the shape needs {expected}")]
    WrongLength {
        input: &'static str,
        expected: usize,
        actual: usize,
    },
}

/// Runs the recurrence token by token in fp32.
pub fn gated_delta_reference(
    shape: GatedDeltaShape,
    inputs: &GatedDeltaInputs<'_>,
) -> Result<GatedDeltaOutputs, GatedDeltaReferenceError> {
    check_lengths(shape, inputs)?;
    let mut outputs = vec![0.0_f32; shape.value_element_count()];
    let mut final_state = inputs.initial_state.to_vec();
    for head_index in 0..shape.head_count {
        let state_offset = head_index * shape.value_dimension * shape.key_dimension;
        let head_state = &mut final_state
            [state_offset..state_offset + shape.value_dimension * shape.key_dimension];
        for token_index in 0..shape.token_count {
            step_one_token(
                shape,
                inputs,
                head_index,
                token_index,
                head_state,
                &mut outputs,
            );
        }
    }
    Ok(GatedDeltaOutputs {
        outputs,
        final_state,
    })
}

fn step_one_token(
    shape: GatedDeltaShape,
    inputs: &GatedDeltaInputs<'_>,
    head_index: usize,
    token_index: usize,
    head_state: &mut [f32],
    outputs: &mut [f32],
) {
    let token_count = shape.token_count;
    let gate_index = head_index * token_count + token_index;
    let decay = inputs.log_decays[gate_index].exp();
    let update_rate = inputs.update_rates[gate_index];
    let first_key_channel = head_index * shape.key_dimension;
    let first_value_channel = head_index * shape.value_dimension;
    for state_value in head_state.iter_mut() {
        *state_value *= decay;
    }
    for value_channel in 0..shape.value_dimension {
        let state_row = &mut head_state
            [value_channel * shape.key_dimension..(value_channel + 1) * shape.key_dimension];
        let mut recalled_value = 0.0_f32;
        for key_channel in 0..shape.key_dimension {
            recalled_value += state_row[key_channel]
                * inputs.keys[(first_key_channel + key_channel) * token_count + token_index];
        }
        let correction = update_rate
            * (inputs.values[(first_value_channel + value_channel) * token_count + token_index]
                - recalled_value);
        let mut output_value = 0.0_f32;
        for key_channel in 0..shape.key_dimension {
            state_row[key_channel] += correction
                * inputs.keys[(first_key_channel + key_channel) * token_count + token_index];
            output_value += state_row[key_channel]
                * inputs.queries[(first_key_channel + key_channel) * token_count + token_index];
        }
        outputs[(first_value_channel + value_channel) * token_count + token_index] = output_value;
    }
}

fn check_lengths(
    shape: GatedDeltaShape,
    inputs: &GatedDeltaInputs<'_>,
) -> Result<(), GatedDeltaReferenceError> {
    let expected_lengths = [
        ("queries", shape.key_element_count(), inputs.queries.len()),
        ("keys", shape.key_element_count(), inputs.keys.len()),
        ("values", shape.value_element_count(), inputs.values.len()),
        (
            "log_decays",
            shape.gate_element_count(),
            inputs.log_decays.len(),
        ),
        (
            "update_rates",
            shape.gate_element_count(),
            inputs.update_rates.len(),
        ),
        (
            "initial_state",
            shape.state_element_count(),
            inputs.initial_state.len(),
        ),
    ];
    for (input, expected, actual) in expected_lengths {
        if expected != actual {
            return Err(GatedDeltaReferenceError::WrongLength {
                input,
                expected,
                actual,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "gated_delta_reference_tests.rs"]
mod tests;
