//! Synthetic inputs for the Gated DeltaNet programs of issue #2900, and the run
//! that compares a loaded program with the exact fp32 recurrence.
//!
//! Inputs look like the model's: queries and keys are unit vectors per head (the
//! layer L2-normalizes them, and scales queries by `1/√key_dimension`), log-decays
//! are at most zero, and update rates sit in `(0, 1)`. Every value is rounded to
//! fp16 before the reference sees it, so a comparison measures the program's
//! error and not the rounding of its inputs.

use std::error::Error;

use astronomical_neural_engine_research::gated_delta_reference::{
    GatedDeltaInputs, GatedDeltaShape, gated_delta_reference,
};
use astronomical_neural_engine_research::numerical_comparison::{
    NumericalComparison, compare_values,
};
use neural_engine::core_ml::CoreMlGraphProgram;
use neural_engine::documents::gated_delta_layout::{
    FINAL_STATE_NAME, INITIAL_STATE_NAME, KEYS_NAME, LOG_DECAYS_NAME, QUERIES_NAME,
    RECURRENCE_OUTPUTS_NAME, UPDATE_RATES_NAME, VALUES_NAME,
};
use neural_engine::weights::half_precision::{
    f16_bits_slice_to_f32, f16_bits_to_f32, f32_slice_to_f16_bits, f32_to_f16_bits,
};

use super::synthetic_values::next_unit_sample;

/// One run's inputs, channel-major, every value exactly representable in fp16.
#[derive(Clone)]
pub(crate) struct GatedDeltaCaseValues {
    pub queries: Vec<f32>,
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
    pub log_decays: Vec<f32>,
    pub update_rates: Vec<f32>,
    pub initial_state: Vec<f32>,
}

impl GatedDeltaCaseValues {
    pub(crate) fn as_reference_inputs(&self) -> GatedDeltaInputs<'_> {
        GatedDeltaInputs {
            queries: &self.queries,
            keys: &self.keys,
            values: &self.values,
            log_decays: &self.log_decays,
            update_rates: &self.update_rates,
            initial_state: &self.initial_state,
        }
    }
}

/// The ranges a case draws from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CaseRanges {
    pub lowest_log_decay: f32,
    pub lowest_update_rate: f32,
    pub highest_update_rate: f32,
    pub initial_state_spread: f32,
}

pub(crate) const MODEL_LIKE_RANGES: CaseRanges = CaseRanges {
    lowest_log_decay: -0.3,
    lowest_update_rate: 0.05,
    highest_update_rate: 0.95,
    initial_state_spread: 0.5,
};

/// How far one program run sits from the fp32 recurrence.
pub(crate) struct RecurrenceComparison {
    pub outputs: NumericalComparison,
    pub final_state: NumericalComparison,
}

impl RecurrenceComparison {
    pub(crate) fn lowest_cosine(&self) -> f64 {
        self.outputs
            .cosine_similarity
            .min(self.final_state.cosine_similarity)
    }
}

fn fp16_rounded(single: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(single))
}

fn uniform_values(count: usize, lowest: f32, highest: f32, generator_state: &mut u64) -> Vec<f32> {
    let mut sampled_values = Vec::with_capacity(count);
    for _ in 0..count {
        let unit_sample = next_unit_sample(generator_state);
        sampled_values.push(fp16_rounded(lowest + (highest - lowest) * unit_sample));
    }
    sampled_values
}

/// Unit vectors per head and token, times `scale`, channel-major.
fn unit_vectors_per_head(
    shape: GatedDeltaShape,
    scale: f32,
    generator_state: &mut u64,
) -> Vec<f32> {
    let token_count = shape.token_count;
    let mut channel_major = uniform_values(shape.key_element_count(), -1.0, 1.0, generator_state);
    for head_index in 0..shape.head_count {
        for token_index in 0..token_count {
            let mut square_sum = 0.0_f32;
            for key_channel in 0..shape.key_dimension {
                let element = channel_major
                    [(head_index * shape.key_dimension + key_channel) * token_count + token_index];
                square_sum += element * element;
            }
            let normalizer = scale / square_sum.sqrt().max(1.0e-6);
            for key_channel in 0..shape.key_dimension {
                let element = &mut channel_major
                    [(head_index * shape.key_dimension + key_channel) * token_count + token_index];
                *element = fp16_rounded(*element * normalizer);
            }
        }
    }
    channel_major
}

pub(crate) fn synthetic_case(
    shape: GatedDeltaShape,
    ranges: CaseRanges,
    seed: u64,
) -> GatedDeltaCaseValues {
    let mut generator_state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let query_scale = 1.0 / (shape.key_dimension as f32).sqrt();
    let spread = ranges.initial_state_spread;
    GatedDeltaCaseValues {
        queries: unit_vectors_per_head(shape, query_scale, &mut generator_state),
        keys: unit_vectors_per_head(shape, 1.0, &mut generator_state),
        values: uniform_values(shape.value_element_count(), -1.0, 1.0, &mut generator_state),
        log_decays: uniform_values(
            shape.gate_element_count(),
            ranges.lowest_log_decay,
            0.0,
            &mut generator_state,
        ),
        update_rates: uniform_values(
            shape.gate_element_count(),
            ranges.lowest_update_rate,
            ranges.highest_update_rate,
            &mut generator_state,
        ),
        initial_state: uniform_values(
            shape.state_element_count(),
            -spread,
            spread,
            &mut generator_state,
        ),
    }
}

/// Writes the case into `program`, predicts, and compares with the fp32
/// recurrence over the same fp16 inputs.
pub(crate) fn compare_program_with_reference(
    program: &mut CoreMlGraphProgram,
    shape: GatedDeltaShape,
    case_values: &GatedDeltaCaseValues,
) -> Result<RecurrenceComparison, Box<dyn Error>> {
    let (program_outputs, program_final_state) = run_program(program, case_values)?;
    let reference = gated_delta_reference(shape, &case_values.as_reference_inputs())?;
    Ok(RecurrenceComparison {
        outputs: compare_values(&reference.outputs, &program_outputs)?,
        final_state: compare_values(&reference.final_state, &program_final_state)?,
    })
}

/// One prediction; returns the outputs and the final state as f32.
pub(crate) fn run_program(
    program: &mut CoreMlGraphProgram,
    case_values: &GatedDeltaCaseValues,
) -> Result<(Vec<f32>, Vec<f32>), Box<dyn Error>> {
    let named_inputs = [
        (QUERIES_NAME, &case_values.queries),
        (KEYS_NAME, &case_values.keys),
        (VALUES_NAME, &case_values.values),
        (LOG_DECAYS_NAME, &case_values.log_decays),
        (UPDATE_RATES_NAME, &case_values.update_rates),
        (INITIAL_STATE_NAME, &case_values.initial_state),
    ];
    for (input_name, input_values) in named_inputs {
        program.write_input(input_name, &f32_slice_to_f16_bits(input_values))?;
    }
    program.predict()?;
    let outputs = read_named_output(program, RECURRENCE_OUTPUTS_NAME)?;
    let final_state = read_named_output(program, FINAL_STATE_NAME)?;
    Ok((outputs, final_state))
}

pub(crate) fn read_named_output(
    program: &mut CoreMlGraphProgram,
    output_name: &str,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let Some(output_index) = program.interface().output_index(output_name) else {
        return Err(format!("the program has no {output_name} output").into());
    };
    let element_count = program.interface().outputs()[output_index].element_count();
    let mut fp16_values = vec![0_u16; element_count];
    program.read_output(output_name, &mut fp16_values)?;
    Ok(f16_bits_slice_to_f32(&fp16_values))
}

/// Every token of each head reuses that head's first key, with `β = 0.999` and
/// no decay: the delta rule's hardest case, where `I + A` is furthest from `I`.
pub(crate) fn with_repeated_keys(case_values: &mut GatedDeltaCaseValues, shape: GatedDeltaShape) {
    let token_count = shape.token_count;
    for key_channel_row in 0..shape.head_count * shape.key_dimension {
        let first_token_key = case_values.keys[key_channel_row * token_count];
        case_values.keys[key_channel_row * token_count..(key_channel_row + 1) * token_count]
            .fill(first_token_key);
    }
    case_values.update_rates.fill(fp16_rounded(0.999));
    case_values.log_decays.fill(0.0);
}

/// A complete decay (`log g = −20`, the programs' floor) at each listed token in
/// every head, as a document boundary would cause.
pub(crate) fn with_resets(
    case_values: &mut GatedDeltaCaseValues,
    shape: GatedDeltaShape,
    reset_tokens: &[usize],
) {
    for head_index in 0..shape.head_count {
        for reset_token in reset_tokens {
            case_values.log_decays[head_index * shape.token_count + reset_token] = -20.0;
        }
    }
}

/// Column `token_index` of a channel-major `[channels, token_count]` block.
pub(crate) fn token_column(
    channel_major: &[f32],
    channel_count: usize,
    token_count: usize,
    token_index: usize,
) -> Vec<f32> {
    let mut column = Vec::with_capacity(channel_count);
    for channel_index in 0..channel_count {
        column.push(channel_major[channel_index * token_count + token_index]);
    }
    column
}

/// One token of a case, as the one-token program takes it, from `state`.
pub(crate) fn single_token_case(
    case_values: &GatedDeltaCaseValues,
    shape: GatedDeltaShape,
    token_index: usize,
    state: &[f32],
) -> GatedDeltaCaseValues {
    let token_count = shape.token_count;
    let key_channels = shape.head_count * shape.key_dimension;
    let value_channels = shape.head_count * shape.value_dimension;
    GatedDeltaCaseValues {
        queries: token_column(&case_values.queries, key_channels, token_count, token_index),
        keys: token_column(&case_values.keys, key_channels, token_count, token_index),
        values: token_column(
            &case_values.values,
            value_channels,
            token_count,
            token_index,
        ),
        log_decays: token_column(
            &case_values.log_decays,
            shape.head_count,
            token_count,
            token_index,
        ),
        update_rates: token_column(
            &case_values.update_rates,
            shape.head_count,
            token_count,
            token_index,
        ),
        initial_state: state.to_vec(),
    }
}

/// The first `kept_token_count` columns of a channel-major `[rows, token_count]` block.
pub(crate) fn leading_token_block(
    channel_major: &[f32],
    row_count: usize,
    token_count: usize,
    kept_token_count: usize,
) -> Vec<f32> {
    let mut kept_block = Vec::with_capacity(row_count * kept_token_count);
    for row_index in 0..row_count {
        let row_start = row_index * token_count;
        kept_block.extend_from_slice(&channel_major[row_start..row_start + kept_token_count]);
    }
    kept_block
}

/// The case cut to its first `kept_token_count` tokens, from the same state.
pub(crate) fn leading_tokens(
    case_values: &GatedDeltaCaseValues,
    shape: GatedDeltaShape,
    kept_token_count: usize,
) -> GatedDeltaCaseValues {
    let token_count = shape.token_count;
    let key_channels = shape.head_count * shape.key_dimension;
    let value_channels = shape.head_count * shape.value_dimension;
    GatedDeltaCaseValues {
        queries: leading_token_block(
            &case_values.queries,
            key_channels,
            token_count,
            kept_token_count,
        ),
        keys: leading_token_block(
            &case_values.keys,
            key_channels,
            token_count,
            kept_token_count,
        ),
        values: leading_token_block(
            &case_values.values,
            value_channels,
            token_count,
            kept_token_count,
        ),
        log_decays: leading_token_block(
            &case_values.log_decays,
            shape.head_count,
            token_count,
            kept_token_count,
        ),
        update_rates: leading_token_block(
            &case_values.update_rates,
            shape.head_count,
            token_count,
            kept_token_count,
        ),
        initial_state: case_values.initial_state.clone(),
    }
}
