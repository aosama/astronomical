//! Bounded capability probe for the register-ordered 4-bit group-64 and
//! 2-bit group-128 matmul kernels.
//!
//! The kernel needs the M5 GPU's matrix units (Metal Performance
//! Primitives); MLX compiles its source only when it first runs, so only an
//! evaluation proves a chip can use it. The probe converts one weight into
//! register order and runs one 6-row, 32-column,
//! 256-wide projection whose answer is exact: integer codes with scale 1 and
//! bias -8 give weights from -8 to 7, and each row holds three ones, so every
//! output is a small integer bf16 stores exactly. The expected values come from
//! the host, independent of MLX.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::kernel_capability_registry::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, KernelCapabilityError, validate_probe_outputs,
};
use model_primitives::row_batched_matmul::{
    ProjectionInput, RegisterOrderedFormat, RegisterOrderedWeight, RowBatchedMatmulKernels,
    register_ordered_matmul, register_ordered_prefill_matmul, register_ordered_projection,
};

/// Registry identifier of the row-batched 4-bit matmul.
pub const ROW_BATCHED_MATMUL: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("row_batched_matmul");

pub fn capability_probes(runtime: &MlxRuntime) -> Vec<Box<dyn CustomMetalKernelProbe + '_>> {
    vec![Box::new(RowBatchedMatmulProbe { runtime })]
}

const PROBE_ROW_COUNT: usize = 6;
const PROBE_OUTPUT_WIDTH: usize = 32;
const PROBE_INPUT_WIDTH: usize = 256;
struct FormatProbeSpec {
    format: RegisterOrderedFormat,
    parameter_dtype: MlxDtype,
    column_multiplier: usize,
    bias: f32,
    one_offsets: &'static [usize],
}

const FOUR_BIT_PROBE: FormatProbeSpec = FormatProbeSpec {
    format: RegisterOrderedFormat::FourBitGroup64,
    parameter_dtype: MlxDtype::BFloat16,
    column_multiplier: 7,
    bias: -8.0,
    one_offsets: &[0, 64, 128],
};

const TWO_BIT_PROBE: FormatProbeSpec = FormatProbeSpec {
    format: RegisterOrderedFormat::TwoBitGroup128,
    parameter_dtype: MlxDtype::Float16,
    column_multiplier: 5,
    bias: -2.0,
    one_offsets: &[0, 128],
};

struct RowBatchedMatmulProbe<'runtime> {
    runtime: &'runtime MlxRuntime,
}

impl CustomMetalKernelProbe for RowBatchedMatmulProbe<'_> {
    fn family(&self) -> CustomMetalKernelFamily {
        ROW_BATCHED_MATMUL
    }

    fn probe(&self) -> Result<(), KernelCapabilityError> {
        let kernels = RowBatchedMatmulKernels::declare().map_err(|error| {
            KernelCapabilityError::Compilation {
                description: error.to_string(),
            }
        })?;
        for spec in [&FOUR_BIT_PROBE, &TWO_BIT_PROBE] {
            let probe_outputs =
                run_format_probe_projection(self.runtime, &kernels, spec).map_err(|error| {
                    KernelCapabilityError::Execution {
                        description: error.to_string(),
                    }
                })?;
            let expected = expected_format_probe_outputs(spec);
            validate_probe_outputs(&probe_outputs.decode, &expected)?;
            validate_probe_outputs(&probe_outputs.prefill, &expected)?;
            validate_probe_outputs(&probe_outputs.single_row, &expected[..PROBE_OUTPUT_WIDTH])?;
        }
        Ok(())
    }
}

fn format_probe_code(spec: &FormatProbeSpec, column: usize, input_index: usize) -> u32 {
    let modulus = 1usize << spec.format.bits();
    ((column * spec.column_multiplier + input_index * 3) % modulus) as u32
}

fn expected_format_probe_outputs(spec: &FormatProbeSpec) -> Vec<f32> {
    let mut expected = Vec::with_capacity(PROBE_ROW_COUNT * PROBE_OUTPUT_WIDTH);
    for row in 0..PROBE_ROW_COUNT {
        for column in 0..PROBE_OUTPUT_WIDTH {
            let mut output = 0.0;
            for &offset in spec.one_offsets {
                output += format_probe_code(spec, column, offset + row) as f32 + spec.bias;
            }
            expected.push(output);
        }
    }
    expected
}

fn build_probe_packed_weight(
    runtime: &MlxRuntime,
    spec: &FormatProbeSpec,
) -> Result<MlxArray, MlxRuntimeError> {
    let values_per_word = spec.format.values_per_word() as usize;
    let bits = spec.format.bits() as usize;
    let words_per_row = PROBE_INPUT_WIDTH / values_per_word;
    let mut packed_words = Vec::with_capacity(PROBE_OUTPUT_WIDTH * words_per_row);
    for column in 0..PROBE_OUTPUT_WIDTH {
        for word_index in 0..words_per_row {
            let mut word = 0_u32;
            for code_slot in 0..values_per_word {
                let code =
                    format_probe_code(spec, column, word_index * values_per_word + code_slot);
                word |= code << (bits * code_slot);
            }
            packed_words.push(word);
        }
    }
    Ok(runtime.array_from_u32(
        &packed_words,
        &[PROBE_OUTPUT_WIDTH as i32, words_per_row as i32],
    )?)
}

fn build_probe_rows(
    runtime: &MlxRuntime,
    spec: &FormatProbeSpec,
) -> Result<MlxArray, MlxRuntimeError> {
    let mut row_values = vec![0.0_f32; PROBE_ROW_COUNT * PROBE_INPUT_WIDTH];
    for row in 0..PROBE_ROW_COUNT {
        for &offset in spec.one_offsets {
            row_values[row * PROBE_INPUT_WIDTH + offset + row] = 1.0;
        }
    }
    let rows_f32 = runtime.array_from_f32(
        &row_values,
        &[PROBE_ROW_COUNT as i32, PROBE_INPUT_WIDTH as i32],
    )?;
    Ok(runtime.astype(&rows_f32, spec.parameter_dtype)?)
}

struct FormatProbeOutputs {
    decode: Vec<f32>,
    prefill: Vec<f32>,
    single_row: Vec<f32>,
}

fn run_format_probe_projection(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    spec: &FormatProbeSpec,
) -> Result<FormatProbeOutputs, MlxRuntimeError> {
    let converted = build_converted_probe_weight(runtime, kernels, spec)?;
    let rows = build_probe_rows(runtime, spec)?;
    let projected =
        register_ordered_matmul(runtime, kernels, &rows, &converted).map_err(probe_failure)?;
    let prefill_projected = register_ordered_prefill_matmul(runtime, kernels, &rows, &converted)
        .map_err(probe_failure)?;
    let single_row_projected =
        run_single_row_format_probe(runtime, kernels, &rows, &converted, spec.format)?;
    Ok(FormatProbeOutputs {
        decode: read_probe_f32_values(runtime, &projected)?,
        prefill: read_probe_f32_values(runtime, &prefill_projected)?,
        single_row: read_probe_f32_values(runtime, &single_row_projected)?,
    })
}

fn build_converted_probe_weight(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    spec: &FormatProbeSpec,
) -> Result<RegisterOrderedWeight, MlxRuntimeError> {
    let packed_weight = build_probe_packed_weight(runtime, spec)?;
    let group_count = PROBE_INPUT_WIDTH / spec.format.group_size() as usize;
    let scale_shape = [PROBE_OUTPUT_WIDTH as i32, group_count as i32];
    let scales = dtype_filled(runtime, 1.0, &scale_shape, spec.parameter_dtype)?;
    let biases = dtype_filled(runtime, spec.bias, &scale_shape, spec.parameter_dtype)?;
    RegisterOrderedWeight::convert_with_format(
        runtime,
        kernels,
        &packed_weight,
        &scales,
        &biases,
        spec.format,
    )
    .map_err(probe_failure)
}

fn run_single_row_format_probe(
    runtime: &MlxRuntime,
    kernels: &RowBatchedMatmulKernels,
    rows: &MlxArray,
    converted: &RegisterOrderedWeight,
    format: RegisterOrderedFormat,
) -> Result<MlxArray, MlxRuntimeError> {
    let first_row = runtime.slice(rows, &[0, 0], &[1, PROBE_INPUT_WIDTH as i32], &[1, 1])?;
    let prepared_first_row =
        ProjectionInput::prepare_for_format(runtime, kernels, &first_row, format)
            .map_err(probe_failure)?;
    register_ordered_projection(runtime, kernels, &prepared_first_row, converted)
        .map_err(probe_failure)
}

fn read_probe_f32_values(
    runtime: &MlxRuntime,
    output: &MlxArray,
) -> Result<Vec<f32>, MlxRuntimeError> {
    Ok(runtime.array_to_vec_f32(&runtime.astype(output, MlxDtype::Float32)?)?)
}

fn dtype_filled(
    runtime: &MlxRuntime,
    value: f32,
    shape: &[i32],
    target_dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let element_count: i32 = shape.iter().product();
    let values = vec![value; element_count as usize];
    Ok(runtime.astype(&runtime.array_from_f32(&values, shape)?, target_dtype)?)
}

fn probe_failure(
    projection_error: model_primitives::row_batched_matmul::RowBatchedProjectionError,
) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "run the register-ordered matmul probe",
        description: projection_error.to_string(),
    }
}
