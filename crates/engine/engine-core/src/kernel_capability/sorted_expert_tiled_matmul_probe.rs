//! Bounded capability probe for the tiled sorted-expert kernels: gate, up
//! and their SwiGLU in one kernel from the token rows, and the tiled down
//! projection.
//!
//! Like the sorted-expert matmul, they need the M5 GPU's matrix units and
//! MLX compiles them only when they first run, so only an evaluation proves
//! a chip can use them. The probe runs a small routed layer both ways, the
//! tiled kernels and MLX's own route (its sorted `gather_qmm` for gate and
//! up on the sorted copy of the rows, its compiled SwiGLU, its sorted
//! `gather_qmm` for down), and asks for the same values to the bit at both
//! the SwiGLU and the down output.
//!
//! Each weight width is its own family, proven on its own: a failure at one
//! width never takes away the kernels of another.

use mlx_bridge::{MlxArray, MlxCompiledSwiGlu, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::sorted_expert_matmul_probe::{
    exact_bits_verdict, float_values, probe_routing, probe_value,
};
use crate::kernel_capability_registry::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, KernelCapabilityError,
};
use model_primitives::sorted_expert_matmul::{
    ExpertStack, TiledExpertKernels, sorted_expert_swiglu_from_token_rows,
    tiled_sorted_expert_matmul,
};

/// Registry identifier of the tiled sorted-expert kernels on 2-bit stacks.
pub const SORTED_EXPERT_TILED_MATMUL_2BIT: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("sorted_expert_tiled_matmul_2bit");

/// Registry identifier of the tiled sorted-expert kernels on 4-bit stacks
/// (both `group_size = 64` and `group_size = 32`).
pub const SORTED_EXPERT_TILED_MATMUL: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("sorted_expert_tiled_matmul");

/// Registry identifier of the tiled sorted-expert kernels on 5-bit stacks
/// (and mixed 4-bit gate/up with 5-bit down stacks).
pub const SORTED_EXPERT_TILED_MATMUL_5BIT: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("sorted_expert_tiled_matmul_5bit");

/// Registry identifier of the tiled sorted-expert kernels on 6-bit stacks.
pub const SORTED_EXPERT_TILED_MATMUL_6BIT: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("sorted_expert_tiled_matmul_6bit");

/// Registry identifier of the tiled sorted-expert kernels on 8-bit stacks
/// (and mixed 4/8, 8/4 paired gate/up stacks).
pub const SORTED_EXPERT_TILED_MATMUL_8BIT: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("sorted_expert_tiled_matmul_8bit");

/// Each family with the weight width it proves.
pub const SORTED_EXPERT_TILED_MATMUL_FAMILIES: [(CustomMetalKernelFamily, i32); 5] = [
    (SORTED_EXPERT_TILED_MATMUL_2BIT, 2),
    (SORTED_EXPERT_TILED_MATMUL, 4),
    (SORTED_EXPERT_TILED_MATMUL_5BIT, 5),
    (SORTED_EXPERT_TILED_MATMUL_6BIT, 6),
    (SORTED_EXPERT_TILED_MATMUL_8BIT, 8),
];

pub fn capability_probes(runtime: &MlxRuntime) -> Vec<Box<dyn CustomMetalKernelProbe + '_>> {
    let mut probes: Vec<Box<dyn CustomMetalKernelProbe + '_>> = Vec::new();
    for (family, weight_bits) in SORTED_EXPERT_TILED_MATMUL_FAMILIES {
        probes.push(Box::new(SortedExpertTiledMatmulProbe {
            runtime,
            family,
            weight_bits,
        }));
    }
    probes
}

const PROBE_EXPERT_COUNT: i32 = 4;
const PROBE_HIDDEN_WIDTH: i32 = 128;
const PROBE_EXPERT_WIDTH: i32 = 64;
const PROBE_TOKEN_COUNT: i32 = 24;
const PROBE_EXPERTS_A_TOKEN: i32 = 2;
const PROBE_DEFAULT_GROUP_SIZE: i32 = 64;
const PROBE_NARROW_GROUP_SIZE: i32 = 32;

struct SortedExpertTiledMatmulProbe<'runtime> {
    runtime: &'runtime MlxRuntime,
    family: CustomMetalKernelFamily,
    /// The packed weight width this probe's stacks are quantized to.
    weight_bits: i32,
}

impl CustomMetalKernelProbe for SortedExpertTiledMatmulProbe<'_> {
    fn family(&self) -> CustomMetalKernelFamily {
        self.family
    }

    fn probe(&self) -> Result<(), KernelCapabilityError> {
        let kernels = declare_probe_kernels(self.weight_bits)?;
        verify_probe_layer_exact(
            self.runtime,
            &kernels,
            (self.weight_bits, self.weight_bits, self.weight_bits),
            PROBE_DEFAULT_GROUP_SIZE,
        )?;
        verify_variant_probe_layers(self.runtime, &kernels, self.weight_bits)
    }
}

fn declare_probe_kernels(weight_bits: i32) -> Result<TiledExpertKernels, KernelCapabilityError> {
    let declared_widths: &[i32] = match weight_bits {
        5 => &[4, 5],
        8 => &[4, 8],
        _ => std::slice::from_ref(&weight_bits),
    };
    TiledExpertKernels::declare_for_weight_bits(declared_widths).map_err(|error| {
        KernelCapabilityError::Compilation {
            description: error.to_string(),
        }
    })
}

fn verify_probe_layer_exact(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    weight_bits: (i32, i32, i32),
    group_size: i32,
) -> Result<(), KernelCapabilityError> {
    let (kernel_values, mlx_values) = run_probe_layer(runtime, kernels, weight_bits, group_size)
        .map_err(|error| KernelCapabilityError::Execution {
            description: error.to_string(),
        })?;
    exact_bits_verdict(&kernel_values, &mlx_values)
}

fn verify_variant_probe_layers(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    weight_bits: i32,
) -> Result<(), KernelCapabilityError> {
    match weight_bits {
        4 => verify_probe_layer_exact(runtime, kernels, (4, 4, 4), PROBE_NARROW_GROUP_SIZE),
        5 => verify_probe_layer_exact(runtime, kernels, (4, 4, 5), PROBE_DEFAULT_GROUP_SIZE),
        8 => {
            for mixed_bits in [(4, 8, 8), (8, 4, 4)] {
                verify_probe_layer_exact(runtime, kernels, mixed_bits, PROBE_DEFAULT_GROUP_SIZE)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// A probe expert stack of fixed values, quantized by MLX to `weight_bits`
/// at `group_size`.
fn probe_expert_stack(
    runtime: &MlxRuntime,
    (output_width, input_width): (i32, i32),
    value_stride: usize,
    weight_bits: i32,
    group_size: i32,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let shape = [PROBE_EXPERT_COUNT, output_width, input_width];
    let value_count = shape.iter().product::<i32>() as usize;
    let weight_values: Vec<f32> = (0..value_count)
        .map(|index| probe_value(index, value_stride))
        .collect();
    let weights = runtime.astype(
        &runtime.array_from_f32(&weight_values, &shape)?,
        MlxDtype::BFloat16,
    )?;
    Ok(runtime.quantize_affine(&weights, group_size, weight_bits)?)
}

fn stack_of(experts: &(MlxArray, MlxArray, MlxArray)) -> ExpertStack<'_> {
    ExpertStack {
        packed_weight: &experts.0,
        scales: &experts.1,
        biases: &experts.2,
    }
}

fn mlx_sorted_projection(
    runtime: &MlxRuntime,
    rows: &MlxArray,
    experts: &(MlxArray, MlxArray, MlxArray),
    (sorted_experts, weight_bits, group_size): (&MlxArray, i32, i32),
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.gather_quantized_matmul_affine(
        rows,
        &experts.0,
        &experts.1,
        &experts.2,
        None,
        Some(sorted_experts),
        true,
        group_size,
        weight_bits,
        true,
    )?)
}

fn kernel_failure(projection_error: impl std::fmt::Display) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "run the tiled sorted-expert probe",
        description: projection_error.to_string(),
    }
}

/// The probe layer's inputs: gate, up and down stacks, token rows and the
/// sorted routing (order, tokens, experts).
struct ProbeLayer {
    gate_bits: i32,
    up_bits: i32,
    down_bits: i32,
    group_size: i32,
    gate: (MlxArray, MlxArray, MlxArray),
    up: (MlxArray, MlxArray, MlxArray),
    down: (MlxArray, MlxArray, MlxArray),
    token_rows: MlxArray,
    routing: (MlxArray, MlxArray, MlxArray),
}

fn probe_layer(
    runtime: &MlxRuntime,
    (gate_bits, up_bits, down_bits): (i32, i32, i32),
    group_size: i32,
) -> Result<ProbeLayer, MlxRuntimeError> {
    let token_values: Vec<f32> = (0..(PROBE_TOKEN_COUNT * PROBE_HIDDEN_WIDTH) as usize)
        .map(|index| probe_value(index, 11))
        .collect();
    let token_rows = runtime.astype(
        &runtime.array_from_f32(&token_values, &[PROBE_TOKEN_COUNT, 1, PROBE_HIDDEN_WIDTH])?,
        MlxDtype::BFloat16,
    )?;
    Ok(ProbeLayer {
        gate_bits,
        up_bits,
        down_bits,
        group_size,
        gate: probe_expert_stack(
            runtime,
            (PROBE_EXPERT_WIDTH, PROBE_HIDDEN_WIDTH),
            7,
            gate_bits,
            group_size,
        )?,
        up: probe_expert_stack(
            runtime,
            (PROBE_EXPERT_WIDTH, PROBE_HIDDEN_WIDTH),
            5,
            up_bits,
            group_size,
        )?,
        down: probe_expert_stack(
            runtime,
            (PROBE_HIDDEN_WIDTH, PROBE_EXPERT_WIDTH),
            3,
            down_bits,
            group_size,
        )?,
        token_rows,
        routing: probe_routing(runtime)?,
    })
}

/// The SwiGLU outputs followed by the down outputs, as float32.
fn layer_values(
    runtime: &MlxRuntime,
    activated: &MlxArray,
    down_outputs: &MlxArray,
) -> Result<Vec<f32>, MlxRuntimeError> {
    let mut values = float_values(runtime, activated)?;
    values.extend(float_values(runtime, down_outputs)?);
    Ok(values)
}

fn kernel_layer_values(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    layer: &ProbeLayer,
) -> Result<Vec<f32>, MlxRuntimeError> {
    let (sorted_order, _, sorted_experts) = &layer.routing;
    let activated = sorted_expert_swiglu_from_token_rows(
        runtime,
        kernels,
        (&layer.token_rows, sorted_order, sorted_experts),
        PROBE_EXPERTS_A_TOKEN,
        (&stack_of(&layer.gate), &stack_of(&layer.up)),
    )
    .map_err(kernel_failure)?;
    let down_outputs = tiled_sorted_expert_matmul(
        runtime,
        kernels,
        &activated,
        &stack_of(&layer.down),
        sorted_experts,
    )
    .map_err(kernel_failure)?;
    layer_values(runtime, &activated, &down_outputs)
}

fn mlx_layer_values(runtime: &MlxRuntime, layer: &ProbeLayer) -> Result<Vec<f32>, MlxRuntimeError> {
    let (_, sorted_tokens, sorted_experts) = &layer.routing;
    let sorted_rows = runtime.take_axis(&layer.token_rows, sorted_tokens, 0)?;
    let compiled_swiglu = MlxCompiledSwiGlu::new()?;
    let activated = runtime.apply_compiled_swiglu(
        &compiled_swiglu,
        &mlx_sorted_projection(
            runtime,
            &sorted_rows,
            &layer.gate,
            (sorted_experts, layer.gate_bits, layer.group_size),
        )?,
        &mlx_sorted_projection(
            runtime,
            &sorted_rows,
            &layer.up,
            (sorted_experts, layer.up_bits, layer.group_size),
        )?,
    )?;
    let down_outputs = mlx_sorted_projection(
        runtime,
        &activated,
        &layer.down,
        (sorted_experts, layer.down_bits, layer.group_size),
    )?;
    layer_values(runtime, &activated, &down_outputs)
}

/// (kernel values, MLX values) for the probe layer at `(gate_bits, up_bits, down_bits)`
/// and `group_size`.
fn run_probe_layer(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    weight_bits: (i32, i32, i32),
    group_size: i32,
) -> Result<(Vec<f32>, Vec<f32>), MlxRuntimeError> {
    let layer = probe_layer(runtime, weight_bits, group_size)?;
    Ok((
        kernel_layer_values(runtime, kernels, &layer)?,
        mlx_layer_values(runtime, &layer)?,
    ))
}

#[cfg(test)]
#[path = "sorted_expert_tiled_matmul_probe_tests.rs"]
mod sorted_expert_tiled_matmul_probe_tests;
