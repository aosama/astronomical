//! Fused circular ring-buffer `8:1` GQA sliding-window Flash Metal kernels
//! (`H_q / H_kv = 8`, `D = 256`, `#3576`) for DFlash2 speculative drafters.

use std::sync::atomic::{AtomicU64, Ordering};

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::{dtype as template_dtype, integer as template_integer};
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_DRAFTER_RING_GQA_MERGE, ASTRO_PRIMITIVE_DRAFTER_RING_GQA_PARTIALS,
};

pub const DRAFTER_RING_GQA_RATIO: i32 = 8;
pub const DRAFTER_RING_GQA_HEAD_DIMENSION: i32 = 256;
const DRAFTER_RING_GQA_KV_SPLITS: i32 = 8;
const SIMD_THREADS: i32 = 32;

/// Zero-wait atomic telemetry snapshot for [`DrafterRingGqaKernels`] (#3592).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DrafterRingGqaTelemetrySnapshot {
    pub attempted_calls: u64,
    pub served_calls: u64,
    pub shape_or_dtype_fallbacks: u64,
}

/// Compiled Metal kernel pair for DFlash2 circular ring-buffer `8:1` GQA attention.
pub struct DrafterRingGqaKernels {
    partials_kernel: MlxMetalKernel,
    merge_kernel: MlxMetalKernel,
    attempted_calls: AtomicU64,
    served_calls: AtomicU64,
    shape_or_dtype_fallbacks: AtomicU64,
}

impl std::fmt::Debug for DrafterRingGqaKernels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("DrafterRingGqaKernels")
    }
}

impl DrafterRingGqaKernels {
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            partials_kernel: declare_metal_kernel(&ASTRO_PRIMITIVE_DRAFTER_RING_GQA_PARTIALS, &[])?,
            merge_kernel: declare_metal_kernel(&ASTRO_PRIMITIVE_DRAFTER_RING_GQA_MERGE, &[])?,
            attempted_calls: AtomicU64::new(0),
            served_calls: AtomicU64::new(0),
            shape_or_dtype_fallbacks: AtomicU64::new(0),
        })
    }

    #[must_use]
    pub fn telemetry_snapshot(&self) -> DrafterRingGqaTelemetrySnapshot {
        DrafterRingGqaTelemetrySnapshot {
            attempted_calls: self.attempted_calls.load(Ordering::Relaxed),
            served_calls: self.served_calls.load(Ordering::Relaxed),
            shape_or_dtype_fallbacks: self.shape_or_dtype_fallbacks.load(Ordering::Relaxed),
        }
    }

    pub fn reset_telemetry(&self) {
        self.attempted_calls.store(0, Ordering::Relaxed);
        self.served_calls.store(0, Ordering::Relaxed);
        self.shape_or_dtype_fallbacks.store(0, Ordering::Relaxed);
    }
}

/// Validated inputs for one circular ring-buffer `8:1` GQA drafter attention launch.
pub struct DrafterRingGqaInputs<'inputs> {
    /// `[1, H_q, Q, 256]` rotated draft-block queries (`bf16` or `fp16`).
    pub block_queries: &'inputs MlxArray,
    /// `[1, H_kv, cap, 256]` fixed-capacity circular context key buffer.
    pub ring_keys: &'inputs MlxArray,
    /// `[1, H_kv, cap, 256]` fixed-capacity circular context value buffer.
    pub ring_values: &'inputs MlxArray,
    /// `[1, H_kv, block_row_offset + Q, 256]` combined or standalone block keys.
    pub block_keys: &'inputs MlxArray,
    /// `[1, H_kv, block_row_offset + Q, 256]` combined or standalone block values.
    pub block_values: &'inputs MlxArray,
    pub filled_count: i32,
    pub write_cursor: i32,
    pub block_row_offset: i32,
    pub block_is_causal: bool,
    pub trained_block_row_count: i32,
    pub logit_scale: f32,
}

struct ValidatedRingGqaShape {
    query_heads: i32,
    kv_heads: i32,
    query_rows: i32,
    dtype: MlxDtype,
}

/// True when `inputs` match the proven `8:1` GQA `D = 256` `bf16`/`fp16` contract.
#[must_use]
pub fn drafter_ring_gqa_accepts(inputs: &DrafterRingGqaInputs<'_>) -> bool {
    validate_ring_gqa_inputs(inputs).is_some()
}

/// Executes split-KV circular ring-buffer `8:1` GQA Flash attention, returning
/// `[1, H_q, Q, 256]` in `block_queries.dtype()` with zero mask buffer traffic.
pub fn drafter_ring_gqa(
    runtime: &MlxRuntime,
    kernels: &DrafterRingGqaKernels,
    inputs: &DrafterRingGqaInputs<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    kernels.attempted_calls.fetch_add(1, Ordering::Relaxed);
    let Some(shape) = validate_ring_gqa_inputs(inputs) else {
        kernels
            .shape_or_dtype_fallbacks
            .fetch_add(1, Ordering::Relaxed);
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "run drafter circular ring-buffer 8:1 GQA Flash kernel",
            description: "inputs fall outside the 8:1 GQA head_dim=256 bf16/fp16 contract"
                .to_owned(),
        });
    };
    let [out_partials, max_partials, sum_partials] =
        launch_ring_gqa_partials(runtime, kernels, inputs, &shape)?;
    let merged = launch_ring_gqa_merge(
        runtime,
        kernels,
        &out_partials,
        &max_partials,
        &sum_partials,
        &shape,
    )?;
    kernels.served_calls.fetch_add(1, Ordering::Relaxed);
    Ok(merged)
}

fn launch_ring_gqa_partials(
    runtime: &MlxRuntime,
    kernels: &DrafterRingGqaKernels,
    inputs: &DrafterRingGqaInputs<'_>,
    shape: &ValidatedRingGqaShape,
) -> Result<[MlxArray; 3], MlxRuntimeError> {
    let meta = runtime.array_from_i32(
        &[
            inputs.filled_count,
            inputs.write_cursor,
            inputs.block_row_offset,
            i32::from(inputs.block_is_causal),
            inputs.trained_block_row_count,
        ],
        &[5],
    )?;
    let scale_scalar = runtime.array_from_f32(&[inputs.logit_scale], &[])?;
    let templates = [
        template_dtype("InT", shape.dtype),
        template_integer("SPLITS", DRAFTER_RING_GQA_KV_SPLITS),
    ];
    let outputs = runtime.apply_metal_kernel(
        &kernels.partials_kernel,
        &[
            inputs.block_queries,
            inputs.ring_keys,
            inputs.ring_values,
            inputs.block_keys,
            inputs.block_values,
            &meta,
            &scale_scalar,
        ],
        &[
            MlxMetalKernelOutput::new(
                vec![
                    DRAFTER_RING_GQA_KV_SPLITS,
                    shape.query_heads,
                    shape.query_rows,
                    DRAFTER_RING_GQA_HEAD_DIMENSION,
                ],
                MlxDtype::Float32,
            ),
            MlxMetalKernelOutput::new(
                vec![
                    DRAFTER_RING_GQA_KV_SPLITS,
                    shape.query_heads,
                    shape.query_rows,
                ],
                MlxDtype::Float32,
            ),
            MlxMetalKernelOutput::new(
                vec![
                    DRAFTER_RING_GQA_KV_SPLITS,
                    shape.query_heads,
                    shape.query_rows,
                ],
                MlxDtype::Float32,
            ),
        ],
        [
            DRAFTER_RING_GQA_KV_SPLITS * SIMD_THREADS,
            shape.kv_heads,
            shape.query_rows * 2,
        ],
        [SIMD_THREADS, 1, 1],
        &templates,
    )?;
    outputs
        .try_into()
        .map_err(|_| MlxRuntimeError::RuntimeOperation {
            operation: "launch drafter_ring_gqa_partials",
            description: "partials kernel did not return 3 outputs".to_owned(),
        })
}

fn launch_ring_gqa_merge(
    runtime: &MlxRuntime,
    kernels: &DrafterRingGqaKernels,
    out_partials: &MlxArray,
    max_partials: &MlxArray,
    sum_partials: &MlxArray,
    shape: &ValidatedRingGqaShape,
) -> Result<MlxArray, MlxRuntimeError> {
    let templates = [
        template_dtype("InT", shape.dtype),
        template_integer("SPLITS", DRAFTER_RING_GQA_KV_SPLITS),
    ];
    let mut outputs = runtime.apply_metal_kernel(
        &kernels.merge_kernel,
        &[out_partials, max_partials, sum_partials],
        &[MlxMetalKernelOutput::new(
            vec![
                1,
                shape.query_heads,
                shape.query_rows,
                DRAFTER_RING_GQA_HEAD_DIMENSION,
            ],
            shape.dtype,
        )],
        [shape.query_heads * SIMD_THREADS, shape.query_rows, 1],
        [SIMD_THREADS, 1, 1],
        &templates,
    )?;
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "launch drafter_ring_gqa_merge",
            description: "merge kernel returned no output".to_owned(),
        })
}

fn validate_ring_gqa_inputs(inputs: &DrafterRingGqaInputs<'_>) -> Option<ValidatedRingGqaShape> {
    let dtype = validated_ring_gqa_dtype(inputs)?;
    let (query_heads, query_rows, kv_heads, capacity) = validated_ring_gqa_ranks(inputs)?;
    let dimensions_valid = ring_gqa_head_dimensions_match(inputs, query_heads, kv_heads)
        && ring_gqa_cursors_match(inputs, query_rows, capacity);
    dimensions_valid.then_some(ValidatedRingGqaShape {
        query_heads,
        kv_heads,
        query_rows,
        dtype,
    })
}

fn validated_ring_gqa_dtype(inputs: &DrafterRingGqaInputs<'_>) -> Option<MlxDtype> {
    let dtype = inputs.block_queries.dtype();
    let dtypes_match = matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16)
        && inputs.ring_keys.dtype() == dtype
        && inputs.ring_values.dtype() == dtype
        && inputs.block_keys.dtype() == dtype
        && inputs.block_values.dtype() == dtype;
    dtypes_match.then_some(dtype)
}

fn validated_ring_gqa_ranks(inputs: &DrafterRingGqaInputs<'_>) -> Option<(i32, i32, i32, i32)> {
    let q_shape = inputs.block_queries.shape();
    let rk_shape = inputs.ring_keys.shape();
    let bk_shape = inputs.block_keys.shape();
    let ranks_match = q_shape.len() == 4
        && rk_shape.len() == 4
        && bk_shape.len() == 4
        && inputs.ring_values.shape() == rk_shape
        && inputs.block_values.shape() == bk_shape
        && q_shape[0] == 1
        && rk_shape[0] == 1
        && bk_shape[0] == 1;
    ranks_match.then_some((q_shape[1], q_shape[2], rk_shape[1], rk_shape[2]))
}

fn ring_gqa_head_dimensions_match(
    inputs: &DrafterRingGqaInputs<'_>,
    query_heads: i32,
    kv_heads: i32,
) -> bool {
    let q_dim = inputs.block_queries.shape()[3];
    let rk_dim = inputs.ring_keys.shape()[3];
    let bk_shape = inputs.block_keys.shape();
    kv_heads > 0
        && query_heads == kv_heads * DRAFTER_RING_GQA_RATIO
        && q_dim == DRAFTER_RING_GQA_HEAD_DIMENSION
        && rk_dim == DRAFTER_RING_GQA_HEAD_DIMENSION
        && bk_shape[1] == kv_heads
        && bk_shape[3] == DRAFTER_RING_GQA_HEAD_DIMENSION
}

fn ring_gqa_cursors_match(
    inputs: &DrafterRingGqaInputs<'_>,
    query_rows: i32,
    capacity: i32,
) -> bool {
    query_rows > 0
        && capacity > 0
        && (0..=capacity).contains(&inputs.filled_count)
        && (0..capacity).contains(&inputs.write_cursor)
        && inputs.block_row_offset >= 0
        && inputs.block_keys.shape()[2] >= inputs.block_row_offset + query_rows
        && inputs.trained_block_row_count > 0
}
