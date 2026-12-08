//! Rust launcher for `astro_primitive_shared_kv_sparse_sdpa_paged.metal` and
//! `astro_primitive_shared_kv_sparse_sdpa_reduce.metal`.

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::{dtype as template_dtype, integer as template_integer};
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_SHARED_KV_SPARSE_SDPA_PAGED, ASTRO_PRIMITIVE_SHARED_KV_SPARSE_SDPA_REDUCE,
};

use super::validation::{
    SIMD_WIDTH, SingleOutputKernelLaunch, invoke_single_output_metal_kernel,
    sparse_attention_geometry_error, validate_supported_activation_dtype,
};

const OPERATION: &str = "paged shared-KV MQA sparse SDPA";

/// Inactive-slot sentinel inside `kept_physical_slots`, matching Design 2's
/// `astro_family_qwen35_sparse_block_sdpa_paged` convention.
pub const SHARED_KV_SKIP_PHYSICAL_SLOT: u32 = u32::MAX;

/// Declared Metal kernel pair (split-K partials + reduction) for paged
/// shared-KV MQA sparse SDPA.
pub struct SharedKvSparseSdpaKernels {
    paged_partials: MlxMetalKernel,
    split_k_reduce: MlxMetalKernel,
}

impl SharedKvSparseSdpaKernels {
    /// Declares both reusable Metal kernels once per engine/session.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            paged_partials: declare_metal_kernel(
                &ASTRO_PRIMITIVE_SHARED_KV_SPARSE_SDPA_PAGED,
                &[],
            )?,
            split_k_reduce: declare_metal_kernel(
                &ASTRO_PRIMITIVE_SHARED_KV_SPARSE_SDPA_REDUCE,
                &[],
            )?,
        })
    }
}

/// Borrowed tensor inputs and RoPE-split geometry for one paged shared-KV MQA
/// sparse attention launch.
pub struct SharedKvSparseSdpaInputs<'a> {
    /// Query tensor shaped `[1, query_heads, query_count, total_dim]`.
    pub queries: &'a MlxArray,
    /// Physical pool slab shaped `[pool_slots, tokens_per_block, total_dim]`.
    pub shared_kv_pool: &'a MlxArray,
    /// Unfinished tail slab shaped `[1, tail_capacity, total_dim]`.
    pub tail_shared_kv_slab: &'a MlxArray,
    /// Selected physical slot IDs shaped `[1, query_count, kept_block_count]` (`UInt32`).
    pub kept_physical_slots: &'a MlxArray,
    /// Visible tail token count per query row shaped `[query_count]` (`Int32`).
    pub tail_counts: &'a MlxArray,
    /// Start token offset into `tail_shared_kv_slab` per query row shaped `[query_count]` (`Int32`).
    pub tail_offsets: &'a MlxArray,
    /// Number of leading RoPE-rotated key coordinates; `[rope_dim..total_dim]` is reused as V.
    pub rope_dim: i32,
    /// Attention scale (typically `1.0 / sqrt(total_dim)`).
    pub attention_scale: f32,
}

/// Evaluates paged shared-KV MQA sparse SDPA directly over a single
/// `[pool_slots, tokens_per_block, total_dim]` payload slab without duplicating V.
///
/// Output shape is `[1, query_heads, query_count, total_dim - rope_dim]`.
pub fn shared_kv_sparse_sdpa_paged(
    runtime: &MlxRuntime,
    kernels: &SharedKvSparseSdpaKernels,
    inputs: &SharedKvSparseSdpaInputs<'_>,
) -> Result<MlxArray, MlxRuntimeError> {
    let geometry = validate_inputs(inputs)?;
    let output_shape = [
        1,
        geometry.query_heads,
        geometry.query_count,
        geometry.value_dim,
    ];
    if geometry.query_count == 0 {
        return Ok(runtime.zeros(&output_shape, geometry.dtype)?);
    }

    let sentinel_slots_storage;
    let kept_slots_arg = if geometry.kept_block_count == 0 {
        let sentinel = vec![SHARED_KV_SKIP_PHYSICAL_SLOT; geometry.query_count as usize];
        sentinel_slots_storage =
            runtime.array_from_u32(&sentinel, &[1, geometry.query_count, 1])?;
        &sentinel_slots_storage
    } else {
        inputs.kept_physical_slots
    };

    let split_k = select_split_k(geometry.kept_block_count);
    let partials = launch_split_k_partials(
        runtime,
        &kernels.paged_partials,
        inputs,
        kept_slots_arg,
        &geometry,
        split_k,
    )?;
    launch_split_k_reduce(
        runtime,
        &kernels.split_k_reduce,
        &partials,
        &geometry,
        split_k,
        output_shape,
    )
}

fn launch_split_k_partials(
    runtime: &MlxRuntime,
    partials_kernel: &MlxMetalKernel,
    inputs: &SharedKvSparseSdpaInputs<'_>,
    kept_slots_arg: &MlxArray,
    geometry: &SharedKvSdpaGeometry,
    split_k: i32,
) -> Result<[MlxArray; 3], MlxRuntimeError> {
    let scale_scalar = runtime.array_from_f32(&[inputs.attention_scale], &[])?;
    let tg_heads = select_threadgroup_heads(geometry.query_heads);
    let head_groups = (geometry.query_heads + tg_heads - 1) / tg_heads;
    let grid = [
        SIMD_WIDTH * split_k,
        head_groups * tg_heads,
        geometry.query_count,
    ];
    let threadgroup = [SIMD_WIDTH, tg_heads, 1];
    let partial_out_shape = vec![
        1,
        geometry.query_count,
        geometry.query_heads,
        split_k,
        geometry.value_dim,
    ];
    let partial_stat_shape = vec![1, geometry.query_count, geometry.query_heads, split_k];
    let outputs = [
        MlxMetalKernelOutput::new(partial_out_shape, MlxDtype::Float32),
        MlxMetalKernelOutput::new(partial_stat_shape.clone(), MlxDtype::Float32),
        MlxMetalKernelOutput::new(partial_stat_shape, MlxDtype::Float32),
    ];
    let template = [
        template_dtype("T", geometry.dtype),
        template_integer("TOTAL_DIM", geometry.total_dim),
        template_integer("ROPE_DIM", inputs.rope_dim),
        template_integer("COMPRESS", geometry.tokens_per_block),
        template_integer("TG_HEADS", tg_heads),
        template_integer("SPLIT_K", split_k),
    ];
    let mut kernel_outputs = runtime.apply_metal_kernel(
        partials_kernel,
        &[
            inputs.queries,
            inputs.shared_kv_pool,
            inputs.tail_shared_kv_slab,
            kept_slots_arg,
            inputs.tail_counts,
            inputs.tail_offsets,
            &scale_scalar,
        ],
        &outputs,
        grid,
        threadgroup,
        &template,
    )?;
    if kernel_outputs.len() != 3 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "shared-KV sparse SDPA partials kernel did not return 3 tensors",
        ));
    }
    let partial_l = kernel_outputs.pop().expect("len checked");
    let partial_m = kernel_outputs.pop().expect("len checked");
    let partial_out = kernel_outputs.pop().expect("len checked");
    Ok([partial_out, partial_m, partial_l])
}

fn launch_split_k_reduce(
    runtime: &MlxRuntime,
    reduce_kernel: &MlxMetalKernel,
    partials: &[MlxArray; 3],
    geometry: &SharedKvSdpaGeometry,
    split_k: i32,
    output_shape: [i32; 4],
) -> Result<MlxArray, MlxRuntimeError> {
    let template = [
        template_dtype("T", geometry.dtype),
        template_integer("VALUE_DIM", geometry.value_dim),
        template_integer("SPLIT_K", split_k),
    ];
    invoke_single_output_metal_kernel(
        runtime,
        SingleOutputKernelLaunch {
            kernel: reduce_kernel,
            inputs: &[&partials[0], &partials[1], &partials[2]],
            output_shape: output_shape.to_vec(),
            output_dtype: geometry.dtype,
            grid: [SIMD_WIDTH, geometry.query_heads, geometry.query_count],
            threadgroup: [SIMD_WIDTH, 1, 1],
            template: &template,
            operation: OPERATION,
        },
    )
}

struct SharedKvSdpaGeometry {
    query_heads: i32,
    query_count: i32,
    total_dim: i32,
    value_dim: i32,
    tokens_per_block: i32,
    kept_block_count: i32,
    dtype: MlxDtype,
}

fn validate_inputs(
    inputs: &SharedKvSparseSdpaInputs<'_>,
) -> Result<SharedKvSdpaGeometry, MlxRuntimeError> {
    let q_shape = inputs.queries.shape();
    let pool_shape = inputs.shared_kv_pool.shape();
    let tail_shape = inputs.tail_shared_kv_slab.shape();
    if q_shape.len() != 4 || q_shape[0] != 1 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "queries must have shape [1, query_heads, query_count, total_dim]",
        ));
    }
    if pool_shape.len() != 3 || tail_shape.len() != 3 || tail_shape[0] != 1 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "shared_kv_pool must be [pool_slots, tokens_per_block, total_dim] and tail_shared_kv_slab must be [1, tail_cap, total_dim]",
        ));
    }
    let query_heads = q_shape[1];
    let query_count = q_shape[2];
    let total_dim = q_shape[3];
    let tokens_per_block = pool_shape[1];
    let dtype = inputs.queries.dtype();
    validate_dimensions_and_dtypes(inputs, query_heads, total_dim, tokens_per_block, dtype)?;
    let kept_block_count = validate_index_tensors(inputs, query_count)?;

    Ok(SharedKvSdpaGeometry {
        query_heads,
        query_count,
        total_dim,
        value_dim: total_dim - inputs.rope_dim,
        tokens_per_block,
        kept_block_count,
        dtype,
    })
}

fn validate_dimensions_and_dtypes(
    inputs: &SharedKvSparseSdpaInputs<'_>,
    query_heads: i32,
    total_dim: i32,
    tokens_per_block: i32,
    dtype: MlxDtype,
) -> Result<(), MlxRuntimeError> {
    if query_heads <= 0 || total_dim <= 0 || total_dim % SIMD_WIDTH != 0 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "query_heads must be positive and total_dim must be a positive multiple of 32",
        ));
    }
    if inputs.rope_dim <= 0 || inputs.rope_dim >= total_dim || inputs.rope_dim % SIMD_WIDTH != 0 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "rope_dim must be in (0, total_dim) and a multiple of 32",
        ));
    }
    if tokens_per_block <= 0
        || inputs.shared_kv_pool.shape()[2] != total_dim
        || inputs.tail_shared_kv_slab.shape()[2] != total_dim
    {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "shared KV pool and tail slab trailing dimensions must match total_dim with positive tokens_per_block",
        ));
    }
    validate_supported_activation_dtype(
        dtype,
        OPERATION,
        "queries dtype must be BFloat16, Float16, or Float32",
    )?;
    if inputs.shared_kv_pool.dtype() != dtype || inputs.tail_shared_kv_slab.dtype() != dtype {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "shared_kv_pool and tail_shared_kv_slab dtypes must match queries dtype",
        ));
    }
    Ok(())
}

fn validate_index_tensors(
    inputs: &SharedKvSparseSdpaInputs<'_>,
    query_count: i32,
) -> Result<i32, MlxRuntimeError> {
    let kept_shape = inputs.kept_physical_slots.shape();
    if kept_shape.len() != 3 || kept_shape[0] != 1 || kept_shape[1] != query_count {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "kept_physical_slots must have shape [1, query_count, kept_block_count]",
        ));
    }
    if inputs.kept_physical_slots.dtype() != MlxDtype::UInt32 {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "kept_physical_slots must have dtype UInt32",
        ));
    }
    let counts_shape = inputs.tail_counts.shape();
    let offsets_shape = inputs.tail_offsets.shape();
    if counts_shape != [query_count]
        || offsets_shape != [query_count]
        || inputs.tail_counts.dtype() != MlxDtype::Int32
        || inputs.tail_offsets.dtype() != MlxDtype::Int32
    {
        return Err(sparse_attention_geometry_error(
            OPERATION,
            "tail_counts and tail_offsets must be Int32 tensors shaped [query_count]",
        ));
    }
    Ok(kept_shape[2])
}

const fn select_threadgroup_heads(query_heads: i32) -> i32 {
    if query_heads >= 8 {
        8
    } else if query_heads >= 4 {
        4
    } else if query_heads >= 2 {
        2
    } else {
        1
    }
}

const fn select_split_k(kept_block_count: i32) -> i32 {
    if kept_block_count >= 32 {
        16
    } else if kept_block_count >= 4 {
        4
    } else {
        1
    }
}
