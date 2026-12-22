//! Register-dequantized quantized block-indexed sparse GQA SDPA (contiguous
//! and paged) for Qwen 4 / Flash-Next (issue #3176).
//!
//! Shares the Launch 2 dynamic-chunk online-softmax reduction (and optional
//! fused inverse `FWHT-D`) with [`QuantizedKvAttentionKernels`].

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template as kernel_template;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PAGED_QUANTIZED,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_QUANTIZED,
};
use qwen_model_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels;

const SIMD_WIDTH: i32 = 32;

/// Declared Metal kernels for quantized sparse block SDPA (contiguous + paged).
#[derive(Debug)]
pub struct QuantizedSparseAttentionKernels {
    sparse_block_sdpa_quantized: MlxMetalKernel,
    sparse_block_sdpa_paged_quantized: MlxMetalKernel,
}

/// Inputs to [`QuantizedSparseAttentionKernels::attend_contiguous`].
pub struct QuantizedSparseBlockSdpaInputs<'inputs> {
    pub queries: &'inputs MlxArray,
    pub key_slab: &'inputs MlxArray,
    pub value_slab: &'inputs MlxArray,
    pub kept_blocks: &'inputs MlxArray,
    pub query_ends: &'inputs MlxArray,
    pub complete_counts: &'inputs MlxArray,
    pub attention_scale: f32,
    pub compress_ratio: i32,
    pub kv_format: AstroDecoderStateCacheKvFormat,
}

/// Inputs to [`QuantizedSparseAttentionKernels::attend_paged`].
pub struct QuantizedPagedSparseBlockSdpaInputs<'inputs> {
    pub queries: &'inputs MlxArray,
    pub key_pool: &'inputs MlxArray,
    pub value_pool: &'inputs MlxArray,
    pub tail_key_slab: &'inputs MlxArray,
    pub tail_value_slab: &'inputs MlxArray,
    pub kept_physical_slots: &'inputs MlxArray,
    pub tail_counts: &'inputs MlxArray,
    pub tail_offsets: &'inputs MlxArray,
    pub attention_scale: f32,
    pub compress_ratio: i32,
    pub kv_format: AstroDecoderStateCacheKvFormat,
}

impl<'inputs> QuantizedSparseBlockSdpaInputs<'inputs> {
    /// Builds contiguous quantized sparse block SDPA inputs.
    pub const fn new(
        queries: &'inputs MlxArray,
        slabs: (&'inputs MlxArray, &'inputs MlxArray),
        routing: (&'inputs MlxArray, &'inputs MlxArray, &'inputs MlxArray),
        attention_scale: f32,
        compress_ratio: i32,
        kv_format: AstroDecoderStateCacheKvFormat,
    ) -> Self {
        Self {
            queries,
            key_slab: slabs.0,
            value_slab: slabs.1,
            kept_blocks: routing.0,
            query_ends: routing.1,
            complete_counts: routing.2,
            attention_scale,
            compress_ratio,
            kv_format,
        }
    }
}

impl<'inputs> QuantizedPagedSparseBlockSdpaInputs<'inputs> {
    /// Builds paged quantized sparse block SDPA inputs.
    pub const fn new(
        queries: &'inputs MlxArray,
        pools: (&'inputs MlxArray, &'inputs MlxArray),
        tails: (&'inputs MlxArray, &'inputs MlxArray),
        routing: (&'inputs MlxArray, &'inputs MlxArray, &'inputs MlxArray),
        attention_scale: f32,
        compress_ratio: i32,
        kv_format: AstroDecoderStateCacheKvFormat,
    ) -> Self {
        Self {
            queries,
            key_pool: pools.0,
            value_pool: pools.1,
            tail_key_slab: tails.0,
            tail_value_slab: tails.1,
            kept_physical_slots: routing.0,
            tail_counts: routing.1,
            tail_offsets: routing.2,
            attention_scale,
            compress_ratio,
            kv_format,
        }
    }
}

impl QuantizedSparseAttentionKernels {
    /// Declares both quantized sparse block SDPA kernels once.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            sparse_block_sdpa_quantized: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_QUANTIZED,
                &[],
            )?,
            sparse_block_sdpa_paged_quantized: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_BLOCK_SDPA_PAGED_QUANTIZED,
                &[],
            )?,
        })
    }

    /// Runs width-invariant (`Q = 1..16`) quantized sparse block SDPA over
    /// contiguous packed `UInt8` K/V slabs.
    pub fn attend_contiguous(
        &self,
        runtime: &MlxRuntime,
        quantized_kernels: &QuantizedKvAttentionKernels,
        inputs: &QuantizedSparseBlockSdpaInputs<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let geometry = validate_sparse_geometry(
            inputs.queries,
            inputs.key_slab,
            inputs.value_slab,
            inputs.kept_blocks,
            inputs.compress_ratio,
            inputs.kv_format,
            false,
        )?;
        let prepared_queries =
            prepare_sparse_queries(runtime, quantized_kernels, inputs.queries, inputs.kv_format)?;
        let scale_scalar = runtime.array_from_f32(&[inputs.attention_scale], &[])?;
        launch_sparse_quantized_and_merge(
            runtime,
            quantized_kernels,
            &self.sparse_block_sdpa_quantized,
            &[
                &prepared_queries,
                inputs.key_slab,
                inputs.value_slab,
                inputs.kept_blocks,
                inputs.query_ends,
                inputs.complete_counts,
                &scale_scalar,
            ],
            &geometry,
            inputs.queries.dtype(),
            inputs.kv_format,
        )
    }

    /// Runs width-invariant (`Q = 1..16`) quantized sparse block SDPA over
    /// paged `[POOL_SLOTS, KV_HEADS, COMPRESS, PACKED_BYTES]` pool slabs and
    /// quantized tail slabs.
    pub fn attend_paged(
        &self,
        runtime: &MlxRuntime,
        quantized_kernels: &QuantizedKvAttentionKernels,
        inputs: &QuantizedPagedSparseBlockSdpaInputs<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let geometry = validate_sparse_geometry(
            inputs.queries,
            inputs.key_pool,
            inputs.value_pool,
            inputs.kept_physical_slots,
            inputs.compress_ratio,
            inputs.kv_format,
            true,
        )?;
        let prepared_queries =
            prepare_sparse_queries(runtime, quantized_kernels, inputs.queries, inputs.kv_format)?;
        let scale_scalar = runtime.array_from_f32(&[inputs.attention_scale], &[])?;
        launch_sparse_quantized_and_merge(
            runtime,
            quantized_kernels,
            &self.sparse_block_sdpa_paged_quantized,
            &[
                &prepared_queries,
                inputs.key_pool,
                inputs.value_pool,
                inputs.tail_key_slab,
                inputs.tail_value_slab,
                inputs.kept_physical_slots,
                inputs.tail_counts,
                inputs.tail_offsets,
                &scale_scalar,
            ],
            &geometry,
            inputs.queries.dtype(),
            inputs.kv_format,
        )
    }
}

fn prepare_sparse_queries(
    runtime: &MlxRuntime,
    quantized_kernels: &QuantizedKvAttentionKernels,
    queries: &MlxArray,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<MlxArray, MlxRuntimeError> {
    if kv_format.uses_hadamard_rotation() {
        quantized_kernels.hadamard_rotate_heads(runtime, queries)
    } else {
        Ok(queries.retain()?)
    }
}

fn launch_sparse_quantized_and_merge(
    runtime: &MlxRuntime,
    quantized_kernels: &QuantizedKvAttentionKernels,
    kernel: &MlxMetalKernel,
    kernel_inputs: &[&MlxArray],
    geom: &SparseQuantizedGeometry,
    query_dtype: MlxDtype,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<MlxArray, MlxRuntimeError> {
    let partial_specs = sparse_partial_specs(geom);
    let partials = runtime.apply_metal_kernel(
        kernel,
        kernel_inputs,
        &partial_specs,
        [
            geom.split_k * SIMD_WIDTH,
            geom.kv_heads * geom.gqa_ratio,
            geom.query_count,
        ],
        [SIMD_WIDTH, geom.gqa_ratio, 1],
        &sparse_template_args(query_dtype, geom, kv_format),
    )?;
    merge_sparse_partials(
        runtime,
        quantized_kernels,
        partials,
        geom,
        query_dtype,
        kv_format.uses_hadamard_rotation(),
    )
}

struct SparseQuantizedGeometry {
    query_heads: i32,
    kv_heads: i32,
    gqa_ratio: i32,
    query_count: i32,
    head_dim: i32,
    compress_ratio: i32,
    split_k: i32,
}

fn validate_sparse_geometry(
    queries: &MlxArray,
    key_storage: &MlxArray,
    value_storage: &MlxArray,
    kept_blocks: &MlxArray,
    compress_ratio: i32,
    kv_format: AstroDecoderStateCacheKvFormat,
    is_paged: bool,
) -> Result<SparseQuantizedGeometry, MlxRuntimeError> {
    let (q_shape, k_shape, v_shape, kept_shape) = (
        queries.shape(),
        key_storage.shape(),
        value_storage.shape(),
        kept_blocks.shape(),
    );
    validate_sparse_ranks_and_format(
        (&q_shape, &k_shape, &v_shape, &kept_shape),
        (key_storage.dtype(), value_storage.dtype()),
        compress_ratio,
        kv_format,
    )?;
    let (expected_key_bytes, expected_value_bytes) =
        packed_sparse_byte_widths(kv_format, q_shape[3] as usize)?;
    let (kv_heads, gqa_ratio) = validate_sparse_storage_shapes(
        (&q_shape, &k_shape, &v_shape, &kept_shape),
        (expected_key_bytes, expected_value_bytes),
        compress_ratio,
        is_paged,
    )?;
    Ok(SparseQuantizedGeometry {
        query_heads: q_shape[1],
        kv_heads,
        gqa_ratio,
        query_count: q_shape[2],
        head_dim: q_shape[3],
        compress_ratio,
        split_k: choose_sparse_split_k(kept_shape[2]),
    })
}

fn validate_sparse_ranks_and_format(
    (q_shape, k_shape, v_shape, kept_shape): (&[i32], &[i32], &[i32], &[i32]),
    (k_dtype, v_dtype): (MlxDtype, MlxDtype),
    compress_ratio: i32,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<(), MlxRuntimeError> {
    let ranks_ok =
        q_shape.len() == 4 && k_shape.len() == 4 && v_shape.len() == 4 && kept_shape.len() == 3;
    if !ranks_ok || k_dtype != MlxDtype::UInt8 || v_dtype != MlxDtype::UInt8 {
        return Err(sparse_quantized_geometry_error(
            "invalid sparse quantized attention rank or storage dtype",
        ));
    }
    let bounds_ok = q_shape[0] == 1
        && q_shape[1] > 0
        && (1..=super::sparse_attention_kernels::SPARSE_BLOCK_SDPA_MAX_QUERY_ROWS)
            .contains(&q_shape[2])
        && q_shape[3] > 0
        && compress_ratio > 0
        && kv_format.is_quantized()
        && kv_format.supports_head_dimension(q_shape[3] as usize);
    if !bounds_ok {
        return Err(sparse_quantized_geometry_error(
            "invalid sparse quantized attention format, head_dim, or query count",
        ));
    }
    Ok(())
}

fn packed_sparse_byte_widths(
    kv_format: AstroDecoderStateCacheKvFormat,
    head_dim: usize,
) -> Result<(i32, i32), MlxRuntimeError> {
    let key_bytes = kv_format
        .packed_key_bytes_per_head(head_dim, 2)
        .ok_or_else(|| sparse_quantized_geometry_error("unsupported quantized key head_dim"))?
        as i32;
    let value_bytes = kv_format
        .packed_value_bytes_per_head(head_dim, 2)
        .ok_or_else(|| sparse_quantized_geometry_error("unsupported quantized value head_dim"))?
        as i32;
    Ok((key_bytes, value_bytes))
}

fn validate_sparse_storage_shapes(
    (q_shape, k_shape, v_shape, kept_shape): (&[i32], &[i32], &[i32], &[i32]),
    (expected_key_bytes, expected_value_bytes): (i32, i32),
    compress_ratio: i32,
    is_paged: bool,
) -> Result<(i32, i32), MlxRuntimeError> {
    let kv_heads = k_shape[1];
    if kv_heads <= 0 || q_shape[1] % kv_heads != 0 {
        return Err(sparse_quantized_geometry_error(
            "invalid sparse quantized KV head count or GQA ratio",
        ));
    }
    let gqa_ratio = q_shape[1] / kv_heads;
    let slabs_match = gqa_ratio <= 32
        && k_shape[0] == v_shape[0]
        && (is_paged || k_shape[0] == 1)
        && k_shape[1] == v_shape[1]
        && k_shape[2] == v_shape[2]
        && (!is_paged || k_shape[2] == compress_ratio);
    if !slabs_match
        || !sparse_widths_and_kept_match(
            q_shape,
            k_shape,
            v_shape,
            kept_shape,
            expected_key_bytes,
            expected_value_bytes,
        )
    {
        return Err(sparse_quantized_geometry_error(
            "quantized sparse K/V slab geometry or GQA ratio does not match active KV format",
        ));
    }
    Ok((kv_heads, gqa_ratio))
}

fn sparse_widths_and_kept_match(
    q_shape: &[i32],
    k_shape: &[i32],
    v_shape: &[i32],
    kept_shape: &[i32],
    expected_key_bytes: i32,
    expected_value_bytes: i32,
) -> bool {
    k_shape[3] == expected_key_bytes
        && v_shape[3] == expected_value_bytes
        && kept_shape[0] == 1
        && kept_shape[1] == q_shape[2]
        && kept_shape[2] > 0
}

const fn choose_sparse_split_k(kept_block_count: i32) -> i32 {
    if kept_block_count >= 128 {
        32
    } else if kept_block_count >= 32 {
        16
    } else {
        4
    }
}

fn sparse_quantized_geometry_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "run quantized sparse block SDPA",
        description: description.to_owned(),
    }
}

fn sparse_partial_specs(geom: &SparseQuantizedGeometry) -> [MlxMetalKernelOutput; 3] {
    [
        MlxMetalKernelOutput::new(
            vec![
                geom.query_count,
                geom.query_heads,
                geom.split_k,
                geom.head_dim,
            ],
            MlxDtype::Float32,
        ),
        MlxMetalKernelOutput::new(
            vec![geom.query_count, geom.query_heads, geom.split_k],
            MlxDtype::Float32,
        ),
        MlxMetalKernelOutput::new(
            vec![geom.query_count, geom.query_heads, geom.split_k],
            MlxDtype::Float32,
        ),
    ]
}

fn sparse_template_args(
    query_dtype: MlxDtype,
    geom: &SparseQuantizedGeometry,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> [MlxMetalKernelTemplateArgument; 6] {
    [
        kernel_template::dtype("T", query_dtype),
        kernel_template::integer("GQA_RATIO", geom.gqa_ratio),
        kernel_template::integer("D", geom.head_dim),
        kernel_template::integer("COMPRESS", geom.compress_ratio),
        kernel_template::integer("KV_FORMAT", kv_format.metal_format_id()),
        kernel_template::integer("SPLIT_K", geom.split_k),
    ]
}

fn merge_sparse_partials(
    runtime: &MlxRuntime,
    quantized_kernels: &QuantizedKvAttentionKernels,
    partials: Vec<MlxArray>,
    geom: &SparseQuantizedGeometry,
    output_dtype: MlxDtype,
    inverse_hadamard: bool,
) -> Result<MlxArray, MlxRuntimeError> {
    let [partial_out, partial_m, partial_l]: [MlxArray; 3] =
        partials
            .try_into()
            .map_err(|_| MlxRuntimeError::RuntimeOperation {
                operation: "merge quantized sparse block SDPA partials",
                description: "expected 3 partial outputs".to_owned(),
            })?;
    let vector_count = geom.query_count * geom.gqa_ratio;
    let grouped_out = runtime.reshape(
        &partial_out,
        &[
            geom.query_count,
            geom.kv_heads,
            geom.gqa_ratio,
            geom.split_k,
            geom.head_dim,
        ],
    )?;
    let transposed_out = runtime.transpose_axes(&grouped_out, &[1, 3, 0, 2, 4])?;
    let merged_out = runtime.reshape(
        &transposed_out,
        &[geom.kv_heads, geom.split_k, vector_count, geom.head_dim],
    )?;
    let merged_m = reshape_sparse_scalar_partial(runtime, &partial_m, geom, vector_count)?;
    let merged_l = reshape_sparse_scalar_partial(runtime, &partial_l, geom, vector_count)?;
    let split_k_arr = runtime.array_from_i32(&[geom.split_k], &[1])?;
    let zero_chains =
        runtime.array_from_i32(&vec![0; geom.query_count as usize], &[geom.query_count])?;
    quantized_kernels.merge_partials(
        runtime,
        &qwen_model_core::model_math::quantized_kv_attention::QuantizedKvMergeInputs {
            prefix_out: &merged_out,
            prefix_m: &merged_m,
            prefix_l: &merged_l,
            tail_out: &merged_out,
            tail_m: &merged_m,
            tail_l: &merged_l,
            context_length_input: &split_k_arr,
            chain_lengths: &zero_chains,
            prefix_chunk_count_input: &split_k_arr,
            kv_heads: geom.kv_heads,
            gqa_ratio: geom.gqa_ratio,
            query_count: geom.query_count,
            head_dim: geom.head_dim,
            chunk_width: 1,
            output_dtype,
            inverse_hadamard,
        },
    )
}

fn reshape_sparse_scalar_partial(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    geom: &SparseQuantizedGeometry,
    vector_count: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    let grouped = runtime.reshape(
        tensor,
        &[
            geom.query_count,
            geom.kv_heads,
            geom.gqa_ratio,
            geom.split_k,
        ],
    )?;
    let transposed = runtime.transpose_axes(&grouped, &[1, 3, 0, 2])?;
    Ok(runtime.reshape(&transposed, &[geom.kv_heads, geom.split_k, vector_count])?)
}

#[cfg(test)]
#[path = "sparse_attention_quantized_kernels_tests.rs"]
mod sparse_attention_quantized_kernels_tests;
