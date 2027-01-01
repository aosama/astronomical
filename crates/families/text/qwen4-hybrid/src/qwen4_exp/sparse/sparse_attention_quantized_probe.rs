//! Startup GPU capability probe for quantized sparse block SDPA kernels
//! (contiguous + paged) on Qwen 4 / Flash-Next (issue #3176).

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::MlxArray;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::qwen3_5_core::kernel_capability::quantized_kv_attention_probe::{
    PROBE_HEAD_DIM, PROBE_KV_HEADS, arrays_to_f32_pair, build_probe_qkv,
};
use crate::qwen3_5_core::kernel_capability::{KernelCapabilityError, validate_probe_outputs};
use crate::qwen3_5_core::model_math::quantized_kv_attention::QuantizedKvAttentionKernels;

use super::sparse_attention_quantized_kernels::{
    QuantizedPagedSparseBlockSdpaInputs, QuantizedSparseAttentionKernels,
    QuantizedSparseBlockSdpaInputs,
};

/// Verifies contiguous and paged quantized sparse block SDPA kernels match on
/// this GPU before enabling quantized KV on Flash-Next / Qwen 4 checkpoints.
pub fn verify_quantized_sparse_attention_kernels(
    runtime: &MlxRuntime,
    quant_kernels: &QuantizedKvAttentionKernels,
    sparse_kernels: &QuantizedSparseAttentionKernels,
) -> Result<(), KernelCapabilityError> {
    let sparse_pair = run_sparse_format_probe(
        runtime,
        quant_kernels,
        sparse_kernels,
        AstroDecoderStateCacheKvFormat::K8V5,
    )
    .map_err(|error| KernelCapabilityError::Execution {
        description: error.to_string(),
    })?;
    validate_probe_outputs(&sparse_pair.0, &sparse_pair.1)
}

fn run_sparse_format_probe(
    runtime: &MlxRuntime,
    quant_kernels: &QuantizedKvAttentionKernels,
    sparse_kernels: &QuantizedSparseAttentionKernels,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<(Vec<f32>, Vec<f32>), MlxRuntimeError> {
    let (compress, complete_blocks, tail_tokens) = (4_i32, 2_i32, 2_i32);
    let total_tokens = complete_blocks * compress + tail_tokens;
    let (queries, keys, values) = build_probe_qkv(runtime, total_tokens)?;
    let packed_k = quant_kernels.quantize_pack(runtime, &keys, kv_format, false)?;
    let packed_v = quant_kernels.quantize_pack(runtime, &values, kv_format, true)?;
    let kept = runtime.array_from_u32(&[0, 1, 0, 1], &[1, 2, 2])?;
    let scale = (PROBE_HEAD_DIM as f32).sqrt().recip();
    let contiguous = run_contiguous_sparse_probe(
        runtime,
        quant_kernels,
        sparse_kernels,
        &queries,
        (&packed_k, &packed_v),
        &kept,
        (total_tokens, complete_blocks, compress, scale, kv_format),
    )?;
    let paged = run_paged_sparse_probe(
        runtime,
        quant_kernels,
        sparse_kernels,
        &queries,
        (&packed_k, &packed_v),
        &kept,
        (complete_blocks, tail_tokens, compress, scale, kv_format),
    )?;
    arrays_to_f32_pair(runtime, &paged, &contiguous)
}

fn run_contiguous_sparse_probe(
    runtime: &MlxRuntime,
    quant_kernels: &QuantizedKvAttentionKernels,
    sparse_kernels: &QuantizedSparseAttentionKernels,
    queries: &MlxArray,
    (packed_k, packed_v): (&MlxArray, &MlxArray),
    kept: &MlxArray,
    (total_tokens, complete_blocks, compress, scale, kv_format): (
        i32,
        i32,
        i32,
        f32,
        AstroDecoderStateCacheKvFormat,
    ),
) -> Result<MlxArray, MlxRuntimeError> {
    let query_ends = runtime.array_from_i32(&[total_tokens, total_tokens], &[2])?;
    let complete_counts = runtime.array_from_i32(&[complete_blocks, complete_blocks], &[2])?;
    sparse_kernels.attend_contiguous(
        runtime,
        quant_kernels,
        &QuantizedSparseBlockSdpaInputs::new(
            queries,
            (packed_k, packed_v),
            (kept, &query_ends, &complete_counts),
            scale,
            compress,
            kv_format,
        ),
    )
}

fn run_paged_sparse_probe(
    runtime: &MlxRuntime,
    quant_kernels: &QuantizedKvAttentionKernels,
    sparse_kernels: &QuantizedSparseAttentionKernels,
    queries: &MlxArray,
    (packed_k, packed_v): (&MlxArray, &MlxArray),
    kept: &MlxArray,
    (complete_blocks, tail_tokens, compress, scale, kv_format): (
        i32,
        i32,
        i32,
        f32,
        AstroDecoderStateCacheKvFormat,
    ),
) -> Result<MlxArray, MlxRuntimeError> {
    let (key_pool, tail_k) = split_paged_probe_slab(runtime, packed_k, complete_blocks, compress)?;
    let (value_pool, tail_v) =
        split_paged_probe_slab(runtime, packed_v, complete_blocks, compress)?;
    let tail_counts = runtime.array_from_i32(&[tail_tokens, tail_tokens], &[2])?;
    let tail_offsets = runtime.array_from_i32(&[0, 0], &[2])?;
    sparse_kernels.attend_paged(
        runtime,
        quant_kernels,
        &QuantizedPagedSparseBlockSdpaInputs::new(
            queries,
            (&key_pool, &value_pool),
            (&tail_k, &tail_v),
            (kept, &tail_counts, &tail_offsets),
            scale,
            compress,
            kv_format,
        ),
    )
}

fn split_paged_probe_slab(
    runtime: &MlxRuntime,
    slab: &MlxArray,
    complete_blocks: i32,
    compress: i32,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let total_tokens = slab.shape()[2];
    let width = slab.shape()[3];
    let prefix_tokens = complete_blocks * compress;
    let prefix = runtime.slice(
        slab,
        &[0, 0, 0, 0],
        &[1, PROBE_KV_HEADS, prefix_tokens, width],
        &[1, 1, 1, 1],
    )?;
    let reshaped = runtime.reshape(&prefix, &[PROBE_KV_HEADS, complete_blocks, compress, width])?;
    let pool = runtime.transpose_axes(&reshaped, &[1, 0, 2, 3])?;
    let tail = runtime.slice(
        slab,
        &[0, 0, prefix_tokens, 0],
        &[1, PROBE_KV_HEADS, total_tokens, width],
        &[1, 1, 1, 1],
    )?;
    Ok((pool, tail))
}
