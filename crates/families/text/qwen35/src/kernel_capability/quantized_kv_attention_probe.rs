//! Startup GPU capability probe for quantized `astro_decoder_state_cache`
//! codec, FWHT-D rotation, dense width-invariant attention, causal prefill,
//! and sparse block SDPA kernels (issue #3176).

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use super::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, KernelCapabilityError, validate_probe_outputs,
};
use crate::qwen3_5_core::model_math::gated_delta_tree::TreeRowChains;
use crate::qwen3_5_core::model_math::quantized_kv_attention::{
    QuantizedKvAttentionInputs, QuantizedKvAttentionKernels, QuantizedKvUnpackOptions,
};
use crate::qwen4_exp::sparse_attention_quantized_kernels::{
    QuantizedPagedSparseBlockSdpaInputs, QuantizedSparseAttentionKernels,
    QuantizedSparseBlockSdpaInputs,
};

/// Capability family identifier for the quantized KV codec and attention kernels.
pub const QUANTIZED_KV_ATTENTION: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("quantized_kv_attention");

// D = 256 exercises the production `ELEMS = 8` (`uint2`) SIMD codec path;
// 260 tokens (> 256 chunk width) exercises both prefix_partials and tail_partials
// while keeping total probe memory under 1 MiB.
const PROBE_HEAD_DIM: i32 = 256;
const PROBE_KV_HEADS: i32 = 1;
const PROBE_QUERY_HEADS: i32 = 4;
const PROBE_CONTEXT_TOKENS: i32 = 260;

/// Returns the capability probes for the quantized KV attention family.
pub fn capability_probes(runtime: &MlxRuntime) -> Vec<Box<dyn CustomMetalKernelProbe + '_>> {
    vec![Box::new(QuantizedKvAttentionProbe { runtime })]
}

struct QuantizedKvAttentionProbe<'runtime> {
    runtime: &'runtime MlxRuntime,
}

impl CustomMetalKernelProbe for QuantizedKvAttentionProbe<'_> {
    fn family(&self) -> CustomMetalKernelFamily {
        QUANTIZED_KV_ATTENTION
    }

    fn probe(&self) -> Result<(), KernelCapabilityError> {
        let kernels = QuantizedKvAttentionKernels::declare().map_err(|error| {
            KernelCapabilityError::Compilation {
                description: error.to_string(),
            }
        })?;
        let sparse_kernels = QuantizedSparseAttentionKernels::declare().map_err(|error| {
            KernelCapabilityError::Compilation {
                description: error.to_string(),
            }
        })?;
        for kv_format in [
            AstroDecoderStateCacheKvFormat::Int8,
            AstroDecoderStateCacheKvFormat::K8V5,
            AstroDecoderStateCacheKvFormat::Kv4,
        ] {
            let dense_pair = run_dense_format_probe(self.runtime, &kernels, kv_format)
                .map_err(probe_execution_error)?;
            validate_probe_outputs(&dense_pair.0, &dense_pair.1)?;
        }
        let sparse_pair = run_sparse_format_probe(
            self.runtime,
            &kernels,
            &sparse_kernels,
            AstroDecoderStateCacheKvFormat::K8V5,
        )
        .map_err(probe_execution_error)?;
        validate_probe_outputs(&sparse_pair.0, &sparse_pair.1)?;
        Ok(())
    }
}

fn probe_execution_error(error: MlxRuntimeError) -> KernelCapabilityError {
    KernelCapabilityError::Execution {
        description: error.to_string(),
    }
}

fn run_dense_format_probe(
    runtime: &MlxRuntime,
    kernels: &QuantizedKvAttentionKernels,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<(Vec<f32>, Vec<f32>), MlxRuntimeError> {
    let (queries, keys, values) = build_probe_qkv(runtime, PROBE_CONTEXT_TOKENS)?;
    let packed_k = kernels.quantize_pack(runtime, &keys, kv_format, false)?;
    let packed_v = kernels.quantize_pack(runtime, &values, kv_format, true)?;
    let scale = (PROBE_HEAD_DIM as f32).sqrt().recip();
    verify_unpack_and_prefill_probe(
        runtime, kernels, &queries, &packed_k, &packed_v, scale, kv_format,
    )?;
    run_tree_vs_one_row_probe(
        runtime, kernels, &queries, &packed_k, &packed_v, scale, kv_format,
    )
}

fn verify_unpack_and_prefill_probe(
    runtime: &MlxRuntime,
    kernels: &QuantizedKvAttentionKernels,
    queries: &MlxArray,
    packed_k: &MlxArray,
    packed_v: &MlxArray,
    scale: f32,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<(), MlxRuntimeError> {
    // Exercise dequantize_unpack and causal prefill SDPA so every kernel tagged
    // with `@probe quantized_kv_attention` is compiled and validated at startup.
    let unpacked_k = kernels.dequantize_unpack(
        runtime,
        packed_k,
        QuantizedKvUnpackOptions {
            head_dim: PROBE_HEAD_DIM,
            kv_format,
            is_value: false,
            output_dtype: MlxDtype::BFloat16,
            inverse_hadamard: kv_format.uses_hadamard_rotation(),
        },
    )?;
    let prefill_out = kernels.attend_causal_prefill(
        runtime,
        &QuantizedKvAttentionInputs::new(
            queries,
            (packed_k, packed_v),
            PROBE_CONTEXT_TOKENS - 2,
            scale,
            kv_format,
        ),
    )?;
    runtime.evaluate_arrays(&[&unpacked_k, &prefill_out])?;
    Ok(())
}

fn run_tree_vs_one_row_probe(
    runtime: &MlxRuntime,
    kernels: &QuantizedKvAttentionKernels,
    queries: &MlxArray,
    packed_k: &MlxArray,
    packed_v: &MlxArray,
    scale: f32,
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Result<(Vec<f32>, Vec<f32>), MlxRuntimeError> {
    let tree_chains = TreeRowChains::from_parent_rows(&[None, Some(0)]).upload(runtime)?;
    let last_query = slice_query_row(runtime, queries, 1)?;
    let tree_out = kernels.attend_tree(
        runtime,
        &QuantizedKvAttentionInputs::new(
            queries,
            (packed_k, packed_v),
            PROBE_CONTEXT_TOKENS - 2,
            scale,
            kv_format,
        ),
        &tree_chains,
    )?;
    let one_row_out = kernels.attend_one_row(
        runtime,
        &QuantizedKvAttentionInputs::new(
            &last_query,
            (packed_k, packed_v),
            PROBE_CONTEXT_TOKENS - 1,
            scale,
            kv_format,
        ),
    )?;
    let tree_last = slice_query_row(runtime, &tree_out, 1)?;
    arrays_to_f32_pair(runtime, &tree_last, &one_row_out)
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

fn arrays_to_f32_pair(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
) -> Result<(Vec<f32>, Vec<f32>), MlxRuntimeError> {
    let actual_vec = runtime.array_to_vec_f32(&runtime.astype(actual, MlxDtype::Float32)?)?;
    let expected_vec = runtime.array_to_vec_f32(&runtime.astype(expected, MlxDtype::Float32)?)?;
    Ok((actual_vec, expected_vec))
}

fn build_probe_qkv(
    runtime: &MlxRuntime,
    sequence_tokens: i32,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let queries = probe_bf16_normal(runtime, &[1, PROBE_QUERY_HEADS, 2, PROBE_HEAD_DIM], 3_176)?;
    let keys = probe_bf16_normal(
        runtime,
        &[1, PROBE_KV_HEADS, sequence_tokens, PROBE_HEAD_DIM],
        3_177,
    )?;
    let values = probe_bf16_normal(
        runtime,
        &[1, PROBE_KV_HEADS, sequence_tokens, PROBE_HEAD_DIM],
        3_178,
    )?;
    Ok((queries, keys, values))
}

fn probe_bf16_normal(
    runtime: &MlxRuntime,
    shape: &[i32],
    seed: u64,
) -> Result<MlxArray, MlxRuntimeError> {
    let rng = runtime.random_key(seed)?;
    Ok(runtime.random_normal(shape, MlxDtype::BFloat16, 0.0, 0.5, &rng)?)
}

fn slice_query_row(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    row_index: i32,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(runtime.slice(
        tensor,
        &[0, 0, row_index, 0],
        &[1, PROBE_QUERY_HEADS, row_index + 1, PROBE_HEAD_DIM],
        &[1, 1, 1, 1],
    )?)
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
