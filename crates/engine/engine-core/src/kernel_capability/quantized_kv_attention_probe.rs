//! Startup GPU capability probe for quantized `astro_decoder_state_cache`
//! codec, FWHT-D rotation, dense width-invariant attention, causal prefill,
//! and sparse block SDPA kernels (issue #3176).

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::kernel_capability_registry::{
    CustomMetalKernelFamily, CustomMetalKernelProbe, KernelCapabilityError, validate_probe_outputs,
};
use model_primitives::gated_delta::gated_delta_tree::TreeRowChains;
use model_primitives::quantized_kv_attention::{
    QuantizedKvAttentionInputs, QuantizedKvAttentionKernels, QuantizedKvUnpackOptions,
};

/// Capability family identifier for the quantized KV codec and attention kernels.
pub const QUANTIZED_KV_ATTENTION: CustomMetalKernelFamily =
    CustomMetalKernelFamily::new("quantized_kv_attention");

// D = 256 exercises the production `ELEMS = 8` (`uint2`) SIMD codec path;
// 260 tokens (> 256 chunk width) exercises both prefix_partials and tail_partials
// while keeping total probe memory under 1 MiB.
pub const PROBE_HEAD_DIM: i32 = 256;
pub const PROBE_KV_HEADS: i32 = 1;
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
        for kv_format in [
            AstroDecoderStateCacheKvFormat::Int8,
            AstroDecoderStateCacheKvFormat::K8V5,
            AstroDecoderStateCacheKvFormat::Kv4,
        ] {
            let dense_pair = run_dense_format_probe(self.runtime, &kernels, kv_format)
                .map_err(probe_execution_error)?;
            validate_probe_outputs(&dense_pair.0, &dense_pair.1)?;
        }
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

pub fn arrays_to_f32_pair(
    runtime: &MlxRuntime,
    actual: &MlxArray,
    expected: &MlxArray,
) -> Result<(Vec<f32>, Vec<f32>), MlxRuntimeError> {
    let actual_vec = runtime.array_to_vec_f32(&runtime.astype(actual, MlxDtype::Float32)?)?;
    let expected_vec = runtime.array_to_vec_f32(&runtime.astype(expected, MlxDtype::Float32)?)?;
    Ok((actual_vec, expected_vec))
}

pub fn build_probe_qkv(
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
