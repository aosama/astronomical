//! First-class Metal launchers for quantized `astro_decoder_state_cache`
//! (`INT8`, Walsh-Hadamard `K8V5`, and opt-in Hadamard `KV4`) pack/unpack,
//! orthonormal `FWHT-D` rotation, width-invariant decode/tree attention
//! (`T = 1..16`), and register-dequantized causal prefill SDPA (issue #3176).

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use model_primitives::metal_kernel_template as kernel_template;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN35_HADAMARD_ROTATE_HEADS, ASTRO_FAMILY_QWEN35_KV_DEQUANTIZE_UNPACK,
    ASTRO_FAMILY_QWEN35_KV_QUANTIZE_PACK, ASTRO_FAMILY_QWEN35_QUANTIZED_KV_ATTENTION_MERGE,
    ASTRO_FAMILY_QWEN35_QUANTIZED_KV_PREFILL_SDPA,
    ASTRO_FAMILY_QWEN35_QUANTIZED_KV_PREFIX_PARTIALS,
    ASTRO_FAMILY_QWEN35_QUANTIZED_KV_TREE_ATTENTION_PARTIALS,
};
use crate::qwen3_5_core::model_math::gated_delta_tree::{TreeRowChains, UploadedTreeRowChains};
use crate::qwen3_5_core::model_math::row_exact_tree_attention::{
    chunk_key_count_for_token_position, chunk_key_counts_for_rows,
};

const SIMD_WIDTH: i32 = 32;
const PREFILL_Q_TILE: i32 = 4;

/// Pre-declared Metal kernels for quantized `astro_decoder_state_cache`
/// operations, held once on `Qwen3_5ModelBase`.
#[derive(Debug)]
pub struct QuantizedKvAttentionKernels {
    hadamard_rotate_heads: MlxMetalKernel,
    kv_quantize_pack: MlxMetalKernel,
    kv_dequantize_unpack: MlxMetalKernel,
    prefix_attention_partials: MlxMetalKernel,
    tree_attention_partials: MlxMetalKernel,
    attention_merge: MlxMetalKernel,
    prefill_sdpa: MlxMetalKernel,
}

/// Parameters for [`QuantizedKvAttentionKernels::dequantize_unpack`].
#[derive(Clone, Copy, Debug)]
pub struct QuantizedKvUnpackOptions {
    pub head_dim: i32,
    pub kv_format: AstroDecoderStateCacheKvFormat,
    pub is_value: bool,
    pub output_dtype: MlxDtype,
    pub inverse_hadamard: bool,
}

/// Inputs for [`QuantizedKvAttentionKernels::merge_partials`].
pub struct QuantizedKvMergeInputs<'inputs> {
    pub prefix_out: &'inputs MlxArray,
    pub prefix_m: &'inputs MlxArray,
    pub prefix_l: &'inputs MlxArray,
    pub tail_out: &'inputs MlxArray,
    pub tail_m: &'inputs MlxArray,
    pub tail_l: &'inputs MlxArray,
    pub context_length_input: &'inputs MlxArray,
    pub chain_lengths: &'inputs MlxArray,
    pub prefix_chunk_count_input: &'inputs MlxArray,
    pub kv_heads: i32,
    pub gqa_ratio: i32,
    pub query_count: i32,
    pub head_dim: i32,
    pub chunk_width: i32,
    pub output_dtype: MlxDtype,
    pub inverse_hadamard: bool,
}

/// Inputs to [`QuantizedKvAttentionKernels::attend_tree`] or
/// [`QuantizedKvAttentionKernels::attend_one_row`].
pub struct QuantizedKvAttentionInputs<'inputs> {
    pub queries: &'inputs MlxArray,
    pub key_slab: &'inputs MlxArray,
    pub value_slab: &'inputs MlxArray,
    pub context_length: i32,
    pub scale: f32,
    pub kv_format: AstroDecoderStateCacheKvFormat,
}

impl<'inputs> QuantizedKvAttentionInputs<'inputs> {
    /// Builds quantized KV attention inputs in one compact call.
    pub const fn new(
        queries: &'inputs MlxArray,
        slabs: (&'inputs MlxArray, &'inputs MlxArray),
        context_length: i32,
        scale: f32,
        kv_format: AstroDecoderStateCacheKvFormat,
    ) -> Self {
        Self {
            queries,
            key_slab: slabs.0,
            value_slab: slabs.1,
            context_length,
            scale,
            kv_format,
        }
    }
}

impl QuantizedKvAttentionKernels {
    /// Declares all quantized KV codec and attention Metal kernels once.
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            hadamard_rotate_heads: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_HADAMARD_ROTATE_HEADS,
                &[],
            )?,
            kv_quantize_pack: declare_metal_kernel(&ASTRO_FAMILY_QWEN35_KV_QUANTIZE_PACK, &[])?,
            kv_dequantize_unpack: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_KV_DEQUANTIZE_UNPACK,
                &[],
            )?,
            prefix_attention_partials: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_QUANTIZED_KV_PREFIX_PARTIALS,
                &[],
            )?,
            tree_attention_partials: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_QUANTIZED_KV_TREE_ATTENTION_PARTIALS,
                &[],
            )?,
            attention_merge: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_QUANTIZED_KV_ATTENTION_MERGE,
                &[],
            )?,
            prefill_sdpa: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN35_QUANTIZED_KV_PREFILL_SDPA,
                &[],
            )?,
        })
    }

    /// Applies orthonormal involutory `FWHT-D` along the head dimension of a
    /// `[1, H, T, D]` floating-point tensor (`D in {64, 128, 256}`).
    pub fn hadamard_rotate_heads(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let shape = validate_4d_float_tensor(input, "hadamard_rotate_heads")?;
        let head_dim = shape[3];
        if !AstroDecoderStateCacheKvFormat::K8V5.supports_head_dimension(head_dim as usize) {
            return Err(quantized_kv_error(
                "hadamard_rotate_heads requires power-of-two head_dim in 64..=256",
            ));
        }
        let vector_count = shape[1].saturating_mul(shape[2]);
        let threads_per_tg = head_dim / 16;
        let output_spec = MlxMetalKernelOutput::new(shape, input.dtype());
        let outputs = runtime.apply_metal_kernel(
            &self.hadamard_rotate_heads,
            &[input],
            &[output_spec],
            [threads_per_tg, vector_count, 1],
            [threads_per_tg, 1, 1],
            &[
                kernel_template::dtype("T", input.dtype()),
                kernel_template::integer("D", head_dim),
            ],
        )?;
        first_output(outputs, "hadamard_rotate_heads")
    }

    /// Quantizes (and optionally FWHT-rotates) `[1, H, T, D]` keys or values
    /// into packed 4-byte-aligned `[1, H, T, PACKED_BYTES]` (`UInt8`).
    pub fn quantize_pack(
        &self,
        runtime: &MlxRuntime,
        input: &MlxArray,
        kv_format: AstroDecoderStateCacheKvFormat,
        is_value: bool,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let shape = validate_4d_float_tensor(input, "kv_quantize_pack")?;
        let packed_bytes = validated_packed_stride(kv_format, shape[3], is_value)?;
        let vector_count = shape[1].saturating_mul(shape[2]);
        let output_spec = MlxMetalKernelOutput::new(
            vec![1, shape[1], shape[2], packed_bytes as i32],
            MlxDtype::UInt8,
        );
        let outputs = runtime.apply_metal_kernel(
            &self.kv_quantize_pack,
            &[input],
            &[output_spec],
            [SIMD_WIDTH, vector_count, 1],
            [SIMD_WIDTH, 1, 1],
            &[
                kernel_template::dtype("T", input.dtype()),
                kernel_template::integer("D", shape[3]),
                kernel_template::integer("KV_FORMAT", kv_format.metal_format_id()),
                kernel_template::integer("IS_VALUE", i32::from(is_value)),
            ],
        )?;
        first_output(outputs, "kv_quantize_pack")
    }

    /// Unpacks `[1, H, T, PACKED_BYTES]` (`UInt8`) back to `[1, H, T, D]`
    /// (`output_dtype`), optionally inverting `FWHT-D`.
    pub fn dequantize_unpack(
        &self,
        runtime: &MlxRuntime,
        packed: &MlxArray,
        options: QuantizedKvUnpackOptions,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let expected_bytes =
            validated_packed_stride(options.kv_format, options.head_dim, options.is_value)? as i32;
        let shape = packed.shape();
        if packed.dtype() != MlxDtype::UInt8
            || shape.len() != 4
            || shape[0] != 1
            || shape[3] != expected_bytes
        {
            return Err(quantized_kv_error(
                "kv_dequantize_unpack expects [1, H, T, packed_bytes] UInt8 input",
            ));
        }
        let vector_count = shape[1].saturating_mul(shape[2]);
        let output_spec = MlxMetalKernelOutput::new(
            vec![1, shape[1], shape[2], options.head_dim],
            options.output_dtype,
        );
        let outputs = runtime.apply_metal_kernel(
            &self.kv_dequantize_unpack,
            &[packed],
            &[output_spec],
            [SIMD_WIDTH, vector_count, 1],
            [SIMD_WIDTH, 1, 1],
            &[
                kernel_template::dtype("T", options.output_dtype),
                kernel_template::integer("D", options.head_dim),
                kernel_template::integer("KV_FORMAT", options.kv_format.metal_format_id()),
                kernel_template::integer("IS_VALUE", i32::from(options.is_value)),
                kernel_template::integer("INVERSE_HADAMARD", i32::from(options.inverse_hadamard)),
            ],
        )?;
        first_output(outputs, "kv_dequantize_unpack")
    }

    /// Width-invariant 1-token quantized attention over `context_length + 1`
    /// stored keys/values (bit-identical to verifying the same token inside a
    /// `T = 2..16` tree).
    pub fn attend_one_row(
        &self,
        runtime: &MlxRuntime,
        inputs: &QuantizedKvAttentionInputs<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let single_chains = TreeRowChains::from_parent_rows(&[None]).upload(runtime)?;
        let chunk_width = chunk_key_count_for_token_position(inputs.context_length);
        self.attend_tree_with_chunk_width(runtime, inputs, &single_chains, chunk_width)
    }

    /// Width-invariant multi-row (`T = 1..16`) quantized tree attention.
    /// Splits cleanly if a tree straddles a position-keyed chunk-width tier so
    /// every row remains 100% bit-identical to its one-token decode step.
    pub fn attend_tree(
        &self,
        runtime: &MlxRuntime,
        inputs: &QuantizedKvAttentionInputs<'_>,
        row_chains: &UploadedTreeRowChains,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let widths =
            chunk_key_counts_for_rows(inputs.context_length, row_chains.host_chain_lengths());
        let Some(&first_width) = widths.first() else {
            return Err(quantized_kv_error(
                "tree attention requires at least one row",
            ));
        };
        if widths.iter().all(|&width| width == first_width) {
            return self.attend_tree_with_chunk_width(runtime, inputs, row_chains, first_width);
        }
        self.stitch_straddling_tree(runtime, inputs, row_chains, &widths)
    }

    /// Register-dequantized causal prefill SDPA (`Q >= 1`) directly over
    /// packed quantized slabs without expanding full 16-bit slabs into
    /// `mlx_working_buffers`.
    pub fn attend_causal_prefill(
        &self,
        runtime: &MlxRuntime,
        inputs: &QuantizedKvAttentionInputs<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let geometry = validate_attention_geometry(inputs)?;
        if inputs.context_length + geometry.query_count > geometry.slab_capacity {
            return Err(quantized_kv_error(
                "quantized prefill context_length + query_count exceeds slab capacity",
            ));
        }
        let prepared_queries =
            self.maybe_rotate_queries(runtime, inputs.queries, inputs.kv_format)?;
        let context_offset_array = runtime.array_from_i32(&[inputs.context_length], &[1])?;
        let scale_array = runtime.array_from_f32(&[inputs.scale], &[1])?;
        let q_tiles = (geometry.query_count + PREFILL_Q_TILE - 1) / PREFILL_Q_TILE;
        let output_spec = MlxMetalKernelOutput::new(
            vec![
                1,
                geometry.query_heads,
                geometry.query_count,
                geometry.head_dim,
            ],
            inputs.queries.dtype(),
        );
        let outputs = runtime.apply_metal_kernel(
            &self.prefill_sdpa,
            &[
                &prepared_queries,
                inputs.key_slab,
                inputs.value_slab,
                &context_offset_array,
                &scale_array,
            ],
            &[output_spec],
            [
                q_tiles * SIMD_WIDTH,
                geometry.kv_heads * geometry.gqa_ratio,
                1,
            ],
            [SIMD_WIDTH, geometry.gqa_ratio, 1],
            &[
                kernel_template::dtype("T", inputs.queries.dtype()),
                kernel_template::integer("GQA_RATIO", geometry.gqa_ratio),
                kernel_template::integer("D", geometry.head_dim),
                kernel_template::integer("KV_FORMAT", inputs.kv_format.metal_format_id()),
                kernel_template::integer(
                    "INVERSE_HADAMARD",
                    i32::from(inputs.kv_format.uses_hadamard_rotation()),
                ),
            ],
        )?;
        first_output(outputs, "quantized_kv_prefill_sdpa")
    }

    /// Merges shared-prefix and ancestor-tail chunk partials in exact chunk
    /// order with optional fused inverse `FWHT-D`.
    pub fn merge_partials(
        &self,
        runtime: &MlxRuntime,
        inputs: &QuantizedKvMergeInputs<'_>,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let query_heads = inputs.kv_heads * inputs.gqa_ratio;
        let vector_count = inputs.query_count * inputs.gqa_ratio;
        let output_spec = MlxMetalKernelOutput::new(
            vec![1, query_heads, inputs.query_count, inputs.head_dim],
            inputs.output_dtype,
        );
        let outputs = runtime.apply_metal_kernel(
            &self.attention_merge,
            &[
                inputs.prefix_out,
                inputs.prefix_m,
                inputs.prefix_l,
                inputs.tail_out,
                inputs.tail_m,
                inputs.tail_l,
                inputs.context_length_input,
                inputs.chain_lengths,
                inputs.prefix_chunk_count_input,
            ],
            &[output_spec],
            [vector_count * SIMD_WIDTH, inputs.kv_heads, 1],
            [SIMD_WIDTH, 1, 1],
            &[
                kernel_template::dtype("T", inputs.output_dtype),
                kernel_template::integer("QUERY_GROUP", inputs.gqa_ratio),
                kernel_template::integer("D", inputs.head_dim),
                kernel_template::integer("CHUNK_KEYS", inputs.chunk_width),
                kernel_template::integer("INVERSE_HADAMARD", i32::from(inputs.inverse_hadamard)),
            ],
        )?;
        first_output(outputs, "quantized_kv_attention_merge")
    }

    pub(in crate::qwen3_5_core::model_math) fn maybe_rotate_queries(
        &self,
        runtime: &MlxRuntime,
        queries: &MlxArray,
        kv_format: AstroDecoderStateCacheKvFormat,
    ) -> Result<MlxArray, MlxRuntimeError> {
        if kv_format.uses_hadamard_rotation() {
            self.hadamard_rotate_heads(runtime, queries)
        } else {
            Ok(queries.retain()?)
        }
    }

    pub(in crate::qwen3_5_core::model_math) fn prefix_attention_partials_kernel(
        &self,
    ) -> &MlxMetalKernel {
        &self.prefix_attention_partials
    }

    pub(in crate::qwen3_5_core::model_math) fn tree_attention_partials_kernel(
        &self,
    ) -> &MlxMetalKernel {
        &self.tree_attention_partials
    }
}

pub(in crate::qwen3_5_core::model_math) struct AttentionGeometry {
    pub(in crate::qwen3_5_core::model_math) query_heads: i32,
    pub(in crate::qwen3_5_core::model_math) kv_heads: i32,
    pub(in crate::qwen3_5_core::model_math) gqa_ratio: i32,
    pub(in crate::qwen3_5_core::model_math) query_count: i32,
    pub(in crate::qwen3_5_core::model_math) head_dim: i32,
    pub(in crate::qwen3_5_core::model_math) slab_capacity: i32,
}

fn validate_4d_float_tensor(
    tensor: &MlxArray,
    operation: &'static str,
) -> Result<Vec<i32>, MlxRuntimeError> {
    let shape = tensor.shape();
    let dtype_ok = matches!(
        tensor.dtype(),
        MlxDtype::BFloat16 | MlxDtype::Float16 | MlxDtype::Float32
    );
    if !dtype_ok
        || shape.len() != 4
        || shape[0] != 1
        || shape[1] <= 0
        || shape[2] <= 0
        || shape[3] <= 0
    {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation,
            description: "expected non-empty rank-4 [1, H, T, D] float tensor".to_owned(),
        });
    }
    Ok(shape)
}

fn validated_packed_stride(
    kv_format: AstroDecoderStateCacheKvFormat,
    head_dim: i32,
    is_value: bool,
) -> Result<usize, MlxRuntimeError> {
    if !kv_format.is_quantized() || head_dim <= 0 {
        return Err(quantized_kv_error(
            "quantized KV kernels require a quantized format and positive head_dim",
        ));
    }
    let stride = if is_value {
        kv_format.packed_value_bytes_per_head(head_dim as usize, 2)
    } else {
        kv_format.packed_key_bytes_per_head(head_dim as usize, 2)
    };
    stride.ok_or_else(|| quantized_kv_error("unsupported head_dim for quantized KV format"))
}

pub(in crate::qwen3_5_core::model_math) fn validate_attention_geometry(
    inputs: &QuantizedKvAttentionInputs<'_>,
) -> Result<AttentionGeometry, MlxRuntimeError> {
    let q_shape = validate_4d_float_tensor(inputs.queries, "quantized_kv_attention")?;
    let k_shape = inputs.key_slab.shape();
    let v_shape = inputs.value_slab.shape();
    let expected_k_bytes = validated_packed_stride(inputs.kv_format, q_shape[3], false)? as i32;
    let expected_v_bytes = validated_packed_stride(inputs.kv_format, q_shape[3], true)? as i32;
    if !slabs_match_geometry(
        inputs,
        &q_shape,
        (&k_shape, &v_shape),
        (expected_k_bytes, expected_v_bytes),
    ) {
        return Err(quantized_kv_error(
            "quantized KV slabs or query geometry do not match the active KV format",
        ));
    }
    Ok(AttentionGeometry {
        query_heads: q_shape[1],
        kv_heads: k_shape[1],
        gqa_ratio: q_shape[1] / k_shape[1],
        query_count: q_shape[2],
        head_dim: q_shape[3],
        slab_capacity: k_shape[2],
    })
}

fn slabs_match_geometry(
    inputs: &QuantizedKvAttentionInputs<'_>,
    q_shape: &[i32],
    (k_shape, v_shape): (&[i32], &[i32]),
    (expected_k_bytes, expected_v_bytes): (i32, i32),
) -> bool {
    let dtypes_and_ranks = inputs.key_slab.dtype() == MlxDtype::UInt8
        && inputs.value_slab.dtype() == MlxDtype::UInt8
        && k_shape.len() == 4
        && v_shape.len() == 4
        && k_shape[0] == 1
        && v_shape[0] == 1;
    if !dtypes_and_ranks {
        return false;
    }
    k_shape[1] == v_shape[1]
        && k_shape[1] > 0
        && k_shape[2] == v_shape[2]
        && k_shape[3] == expected_k_bytes
        && v_shape[3] == expected_v_bytes
        && q_shape[1] % k_shape[1] == 0
        && inputs.context_length >= 0
}

fn first_output(
    outputs: Vec<MlxArray>,
    operation: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation,
            description: "Metal kernel returned no output array".to_owned(),
        })
}

pub(in crate::qwen3_5_core::model_math) fn quantized_kv_error(
    description: &'static str,
) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "run quantized KV attention kernel",
        description: description.to_owned(),
    }
}

#[cfg(test)]
#[path = "quantized_kv_attention_tests.rs"]
mod quantized_kv_attention_tests;

#[cfg(test)]
#[path = "quantized_kv_attention_validation_tests.rs"]
mod quantized_kv_attention_validation_tests;
