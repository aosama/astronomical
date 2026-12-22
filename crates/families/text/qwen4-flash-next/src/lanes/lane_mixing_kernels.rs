//! Fused Metal kernels for Flash-Next and Qwen4's lane mixers, grouped RMS
//! norms, linear-attention sigmoid output gates, and dilated depthwise n-gram
//! convolutions.
//!
//! A Flash-Next or Qwen4 reply token evaluates thousands of small GPU
//! primitives, and small element-wise chains pay fixed launch and intermediate
//! bandwidth costs on both decode and prefill (`cargo measure
//! primitive-dispatch-cost`). These ten kernels replace multi-primitive
//! chains with one launch each:
//!
//! - the mix gate, `silu(x / lanes)`: 5 primitives;
//! - the write-back weights, `2 * sigmoid(x / lanes)`: 7 primitives;
//! - the write-back itself, `lanes + block * weight`: 8 primitives;
//! - the fused prefill write-back + grouped RMS norm (`Q > 16`, issue #3101):
//!   eliminates the intermediate `[1, T, L * H]` device-memory round-trip;
//! - the lane read, `mean_l(sigmoid(w) * normalized)`: 5 primitives and two
//!   `[1, rows, L * H]` intermediate buffers;
//! - the float32 grouped RMS norm: vectorized single-pass SIMD reduction;
//! - the float32 sigmoid output gate: 5 primitives and float32 intermediates;
//! - the dilated depthwise conv1d + SiLU (`groups == channels`): replaces
//!   MLX's general grouped `conv1d` fallback and SiLU launch;
//! - the Layer-1 PLE n-gram lane gate + value broadcast (`#3175`): 10 primitives;
//! - the sparse-attention indexer scorer and threadgroup-bitset mask builder.
//!
//! Each rounds to bfloat16 where the composed steps do, copying MLX's exact
//! `Sigmoid::operator()` (`metal/kernels/unary_ops.h`) so sigmoid rounding
//! matches bit for bit. The kernels are enabled only after the model proves
//! them against the composed steps on this GPU (`enable_fused_lane_mixing`).
//! The Metal sources live under `metal/astro_family_qwen4_flash_next_*.metal`.

use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_declaration::{declare_metal_kernel, float_define};
use model_primitives::metal_kernel_template::{
    dtype as dtype_template_argument, integer as integer_template_argument,
};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_DILATED_DEPTHWISE_CONV1D_SILU,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_GROUPED_RMS_NORM,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_PREFILL_WRITE_NORM,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_INDEXER_BLOCK_SCORES,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_LANE_MIXING_GATE, ASTRO_FAMILY_QWEN4_FLASH_NEXT_LANE_MIXING_READ,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_LANE_MIXING_WRITE_BACK,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_PRECISE_SIGMOID_GATE,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_ATTENTION_MASK,
};

/// Threads a threadgroup: one SIMD group's worth for tiny gate kernels, or up
/// to 256 for wide bandwidth-bound elementwise kernels on prefill.
const THREADS_A_GROUP: i32 = 32;
const WIDE_THREADS_A_GROUP: i32 = 256;
const SPARSE_MASK_THREADS_A_GROUP: i32 = 256;
const MAX_SPARSE_MASK_BITSET_WORDS: i32 = 512;

/// What a gate kernel computes from `x / lanes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateKind {
    /// `silu`: the lane read's mix.
    Silu = 0,
    /// Twice the sigmoid: how much of a block's output a lane receives.
    TwiceSigmoid = 1,
}

/// The fused kernels of one model's lane mixers, norms, and sparse attention.
#[derive(Debug)]
pub struct LaneMixingKernels {
    gate: MlxMetalKernel,
    read_lanes: MlxMetalKernel,
    write_back: MlxMetalKernel,
    hc_prefill_write_norm: MlxMetalKernel,
    grouped_rms_norm: MlxMetalKernel,
    precise_sigmoid_gate: MlxMetalKernel,
    dilated_depthwise_conv1d_silu: MlxMetalKernel,
    indexer_block_scores: MlxMetalKernel,
    sparse_attention_mask: MlxMetalKernel,
    pub(crate) ngram_lane_gate: super::super::ngram_lane_gate_kernel::NgramLaneGateKernel,
    rms_norm_epsilon_bits: u32,
}

impl LaneMixingKernels {
    /// Declares the kernels for a model with `lane_count` residual lanes and
    /// `rms_norm_epsilon`, or `None` when one over the lane count is not a
    /// bfloat16 value the source can state exactly.
    pub fn declare(
        lane_count: i32,
        rms_norm_epsilon: f32,
    ) -> Result<Option<Self>, MlxRuntimeError> {
        if lane_count <= 0 || lane_count.count_ones() != 1 {
            return Ok(None);
        }
        let (gate, read_lanes, write_back) = declare_core_lane_kernels(lane_count)?;
        let [
            grouped_rms_norm,
            hc_prefill_write_norm,
            precise_sigmoid_gate,
            dilated_depthwise_conv1d_silu,
            indexer_block_scores,
            sparse_attention_mask,
        ] = declare_auxiliary_qwen4_kernels(rms_norm_epsilon)?;
        Ok(Some(Self {
            gate,
            read_lanes,
            write_back,
            hc_prefill_write_norm,
            grouped_rms_norm,
            precise_sigmoid_gate,
            dilated_depthwise_conv1d_silu,
            indexer_block_scores,
            sparse_attention_mask,
            ngram_lane_gate: super::super::ngram_lane_gate_kernel::NgramLaneGateKernel::declare()?,
            rms_norm_epsilon_bits: rms_norm_epsilon.to_bits(),
        }))
    }

    /// `silu(projected_down / lanes)`, `[1, rows, width]` bfloat16.
    pub fn mix_gate(
        &self,
        runtime: &MlxRuntime,
        projected_down: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.gate_of(runtime, projected_down, GateKind::Silu)
    }

    /// `2 * sigmoid(scores / lanes)`, `[1, rows, lanes]` bfloat16.
    pub fn write_back_weights(
        &self,
        runtime: &MlxRuntime,
        scores: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        self.gate_of(runtime, scores, GateKind::TwiceSigmoid)
    }

    fn gate_of(
        &self,
        runtime: &MlxRuntime,
        gate_input: &MlxArray,
        gate_kind: GateKind,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let input_shape = gate_input.shape();
        let [_, row_count, width] = rank_three(&input_shape)?;
        let outputs = runtime.apply_metal_kernel(
            &self.gate,
            &[gate_input],
            &[MlxMetalKernelOutput::new(
                input_shape.clone(),
                MlxDtype::BFloat16,
            )],
            [width, row_count, 1],
            [width.min(THREADS_A_GROUP), 1, 1],
            &[
                bfloat16_template_argument(),
                integer_template_argument("W", width),
                integer_template_argument("KIND", gate_kind as i32),
            ],
        )?;
        only_output(outputs)
    }

    /// `mean_l(sigmoid(raw_weights[r, l, h]) * normalized[r, l, h])` in one
    /// launch, taking `[1, rows, lanes * hidden]` bfloat16 operands and
    /// producing `[1, rows, hidden]` bfloat16 without intermediate writes.
    pub fn read_lanes(
        &self,
        runtime: &MlxRuntime,
        raw_weights: &MlxArray,
        normalized: &MlxArray,
        lane_count: i32,
        hidden_width: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let [_, row_count, lanes_width] = rank_three(&raw_weights.shape())?;
        if normalized.shape() != raw_weights.shape() || lane_count * hidden_width != lanes_width {
            return Err(lane_mixing_error(
                "lane-mixing read operands must match [1, rows, lanes * hidden]",
            ));
        }
        let vector_width = if hidden_width % 4 == 0 { 4 } else { 1 };
        let grid_width = hidden_width / vector_width;
        let outputs = runtime.apply_metal_kernel(
            &self.read_lanes,
            &[raw_weights, normalized],
            &[MlxMetalKernelOutput::new(
                vec![1, row_count, hidden_width],
                MlxDtype::BFloat16,
            )],
            [grid_width, row_count, 1],
            [grid_width.min(WIDE_THREADS_A_GROUP), 1, 1],
            &[
                bfloat16_template_argument(),
                integer_template_argument("H", hidden_width),
                integer_template_argument("L", lane_count),
                integer_template_argument("VEC", vector_width),
            ],
        )?;
        only_output(outputs)
    }

    /// Single-pass float32 grouped RMS norm over every `group_width` features
    /// of the last axis, returning `Ok(None)` when dtype/epsilon fall outside
    /// this kernel's proven contract.
    pub fn grouped_rms_norm(
        &self,
        runtime: &MlxRuntime,
        norm_input: &MlxArray,
        norm_scale: &MlxArray,
        group_width: i32,
        epsilon: f32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        if norm_input.dtype() != MlxDtype::BFloat16
            || norm_scale.dtype() != MlxDtype::Float32
            || epsilon.to_bits() != self.rms_norm_epsilon_bits
        {
            return Ok(None);
        }
        let input_shape = norm_input.shape();
        if input_shape.len() < 2 {
            return Ok(None);
        }
        let last_axis_width = *input_shape.last().unwrap_or(&0);
        if group_width <= 0 || last_axis_width <= 0 || last_axis_width % group_width != 0 {
            return Ok(None);
        }
        let group_count = last_axis_width / group_width;
        let row_count = input_shape[..input_shape.len() - 1]
            .iter()
            .try_fold(1_i32, |product, &dimension| product.checked_mul(dimension))
            .unwrap_or(0);
        if row_count <= 0 {
            return Ok(None);
        }
        let threadgroup_size = grouped_rms_norm_threadgroup_size(group_width);
        let outputs = runtime.apply_metal_kernel(
            &self.grouped_rms_norm,
            &[norm_input, norm_scale],
            &[MlxMetalKernelOutput::new(
                input_shape.clone(),
                MlxDtype::BFloat16,
            )],
            [threadgroup_size, group_count, row_count],
            [threadgroup_size, 1, 1],
            &[
                bfloat16_template_argument(),
                integer_template_argument("D", group_width),
                integer_template_argument("G", group_count),
                integer_template_argument("TG", threadgroup_size),
            ],
        )?;
        Ok(Some(only_output(outputs)?))
    }

    /// `bfloat16(float32(normalized_output) * sigmoid(float32(output_gate)))`
    /// in one launch, avoiding float32 intermediate materialization on linear
    /// attention output gates.
    pub fn precise_sigmoid_gate(
        &self,
        runtime: &MlxRuntime,
        normalized_output: &MlxArray,
        output_gate: &MlxArray,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let input_shape = normalized_output.shape();
        if normalized_output.dtype() != MlxDtype::BFloat16
            || output_gate.dtype() != MlxDtype::BFloat16
            || output_gate.shape() != input_shape
            || input_shape.is_empty()
        {
            return Ok(None);
        }
        let total_elements = input_shape
            .iter()
            .try_fold(1_i32, |product, &dimension| product.checked_mul(dimension))
            .unwrap_or(0);
        if total_elements <= 0 {
            return Ok(None);
        }
        // Dispatch a flat 1D grid so narrow last axes like [B, T, 32, 128]
        // still fill full 256-thread threadgroups instead of 32-thread groups.
        let vector_width = if total_elements % 4 == 0 { 4 } else { 1 };
        let grid_width = total_elements / vector_width;
        let outputs = runtime.apply_metal_kernel(
            &self.precise_sigmoid_gate,
            &[normalized_output, output_gate],
            &[MlxMetalKernelOutput::new(input_shape, MlxDtype::BFloat16)],
            [grid_width, 1, 1],
            [grid_width.min(WIDE_THREADS_A_GROUP), 1, 1],
            &[
                bfloat16_template_argument(),
                integer_template_argument("VEC", vector_width),
            ],
        )?;
        Ok(Some(only_output(outputs)?))
    }

    /// Causal dilated depthwise 1D convolution + SiLU in one launch,
    /// replacing MLX's general conv1d fallback when `groups == channels`.
    pub fn dilated_depthwise_conv1d_silu(
        &self,
        runtime: &MlxRuntime,
        conv_input: &MlxArray,
        conv_weight: &MlxArray,
        dilation: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let input_shape = conv_input.shape();
        let weight_shape = conv_weight.shape();
        if conv_input.dtype() != MlxDtype::BFloat16
            || conv_weight.dtype() != MlxDtype::BFloat16
            || dilation <= 0
        {
            return Ok(None);
        }
        let ([1, input_length, channel_count], [weight_channels, kernel_size, 1]) =
            (input_shape.as_slice(), weight_shape.as_slice())
        else {
            return Ok(None);
        };
        let output_length = input_length - (kernel_size - 1) * dilation;
        if *channel_count <= 0
            || *weight_channels != *channel_count
            || *kernel_size <= 0
            || output_length <= 0
        {
            return Ok(None);
        }
        let outputs = runtime.apply_metal_kernel(
            &self.dilated_depthwise_conv1d_silu,
            &[conv_input, conv_weight],
            &[MlxMetalKernelOutput::new(
                vec![1, output_length, *channel_count],
                MlxDtype::BFloat16,
            )],
            [*channel_count, output_length, 1],
            [(*channel_count).min(THREADS_A_GROUP), 1, 1],
            &[
                bfloat16_template_argument(),
                integer_template_argument("C", *channel_count),
                integer_template_argument("K", *kernel_size),
                integer_template_argument("DIL", dilation),
            ],
        )?;
        Ok(Some(only_output(outputs)?))
    }

    /// `lanes + block_output * lane_weights`, each lane taking its own
    /// weight: `lanes` is `[1, rows, lanes * hidden]`, `block_output`
    /// `[1, rows, hidden]` and `lane_weights` `[1, rows, lanes]`.
    pub fn write_back(
        &self,
        runtime: &MlxRuntime,
        lanes: &MlxArray,
        block_output: &MlxArray,
        lane_weights: &MlxArray,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let lanes_shape = lanes.shape();
        let [_, row_count, lanes_width] = rank_three(&lanes_shape)?;
        let [_, _, hidden_width] = rank_three(&block_output.shape())?;
        let [_, _, lane_count] = rank_three(&lane_weights.shape())?;
        if lane_count * hidden_width != lanes_width {
            return Err(lane_mixing_error(
                "the lanes must be as wide as the lane count times the block output",
            ));
        }
        let vector_width = if hidden_width % 4 == 0 { 4 } else { 1 };
        let grid_width = lanes_width / vector_width;
        let outputs = runtime.apply_metal_kernel(
            &self.write_back,
            &[lanes, block_output, lane_weights],
            &[MlxMetalKernelOutput::new(
                lanes_shape.clone(),
                MlxDtype::BFloat16,
            )],
            [grid_width, row_count, 1],
            [grid_width.min(WIDE_THREADS_A_GROUP), 1, 1],
            &[
                bfloat16_template_argument(),
                integer_template_argument("H", hidden_width),
                integer_template_argument("L", lane_count),
                integer_template_argument("VEC", vector_width),
            ],
        )?;
        only_output(outputs)
    }

    /// Fused prefill residual write-back + next-block grouped float32 RMS norm
    /// in one launch, returning `(written_lanes, norm_output)` (`[1, rows, L*H]`)
    /// without writing and re-reading the intermediate residual lanes.
    #[allow(clippy::too_many_arguments)]
    pub fn write_back_and_grouped_rms_norm(
        &self,
        runtime: &MlxRuntime,
        lanes: &MlxArray,
        block_output: &MlxArray,
        lane_weights: &MlxArray,
        norm_scale: &MlxArray,
        epsilon: f32,
    ) -> Result<Option<(MlxArray, MlxArray)>, MlxRuntimeError> {
        let Some((row_count, hidden_width, lane_count, lanes_shape)) =
            validated_write_norm_geometry(
                lanes,
                block_output,
                lane_weights,
                norm_scale,
                epsilon,
                self.rms_norm_epsilon_bits,
            )
        else {
            return Ok(None);
        };
        let vector_width = if hidden_width % 4 == 0 { 4 } else { 1 };
        let threadgroup_size = grouped_rms_norm_threadgroup_size(hidden_width);
        let outputs = runtime.apply_metal_kernel(
            &self.hc_prefill_write_norm,
            &[lanes, block_output, lane_weights, norm_scale],
            &[
                MlxMetalKernelOutput::new(lanes_shape.clone(), MlxDtype::BFloat16),
                MlxMetalKernelOutput::new(lanes_shape, MlxDtype::BFloat16),
            ],
            [threadgroup_size, lane_count, row_count],
            [threadgroup_size, 1, 1],
            &[
                bfloat16_template_argument(),
                integer_template_argument("H", hidden_width),
                integer_template_argument("L", lane_count),
                integer_template_argument("TG", threadgroup_size),
                integer_template_argument("VEC", vector_width),
            ],
        )?;
        let mut output_iter = outputs.into_iter();
        let written_lanes = output_iter
            .next()
            .ok_or_else(|| lane_mixing_error("hc_prefill_write_norm returned no written_lanes"))?;
        let norm_output = output_iter
            .next()
            .ok_or_else(|| lane_mixing_error("hc_prefill_write_norm returned no norm_output"))?;
        Ok(Some((written_lanes, norm_output)))
    }

    /// Fused `sum_h(max(products[h, q, b], 0)) * inv_sqrt_d` with `-inf` for
    /// incomplete blocks (`b >= complete_counts[q]`), returning `[1, Q, B]` f32.
    pub fn indexer_block_scores(
        &self,
        runtime: &MlxRuntime,
        products: &MlxArray,
        complete_counts: &MlxArray,
        inv_sqrt_head_dim: f32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let products_shape = products.shape();
        if products.dtype() != MlxDtype::Float32 || complete_counts.dtype() != MlxDtype::Int32 {
            return Ok(None);
        }
        let [1, head_count, query_count, block_count] = products_shape.as_slice() else {
            return Ok(None);
        };
        if *head_count <= 0 || *query_count <= 0 || *block_count <= 0 {
            return Ok(None);
        }
        let scale_scalar = runtime.array_from_f32(&[inv_sqrt_head_dim], &[])?;
        let outputs = runtime.apply_metal_kernel(
            &self.indexer_block_scores,
            &[products, complete_counts, &scale_scalar],
            &[MlxMetalKernelOutput::new(
                vec![1, *query_count, *block_count],
                MlxDtype::Float32,
            )],
            [*block_count, *query_count, 1],
            [(*block_count).min(WIDE_THREADS_A_GROUP), 1, 1],
            &[
                integer_template_argument("H_IDX", *head_count),
                integer_template_argument("Q", *query_count),
                integer_template_argument("B", *block_count),
            ],
        )?;
        Ok(Some(only_output(outputs)?))
    }

    /// Fused threadgroup-bitset boolean mask `[1, 1, Q, key_count]` built
    /// directly from `kept_blocks [1, Q, KEPT]` uint32, returning `Ok(None)`
    /// when context exceeds the bitset capacity (65,536 tokens at ratio 4).
    pub fn sparse_attention_mask(
        &self,
        runtime: &MlxRuntime,
        kept_blocks: &MlxArray,
        past_token_count: i32,
        key_count: i32,
        compress_ratio: i32,
    ) -> Result<Option<MlxArray>, MlxRuntimeError> {
        let kept_shape = kept_blocks.shape();
        if kept_blocks.dtype() != MlxDtype::UInt32 || compress_ratio <= 0 || key_count <= 0 {
            return Ok(None);
        }
        let [1, query_count, kept_block_count] = kept_shape.as_slice() else {
            return Ok(None);
        };
        if *query_count <= 0
            || *kept_block_count <= 0
            || past_token_count < 0
            || past_token_count
                .checked_add(*query_count)
                .is_none_or(|query_end| query_end > key_count)
        {
            return Ok(None);
        }
        let Some(bitset_words) = sparse_mask_bitset_words(key_count, compress_ratio) else {
            return Ok(None);
        };
        let past_scalar = runtime.array_from_i32(&[past_token_count], &[])?;
        let key_count_scalar = runtime.array_from_i32(&[key_count], &[])?;
        let outputs = runtime.apply_metal_kernel(
            &self.sparse_attention_mask,
            &[kept_blocks, &past_scalar, &key_count_scalar],
            &[MlxMetalKernelOutput::new(
                vec![1, 1, *query_count, key_count],
                MlxDtype::Bool,
            )],
            [SPARSE_MASK_THREADS_A_GROUP, *query_count, 1],
            [SPARSE_MASK_THREADS_A_GROUP, 1, 1],
            &[
                integer_template_argument("KEPT", *kept_block_count),
                integer_template_argument("COMPRESS", compress_ratio),
                integer_template_argument("BITSET_WORDS", bitset_words),
            ],
        )?;
        Ok(Some(only_output(outputs)?))
    }
}

/// Whether every operand is the one dtype the kernels are proven for.
#[must_use]
pub fn are_all_bfloat16(operands: &[&MlxArray]) -> bool {
    let mut are_bfloat16 = true;
    for operand in operands {
        are_bfloat16 &= operand.dtype() == MlxDtype::BFloat16;
    }
    are_bfloat16
}

fn rank_three(shape: &[i32]) -> Result<[i32; 3], MlxRuntimeError> {
    match shape {
        [1, row_count, width] if *row_count > 0 && *width > 0 => Ok([1, *row_count, *width]),
        _ => Err(lane_mixing_error(
            "a lane-mixing kernel takes [1, rows, width] operands",
        )),
    }
}

fn only_output(mut outputs: Vec<MlxArray>) -> Result<MlxArray, MlxRuntimeError> {
    outputs
        .pop()
        .ok_or_else(|| lane_mixing_error("a lane-mixing kernel returned no output"))
}

fn bfloat16_template_argument() -> MlxMetalKernelTemplateArgument {
    dtype_template_argument("T", MlxDtype::BFloat16)
}

fn declare_core_lane_kernels(
    lane_count: i32,
) -> Result<(MlxMetalKernel, MlxMetalKernel, MlxMetalKernel), MlxRuntimeError> {
    Ok((
        declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_FLASH_NEXT_LANE_MIXING_GATE,
            &[float_define("INVERSE_LANE_COUNT", 1.0 / lane_count as f32)],
        )?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_LANE_MIXING_READ, &[])?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_LANE_MIXING_WRITE_BACK, &[])?,
    ))
}

fn declare_auxiliary_qwen4_kernels(
    rms_norm_epsilon: f32,
) -> Result<[MlxMetalKernel; 6], MlxRuntimeError> {
    let epsilon_define = [float_define("EPSILON", rms_norm_epsilon)];
    Ok([
        declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_FLASH_NEXT_GROUPED_RMS_NORM,
            &epsilon_define,
        )?,
        declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_PREFILL_WRITE_NORM,
            &epsilon_define,
        )?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_PRECISE_SIGMOID_GATE, &[])?,
        declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_FLASH_NEXT_DILATED_DEPTHWISE_CONV1D_SILU,
            &[],
        )?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_INDEXER_BLOCK_SCORES, &[])?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_SPARSE_ATTENTION_MASK, &[])?,
    ])
}

/// Uses a single 32-lane simdgroup (zero barriers) for narrow vectorized widths
/// (`<= 256`, e.g., Q/K norms of 128 or 256 where each lane holds 1-2 `vec4`s)
/// and 256 threads for wide residual lanes (`2048`/`2560`).
fn grouped_rms_norm_threadgroup_size(group_width: i32) -> i32 {
    if group_width > 256 {
        256
    } else if group_width % 4 == 0 {
        32
    } else if group_width >= 128 {
        128
    } else {
        32
    }
}

fn validated_write_norm_geometry(
    lanes: &MlxArray,
    block_output: &MlxArray,
    lane_weights: &MlxArray,
    norm_scale: &MlxArray,
    epsilon: f32,
    expected_epsilon_bits: u32,
) -> Option<(i32, i32, i32, Vec<i32>)> {
    if !are_all_bfloat16(&[lanes, block_output, lane_weights])
        || norm_scale.dtype() != MlxDtype::Float32
        || epsilon.to_bits() != expected_epsilon_bits
    {
        return None;
    }
    let lanes_shape = lanes.shape();
    let block_shape = block_output.shape();
    let weights_shape = lane_weights.shape();
    let scale_shape = norm_scale.shape();
    let ([1, row_count, lanes_width], [1, block_rows, hidden_width], [1, weight_rows, lane_count]) = (
        lanes_shape.as_slice(),
        block_shape.as_slice(),
        weights_shape.as_slice(),
    ) else {
        return None;
    };
    let valid = *row_count > 0
        && *block_rows == *row_count
        && *weight_rows == *row_count
        && *hidden_width > 0
        && *lane_count > 0
        && lane_count.checked_mul(*hidden_width) == Some(*lanes_width)
        && scale_shape.as_slice() == [*lanes_width];
    valid.then_some((*row_count, *hidden_width, *lane_count, lanes_shape))
}

fn sparse_mask_bitset_words(key_count: i32, compress_ratio: i32) -> Option<i32> {
    if key_count <= 0 || compress_ratio <= 0 {
        return None;
    }
    let total_blocks = key_count / compress_ratio;
    let words_needed = (total_blocks + 31) / 32;
    if words_needed <= 64 {
        Some(64)
    } else if words_needed <= 256 {
        Some(256)
    } else if words_needed <= MAX_SPARSE_MASK_BITSET_WORDS {
        Some(MAX_SPARSE_MASK_BITSET_WORDS)
    } else {
        None
    }
}

fn lane_mixing_error(description: &'static str) -> MlxRuntimeError {
    MlxRuntimeError::RuntimeOperation {
        operation: "apply a fused lane-mixing kernel",
        description: description.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::{grouped_rms_norm_threadgroup_size, sparse_mask_bitset_words};

    #[test]
    fn should_select_smallest_bitset_tier_and_reject_out_of_range_context() {
        assert_eq!(sparse_mask_bitset_words(4_096, 4), Some(64));
        assert_eq!(sparse_mask_bitset_words(8_192, 4), Some(64));
        assert_eq!(sparse_mask_bitset_words(8_196, 4), Some(256));
        assert_eq!(sparse_mask_bitset_words(32_768, 4), Some(256));
        assert_eq!(sparse_mask_bitset_words(65_536, 4), Some(512));
        assert_eq!(sparse_mask_bitset_words(65_540, 4), None);
        assert_eq!(sparse_mask_bitset_words(0, 4), None);
        assert_eq!(sparse_mask_bitset_words(4_096, 0), None);
    }

    #[test]
    fn should_choose_zero_barrier_simdgroup_for_narrow_vectorized_rms_norm_widths() {
        assert_eq!(grouped_rms_norm_threadgroup_size(128), 32);
        assert_eq!(grouped_rms_norm_threadgroup_size(256), 32);
        assert_eq!(grouped_rms_norm_threadgroup_size(5), 32);
        assert_eq!(grouped_rms_norm_threadgroup_size(129), 128);
        assert_eq!(grouped_rms_norm_threadgroup_size(2_048), 256);
        assert_eq!(grouped_rms_norm_threadgroup_size(2_560), 256);
    }
}
