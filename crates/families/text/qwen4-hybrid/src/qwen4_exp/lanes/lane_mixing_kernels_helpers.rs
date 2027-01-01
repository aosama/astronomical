//! Kernel declaration, geometry validation, and bitset sizing helpers for
//! [`super::lane_mixing_kernels::LaneMixingKernels`].

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelTemplateArgument};
use model_primitives::metal_kernel_declaration::{declare_metal_kernel, float_define};
use model_primitives::metal_kernel_template::dtype as dtype_template_argument;
use runtime_integration::MlxRuntimeError;

use super::lane_mixing_kernels::are_all_bfloat16;
use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_HYBRID_DILATED_DEPTHWISE_CONV1D_SILU,
    ASTRO_FAMILY_QWEN4_HYBRID_GROUPED_RMS_NORM, ASTRO_FAMILY_QWEN4_HYBRID_HC_PREFILL_WRITE_NORM,
    ASTRO_FAMILY_QWEN4_HYBRID_INDEXER_BLOCK_SCORES, ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_GATE,
    ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_READ,
    ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_READ_ANE_TILES,
    ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_WRITE_BACK,
    ASTRO_FAMILY_QWEN4_HYBRID_PRECISE_SIGMOID_GATE,
    ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_ATTENTION_MASK,
};

const MAX_SPARSE_MASK_BITSET_WORDS: i32 = 512;

pub(super) fn rank_three(shape: &[i32]) -> Result<[i32; 3], MlxRuntimeError> {
    match shape {
        [1, row_count, width] if *row_count > 0 && *width > 0 => Ok([1, *row_count, *width]),
        _ => Err(lane_mixing_error(
            "a lane-mixing kernel takes [1, rows, width] operands",
        )),
    }
}

pub(super) fn only_output(mut outputs: Vec<MlxArray>) -> Result<MlxArray, MlxRuntimeError> {
    outputs
        .pop()
        .ok_or_else(|| lane_mixing_error("a lane-mixing kernel returned no output"))
}

pub(super) fn bfloat16_template_argument() -> MlxMetalKernelTemplateArgument {
    dtype_template_argument("T", MlxDtype::BFloat16)
}

pub(super) fn declare_core_lane_kernels(
    lane_count: i32,
) -> Result<
    (
        MlxMetalKernel,
        MlxMetalKernel,
        MlxMetalKernel,
        MlxMetalKernel,
    ),
    MlxRuntimeError,
> {
    Ok((
        declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_GATE,
            &[float_define("INVERSE_LANE_COUNT", 1.0 / lane_count as f32)],
        )?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_READ, &[])?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_READ_ANE_TILES, &[])?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_LANE_MIXING_WRITE_BACK, &[])?,
    ))
}

pub(super) fn declare_auxiliary_qwen4_kernels(
    rms_norm_epsilon: f32,
) -> Result<[MlxMetalKernel; 6], MlxRuntimeError> {
    let epsilon_define = [float_define("EPSILON", rms_norm_epsilon)];
    Ok([
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_GROUPED_RMS_NORM, &epsilon_define)?,
        declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_HC_PREFILL_WRITE_NORM,
            &epsilon_define,
        )?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_PRECISE_SIGMOID_GATE, &[])?,
        declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_HYBRID_DILATED_DEPTHWISE_CONV1D_SILU,
            &[],
        )?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_INDEXER_BLOCK_SCORES, &[])?,
        declare_metal_kernel(&ASTRO_FAMILY_QWEN4_HYBRID_SPARSE_ATTENTION_MASK, &[])?,
    ])
}

/// Uses a single 32-lane simdgroup (zero barriers) for narrow vectorized widths
/// (`<= 256`, e.g., Q/K norms of 128 or 256 where each lane holds 1-2 `vec4`s)
/// and 256 threads for wide residual lanes (`2048`/`2560`).
pub(super) fn grouped_rms_norm_threadgroup_size(group_width: i32) -> i32 {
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

pub(super) fn validated_write_norm_geometry(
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

pub(super) fn sparse_mask_bitset_words(key_count: i32, compress_ratio: i32) -> Option<i32> {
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

pub(super) fn lane_mixing_error(description: &'static str) -> MlxRuntimeError {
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
