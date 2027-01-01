//! GPU startup parity proofs for the Qwen4 / Flash-Next fused Metal kernels.
//!
//! Each fused lane-mixing, grouped norm, dilated depthwise conv1d, sigmoid gate,
//! and sparse-attention indexer/mask kernel is checked against its composed MLX
//! steps on this GPU before serving enables it.

use mlx_bridge::MlxArray;
use runtime_integration::MlxRuntime;
use text_generation::execution_error::TextExecutionError;

use super::super::sparse_attention::composed_masked_block_scores;
use super::centered_norm::grouped_rms_norm;
use super::hyper_connection::{
    composed_dilated_depthwise_conv1d_silu, composed_lane_mix_gate, composed_lane_read,
    composed_lane_write_back_weights, composed_precise_sigmoid_gate, composed_write_back,
};
use super::lane_mixing_kernels::LaneMixingKernels;

/// Rows the proof runs: one reply token and a drafted block's worth.
const PROOF_ROW_COUNTS: [i32; 2] = [1, 4];

/// How far from zero the proof's operands spread, as the standard deviation
/// of their normal draw before the kernels divide by the lane count. A
/// sigmoid built on a different exponential agrees near zero and parts
/// where it saturates, which is how the one-token DeltaNet kernel's use of
/// the fast exponential went unseen (issue #2599): the last spread puts
/// most operands past that point for any lane count the kernels accept.
const PROOF_OPERAND_SPREADS: [f32; 3] = [0.5, 5.0, 160.0];

/// Whether the fused lane-mixing kernels give the composed steps' results
/// bit for bit on this GPU, for a model of `lane_count` lanes of
/// `hidden_width`: what `enable_fused_lane_mixing` decides by, for a
/// contract to assert.
pub fn fused_lane_mixing_matches_the_composed_steps(
    runtime: &MlxRuntime,
    lane_count: i32,
    hidden_width: i32,
) -> Result<bool, TextExecutionError> {
    Ok(proven_lane_mixing_kernels(runtime, lane_count, hidden_width, 1e-6_f32)?.is_some())
}

/// The kernels, when each equals the composed steps bit for bit over
/// random bfloat16 operands of the model's own widths.
pub(super) fn proven_lane_mixing_kernels(
    runtime: &MlxRuntime,
    lane_count: i32,
    hidden_width: i32,
    rms_norm_epsilon: f32,
) -> Result<Option<LaneMixingKernels>, TextExecutionError> {
    let Some(kernels) = LaneMixingKernels::declare(lane_count, rms_norm_epsilon)? else {
        return Ok(None);
    };
    for row_count in PROOF_ROW_COUNTS {
        for operand_spread in PROOF_OPERAND_SPREADS {
            let proof_shape = ProofShape {
                row_count,
                lane_count,
                hidden_width,
                operand_spread,
                rms_norm_epsilon,
            };
            if !kernels_match_the_composed_steps(runtime, &kernels, &proof_shape)? {
                return Ok(None);
            }
        }
    }
    Ok(Some(kernels))
}

impl crate::qwen4_exp::state::model_base_ext::Qwen4ModelMut<'_> {
    /// Declares the fused lane-mixing kernels and turns them on when each
    /// gives the composed steps' result bit for bit on this GPU. Returns
    /// whether they are on; a model without lanes, or a GPU on which a
    /// kernel does not compile or differs, keeps the composed steps.
    pub fn enable_fused_lane_mixing(&mut self) -> bool {
        let Some(architecture) = self.config.qwen4_exp_architecture() else {
            return false;
        };
        let lane_count = architecture.residual_lane_count as i32;
        let hidden_width = self.config.hidden_size() as i32;
        let rms_norm_epsilon = f32::from_bits(self.config.rms_norm_epsilon_bits());
        match proven_lane_mixing_kernels(&self.runtime, lane_count, hidden_width, rms_norm_epsilon)
        {
            Ok(Some(kernels)) => {
                use crate::qwen4_exp::accelerators::FlashNextModelAcceleratorsExt as _;
                self.ensure_flash_next_accelerators_mut()
                    .lane_mixing_kernels = Some(kernels);
                if let Ok(Some(hc_decode)) = super::hc_decode_proof::proven_hc_decode_kernels(
                    &self.runtime,
                    rms_norm_epsilon,
                ) {
                    self.ensure_flash_next_accelerators_mut().hc_decode_kernels = Some(hc_decode);
                }
                self.enable_sparse_attention_kernels();
                true
            }
            Ok(None) => {
                tracing::info!("the fused lane-mixing kernels are not used on this GPU");
                false
            }
            Err(kernel_error) => {
                tracing::info!(%kernel_error, "the fused lane-mixing kernels could not be proven");
                false
            }
        }
    }
}

/// The operand shape one comparison runs at.
struct ProofShape {
    row_count: i32,
    lane_count: i32,
    hidden_width: i32,
    operand_spread: f32,
    rms_norm_epsilon: f32,
}

/// Whether the fused lane-mixing kernels match the composed steps at `proof_shape`.
fn kernels_match_the_composed_steps(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    proof_shape: &ProofShape,
) -> Result<bool, TextExecutionError> {
    let ProofShape {
        row_count,
        lane_count,
        hidden_width,
        operand_spread,
        rms_norm_epsilon,
    } = *proof_shape;
    // A key an operand: one key for all three gave the write-back a block
    // output that was the head of its own lanes.
    let lanes = proof_operand(
        runtime,
        (2_567, operand_spread),
        row_count,
        lane_count * hidden_width,
    )?;
    let raw_lane_weights = proof_operand(
        runtime,
        (2_570, operand_spread),
        row_count,
        lane_count * hidden_width,
    )?;
    if !core_lane_kernels_match_composed(runtime, kernels, &lanes, &raw_lane_weights, proof_shape)?
    {
        return Ok(false);
    }
    auxiliary_kernels_match_composed(
        runtime,
        kernels,
        &lanes,
        &raw_lane_weights,
        hidden_width,
        operand_spread,
        rms_norm_epsilon,
    )
}

fn core_lane_kernels_match_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    lanes: &MlxArray,
    raw_lane_weights: &MlxArray,
    proof_shape: &ProofShape,
) -> Result<bool, TextExecutionError> {
    let ProofShape {
        row_count,
        lane_count,
        hidden_width,
        operand_spread,
        ..
    } = *proof_shape;
    let block_output = proof_operand(runtime, (2_568, operand_spread), row_count, hidden_width)?;
    let scores = proof_operand(runtime, (2_569, operand_spread), row_count, lane_count)?;
    let weights = composed_lane_write_back_weights(runtime, &scores, lane_count)?;
    let fused_and_composed = [
        (
            kernels.mix_gate(runtime, &block_output)?,
            composed_lane_mix_gate(runtime, &block_output, lane_count)?,
        ),
        (
            kernels.write_back_weights(runtime, &scores)?,
            weights.retain()?,
        ),
        (
            kernels.write_back(runtime, lanes, &block_output, &weights)?,
            composed_write_back(runtime, lanes, &block_output, &weights)?,
        ),
        (
            kernels.read_lanes(runtime, raw_lane_weights, lanes, lane_count, hidden_width)?,
            composed_lane_read(runtime, raw_lane_weights, lanes, lane_count, hidden_width)?,
        ),
    ];
    for (fused, composed) in &fused_and_composed {
        if !have_the_same_bits(runtime, fused, composed)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn auxiliary_kernels_match_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    lanes: &MlxArray,
    raw_lane_weights: &MlxArray,
    hidden_width: i32,
    operand_spread: f32,
    rms_norm_epsilon: f32,
) -> Result<bool, TextExecutionError> {
    let norms_match =
        grouped_rms_norm_matches_composed(runtime, kernels, lanes, hidden_width, rms_norm_epsilon)?
            && hc_prefill_write_norm_matches_composed(
                runtime,
                kernels,
                lanes,
                hidden_width,
                operand_spread,
                rms_norm_epsilon,
            )?;
    let gates_and_conv_match =
        precise_sigmoid_gate_matches_composed(runtime, kernels, lanes, raw_lane_weights)?
            && dilated_depthwise_conv1d_silu_matches_composed(
                runtime,
                kernels,
                hidden_width,
                operand_spread,
            )?;
    let sparse_and_tiles_match = sparse_and_ane_tile_kernels_match_composed(
        runtime,
        kernels,
        lanes.shape()[1],
        hidden_width,
        operand_spread,
    )?;
    Ok(norms_match && gates_and_conv_match && sparse_and_tiles_match)
}

fn sparse_and_ane_tile_kernels_match_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    row_count: i32,
    hidden_width: i32,
    operand_spread: f32,
) -> Result<bool, TextExecutionError> {
    Ok(
        ngram_lane_gate_matches_composed(
            runtime,
            kernels,
            row_count,
            hidden_width,
            operand_spread,
        )? && indexer_block_scores_match_composed(runtime, kernels)?
            && sparse_attention_mask_matches_composed(runtime, kernels)?
            && read_lanes_with_ane_tiles_matches_composed(
                runtime,
                kernels,
                hidden_width,
                operand_spread,
            )?,
    )
}

fn read_lanes_with_ane_tiles_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    hidden_width: i32,
    operand_spread: f32,
) -> Result<bool, TextExecutionError> {
    if hidden_width <= 0 || hidden_width % 32 != 0 {
        return Ok(true);
    }
    let lane_count = 4_i32;
    let tile_width = 64_usize;
    // 75 rows = 1 full 64-token ANE tile + 11 uneven trailing tail rows.
    let row_count = 75_i32;
    let raw_weights = proof_bf16_normal(
        runtime,
        &[1, row_count, lane_count * hidden_width],
        operand_spread,
        3_688,
    )?;
    let normalized = proof_bf16_normal(
        runtime,
        &[1, row_count, lane_count * hidden_width],
        operand_spread,
        3_689,
    )?;
    let expected_block_input =
        composed_lane_read(runtime, &raw_weights, &normalized, lane_count, hidden_width)?;
    let leading_expected = runtime.slice(
        &expected_block_input,
        &[0, 0, 0],
        &[1, tile_width as i32, hidden_width],
        &[1, 1, 1],
    )?;
    let transpose_kernels =
        crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels::declare(runtime)?;
    for compute_unit_scale in [false, true] {
        let mode_matches = ane_tile_emission_mode_matches_composed(
            runtime,
            kernels,
            &transpose_kernels,
            (&raw_weights, &normalized),
            (&expected_block_input, &leading_expected),
            (lane_count, hidden_width, tile_width, compute_unit_scale),
        )?;
        if !mode_matches {
            return Ok(false);
        }
    }
    Ok(true)
}

fn ane_tile_emission_mode_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    transpose_kernels: &crate::qwen3_5_core::model_math::mixer_out_channel_major_kernels::MixerOutChannelMajorKernels,
    (raw_weights, normalized): (&MlxArray, &MlxArray),
    (expected_block_input, leading_expected): (&MlxArray, &MlxArray),
    (lane_count, hidden_width, tile_width, compute_unit_scale): (i32, i32, usize, bool),
) -> Result<bool, TextExecutionError> {
    let Some((fused_block_input, pre_tiles)) = kernels.read_lanes_with_ane_tiles(
        runtime,
        raw_weights,
        normalized,
        lane_count,
        hidden_width,
        crate::qwen3_5_core::model::attention::mixer_out_engine::AneTileEmissionSpec {
            tile_token_count: tile_width,
            compute_unit_scale,
        },
    )?
    else {
        return Ok(false);
    };
    let Some((expected_tiles, expected_peaks)) = transpose_kernels
        .try_token_major_to_channel_major_fp16(
            runtime,
            leading_expected,
            tile_width as i32,
            compute_unit_scale,
        )?
    else {
        return Ok(false);
    };
    let arrays_match = have_the_same_bits(runtime, &fused_block_input, expected_block_input)?
        && have_the_same_bits(runtime, &pre_tiles.channel_major_fp16, &expected_tiles)?;
    let peaks_match = optional_arrays_have_same_bits(
        runtime,
        pre_tiles.token_peaks.as_ref(),
        expected_peaks.as_ref(),
    )?;
    Ok(arrays_match && peaks_match)
}

fn optional_arrays_have_same_bits(
    runtime: &MlxRuntime,
    left: Option<&MlxArray>,
    right: Option<&MlxArray>,
) -> Result<bool, TextExecutionError> {
    match (left, right) {
        (Some(lhs), Some(rhs)) => have_the_same_bits(runtime, lhs, rhs),
        (None, None) => Ok(true),
        _ => Ok(false),
    }
}

fn proof_bf16_normal(
    runtime: &MlxRuntime,
    shape: &[i32],
    spread: f32,
    seed: u64,
) -> Result<MlxArray, TextExecutionError> {
    let key = runtime.random_key(seed)?;
    Ok(runtime.random_normal(shape, mlx_bridge::MlxDtype::BFloat16, 0.0, spread, &key)?)
}

fn ngram_lane_gate_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    token_count: i32,
    hidden_width: i32,
    operand_spread: f32,
) -> Result<bool, TextExecutionError> {
    let lane_count = 4_i32;
    let raw_scores = proof_bf16_normal(
        runtime,
        &[1, token_count, lane_count, 1],
        operand_spread * 8.0,
        3_175,
    )?;
    let values = proof_bf16_normal(
        runtime,
        &[1, token_count, hidden_width],
        operand_spread,
        3_176,
    )?;
    let Some(fused) = kernels.ngram_lane_gate.gate_and_modulate(
        runtime,
        &raw_scores,
        &values,
        lane_count,
        hidden_width,
    )?
    else {
        return Ok(false);
    };
    let composed = super::super::ngram_lane_gate_kernel::composed_ngram_lane_gate_values(
        runtime,
        &raw_scores,
        &values,
        lane_count,
        hidden_width,
    )?;
    have_the_same_bits(runtime, &fused, &composed)
}

fn indexer_block_scores_match_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
) -> Result<bool, TextExecutionError> {
    let head_count = 4_i32;
    let query_count = 4_i32;
    let block_count = 6_i32;
    let inverse_sqrt_head_dimension = 128.0_f32.sqrt().recip();
    let products_key = runtime.random_key(2_574)?;
    let products = runtime.random_normal(
        &[1, head_count, query_count, block_count],
        mlx_bridge::MlxDtype::Float32,
        0.0,
        2.0,
        &products_key,
    )?;
    let complete_counts = runtime.array_from_i32(&[2, 3, 4, 5], &[query_count])?;
    let Some(fused_scores) = kernels.indexer_block_scores(
        runtime,
        &products,
        &complete_counts,
        inverse_sqrt_head_dimension,
    )?
    else {
        return Ok(false);
    };
    let composed_scores = composed_masked_block_scores(
        runtime,
        &products,
        &complete_counts,
        query_count,
        block_count,
        inverse_sqrt_head_dimension,
    )?;
    have_the_same_bits(runtime, &fused_scores, &composed_scores)
}

fn sparse_attention_mask_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
) -> Result<bool, TextExecutionError> {
    let query_count = 4_i32;
    let kept_blocks = runtime.array_from_u32(&[0, 1, 0, 2, 1, 3, 2, 4], &[1, query_count, 2])?;
    let Some(fused_mask) = kernels.sparse_attention_mask(runtime, &kept_blocks, 7, 24, 4)? else {
        return Ok(false);
    };
    // Query ends are 8, 9, 10, 11 -> complete_counts 2, 2, 2, 2 (at kept=2: causal).
    // Test again past budget (past=11 -> query_ends 12..15 -> complete_counts 3 > 2).
    let Some(fused_sparse_mask) =
        kernels.sparse_attention_mask(runtime, &kept_blocks, 11, 24, 4)?
    else {
        return Ok(false);
    };
    let expected_causal = expected_sparse_mask_bools(&[0, 1, 0, 2, 1, 3, 2, 4], 4, 2, 7, 24, 4);
    let expected_sparse = expected_sparse_mask_bools(&[0, 1, 0, 2, 1, 3, 2, 4], 4, 2, 11, 24, 4);
    Ok(fused_mask.to_vec_bool()? == expected_causal
        && fused_sparse_mask.to_vec_bool()? == expected_sparse)
}

fn expected_sparse_mask_bools(
    kept_blocks: &[u32],
    query_count: usize,
    kept_per_query: usize,
    past_token_count: usize,
    key_count: usize,
    compress_ratio: usize,
) -> Vec<bool> {
    let mut expected = vec![false; query_count * key_count];
    for query_index in 0..query_count {
        let query_end = past_token_count + query_index + 1;
        let complete_count = query_end / compress_ratio;
        let tail_start = complete_count * compress_ratio;
        let row_kept =
            &kept_blocks[query_index * kept_per_query..(query_index + 1) * kept_per_query];
        for key_index in 0..key_count {
            if key_index < query_end {
                let keep = if complete_count <= kept_per_query || key_index >= tail_start {
                    true
                } else {
                    let block_id = (key_index / compress_ratio) as u32;
                    row_kept.contains(&block_id)
                };
                expected[query_index * key_count + key_index] = keep;
            }
        }
    }
    expected
}

fn precise_sigmoid_gate_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    normalized_output: &MlxArray,
    output_gate: &MlxArray,
) -> Result<bool, TextExecutionError> {
    let Some(fused) = kernels.precise_sigmoid_gate(runtime, normalized_output, output_gate)? else {
        return Ok(false);
    };
    let composed = composed_precise_sigmoid_gate(runtime, normalized_output, output_gate)?;
    have_the_same_bits(runtime, &fused, &composed)
}

fn dilated_depthwise_conv1d_silu_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    channel_count: i32,
    operand_spread: f32,
) -> Result<bool, TextExecutionError> {
    let kernel_size = 4_i32;
    let dilation = 3_i32;
    let output_rows = 4_i32;
    let input_rows = output_rows + (kernel_size - 1) * dilation;
    let conv_input = proof_operand(runtime, (2_572, operand_spread), input_rows, channel_count)?;
    let weight_key = runtime.random_key(2_573)?;
    let conv_weight = runtime.random_normal(
        &[channel_count, kernel_size, 1],
        mlx_bridge::MlxDtype::BFloat16,
        0.0,
        0.5,
        &weight_key,
    )?;
    let Some(fused) =
        kernels.dilated_depthwise_conv1d_silu(runtime, &conv_input, &conv_weight, dilation)?
    else {
        return Ok(false);
    };
    let composed =
        composed_dilated_depthwise_conv1d_silu(runtime, &conv_input, &conv_weight, dilation)?;
    have_within_one_bf16_ulp(runtime, &fused, &composed)
}

/// Verifies `astro_family_qwen4_hybrid_grouped_rms_norm` against the composed
/// float32 norm within one bfloat16 ULP (accounting only for float32
/// reduction-tree associativity across `D` elements).
fn grouped_rms_norm_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    lanes: &MlxArray,
    hidden_width: i32,
    rms_norm_epsilon: f32,
) -> Result<bool, TextExecutionError> {
    let total_width = lanes.shape()[2];
    let scale_key = runtime.random_key(2_571)?;
    let scale = runtime.random_normal(
        &[total_width],
        mlx_bridge::MlxDtype::Float32,
        1.0,
        0.2,
        &scale_key,
    )?;
    let Some(fused) =
        kernels.grouped_rms_norm(runtime, lanes, &scale, hidden_width, rms_norm_epsilon)?
    else {
        return Ok(false);
    };
    let composed = grouped_rms_norm(runtime, lanes, &scale, hidden_width, rms_norm_epsilon)?;
    have_within_one_bf16_ulp(runtime, &fused, &composed)
}

/// Verifies `astro_family_qwen4_hybrid_hc_prefill_write_norm` against separate
/// `composed_write_back` (bit-exact) + `grouped_rms_norm` (within 1 bf16 ULP).
fn hc_prefill_write_norm_matches_composed(
    runtime: &MlxRuntime,
    kernels: &LaneMixingKernels,
    lanes: &MlxArray,
    hidden_width: i32,
    operand_spread: f32,
    rms_norm_epsilon: f32,
) -> Result<bool, TextExecutionError> {
    let lanes_shape = lanes.shape();
    let row_count = lanes_shape[1];
    let total_width = lanes_shape[2];
    let lane_count = total_width / hidden_width;
    let block_output = proof_operand(runtime, (2_575, operand_spread), row_count, hidden_width)?;
    let scores = proof_operand(runtime, (2_576, operand_spread), row_count, lane_count)?;
    let lane_weights = composed_lane_write_back_weights(runtime, &scores, lane_count)?;
    let scale_key = runtime.random_key(2_577)?;
    let scale = runtime.random_normal(
        &[total_width],
        mlx_bridge::MlxDtype::Float32,
        1.0,
        0.2,
        &scale_key,
    )?;
    let Some((fused_written, fused_norm)) = kernels.write_back_and_grouped_rms_norm(
        runtime,
        lanes,
        &block_output,
        &lane_weights,
        &scale,
        rms_norm_epsilon,
    )?
    else {
        return Ok(false);
    };
    let composed_written = composed_write_back(runtime, lanes, &block_output, &lane_weights)?;
    let composed_norm = grouped_rms_norm(
        runtime,
        &composed_written,
        &scale,
        hidden_width,
        rms_norm_epsilon,
    )?;
    Ok(
        have_the_same_bits(runtime, &fused_written, &composed_written)?
            && have_within_one_bf16_ulp(runtime, &fused_norm, &composed_norm)?,
    )
}

type ComparableF32Pair = (Vec<f32>, Vec<f32>);

fn comparable_f32_values(
    runtime: &MlxRuntime,
    left: &MlxArray,
    right: &MlxArray,
) -> Result<Option<ComparableF32Pair>, TextExecutionError> {
    if left.shape() != right.shape() || left.dtype() != right.dtype() {
        return Ok(None);
    }
    let left_values =
        runtime.array_to_vec_f32(&runtime.astype(left, mlx_bridge::MlxDtype::Float32)?)?;
    let right_values =
        runtime.array_to_vec_f32(&runtime.astype(right, mlx_bridge::MlxDtype::Float32)?)?;
    if left_values.len() != right_values.len() {
        return Ok(None);
    }
    Ok(Some((left_values, right_values)))
}

fn have_within_one_bf16_ulp(
    runtime: &MlxRuntime,
    left: &MlxArray,
    right: &MlxArray,
) -> Result<bool, TextExecutionError> {
    let Some((left_values, right_values)) = comparable_f32_values(runtime, left, right)? else {
        return Ok(false);
    };
    for (left_value, right_value) in left_values.iter().zip(&right_values) {
        let left_bf16_bits = (left_value.to_bits() >> 16) as i32;
        let right_bf16_bits = (right_value.to_bits() >> 16) as i32;
        if (left_bf16_bits - right_bf16_bits).abs() > 1 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Random bfloat16 values `[1, rows, width]`, drawn from `key_seed` with
/// the standard deviation `operand_spread`.
fn proof_operand(
    runtime: &MlxRuntime,
    (key_seed, operand_spread): (u64, f32),
    row_count: i32,
    width: i32,
) -> Result<MlxArray, TextExecutionError> {
    let random_key = runtime.random_key(key_seed)?;
    Ok(runtime.random_normal(
        &[1, row_count, width],
        mlx_bridge::MlxDtype::BFloat16,
        0.0,
        operand_spread,
        &random_key,
    )?)
}

/// Whether two bfloat16 arrays hold the same bits. Widening bfloat16 to
/// float32 is exact, so the float32 bits are compared.
fn have_the_same_bits(
    runtime: &MlxRuntime,
    left: &MlxArray,
    right: &MlxArray,
) -> Result<bool, TextExecutionError> {
    let Some((left_values, right_values)) = comparable_f32_values(runtime, left, right)? else {
        return Ok(false);
    };
    let mut are_equal = true;
    for (left_value, right_value) in left_values.iter().zip(&right_values) {
        are_equal &= left_value.to_bits() == right_value.to_bits();
    }
    Ok(are_equal)
}
