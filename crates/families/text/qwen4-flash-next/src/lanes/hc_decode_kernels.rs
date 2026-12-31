//! Fused 2-launch Metal kernels for Qwen4 / Flash-Next hyper-connection decode
//! and speculative verification (1..16 rows).
//!
//! Replaces the 6-7 launch composed HC chain (`grouped_rms_norm`,
//! `QuantizedMatmul(mix_down + write_back)`, `lane_mixing_gate` × 2,
//! `QuantizedMatmul(mix_up)`, `lane_mixing_read`, plus optional previous-block
//! `lane_mixing_write_back`) with two Metal launches:
//! 1. `(write_)?norm_down`: grouped float32 RMS norm per stream (optionally
//!    applying the pending residual write-back `x + branch * gate` on the fly)
//!    + K-split quantized down/inject partial projections into `parts`.
//! 2. `up_mix`: combines K-split partials, applies `silu(v / HC)` and
//!    `2 * sigmoid(v / HC)`, runs chunk-parallel quantized `mix_up`, and
//!    reduces weighted streams via `simd_shuffle_down`.
//!
//! Attribution: adapted from oMLX `mlx_vlm/models/qwen4_exp/hc_fused.py`
//! (Apache-2.0) and Apple MLX `quantized.h` (MIT).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelTemplateArgument};
use model_primitives::metal_kernel_declaration::{declare_metal_kernel, float_define};
use model_primitives::metal_kernel_template::integer as int_arg;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_NORM_DOWN,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_UP_MIX,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_WRITE_NORM_DOWN,
};
use qwen_model_core::model_math::dense_projection::Qwen3_5DenseProjection;

use super::hc_decode_nax_kernels::HcDecodeNaxKernels;
pub use super::hc_decode_nax_kernels::choose_nax_down_schedule;
use super::hc_decode_plan::{
    HcDecodePlan, QuantizedHcLinear, launch_up_mix_kernel, pop_output,
};
pub use super::hc_decode_plan::{FusedHcDecodeOutput, PendingLaneWriteBack};
use super::hyper_connection::HyperConnectionWeights;

/// Maximum decode/verify window rows routed to the HC decode kernels.
pub const HC_DECODE_MAX_ROWS: i32 = 16;
const SUPPORTED_HC_BITS: [i32; 4] = [4, 5, 6, 8];
const SUPPORTED_HC_GROUP_SIZES: [i32; 2] = [32, 64];
const UP_MAX_THREADS: i32 = 320;
const THREADGROUP_MEMORY_BUDGET_BYTES: i32 = 32_768;

/// Declared HC decode kernels for a model's `rms_norm_epsilon` (scalar
/// 2-launch kernels plus optional load-time proven M5 NAX multi-row kernels).
#[derive(Debug)]
pub struct HcDecodeKernels {
    norm_down: MlxMetalKernel,
    write_norm_down: MlxMetalKernel,
    up_mix: MlxMetalKernel,
    nax: HcDecodeNaxKernels,
    rms_norm_epsilon_bits: u32,
}

impl HcDecodeKernels {
    /// Declares the scalar and M5 NAX HC decode kernels for `rms_norm_epsilon`.
    /// NAX starts disabled until `proven_hc_decode_kernels` verifies it on GPU.
    pub fn declare(rms_norm_epsilon: f32) -> Result<Self, MlxRuntimeError> {
        let epsilon_define = [float_define("EPSILON", rms_norm_epsilon)];
        Ok(Self {
            norm_down: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_NORM_DOWN,
                &epsilon_define,
            )?,
            write_norm_down: declare_metal_kernel(
                &ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_WRITE_NORM_DOWN,
                &epsilon_define,
            )?,
            up_mix: declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_UP_MIX, &[])?,
            nax: HcDecodeNaxKernels::declare(rms_norm_epsilon)?,
            rms_norm_epsilon_bits: rms_norm_epsilon.to_bits(),
        })
    }

    /// Enables or disables the M5 NAX multi-row path (set after load-time proof
    /// or toggled during profiler A/B comparisons).
    pub fn set_nax_enabled(&self, enabled: bool) {
        self.nax.set_enabled(enabled);
    }

    /// Returns whether the M5 NAX multi-row path is enabled.
    #[must_use]
    pub fn nax_enabled(&self) -> bool {
        self.nax.is_enabled()
    }

    /// Overrides the NAX minimum row count, split-K factor, and down simdgroup
    /// count inside unit tests covering smaller row counts and synthetic shapes.
    #[cfg(test)]
    pub(crate) fn set_nax_tuning(&self, min_rows: i32, split_k: i32, down_wk: i32) {
        self.nax.set_tuning(min_rows, split_k, down_wk);
    }

    /// Runs the HC read (optionally folding a pending residual write-back),
    /// routing multi-row windows on proven M5 GPUs to the NAX split-K path and
    /// falling back to the 2-launch scalar kernels otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn read_lanes(
        &self,
        runtime: &MlxRuntime,
        lanes: &MlxArray,
        norm_scale: &MlxArray,
        connection: &HyperConnectionWeights,
        lane_count: i32,
        hidden_width: i32,
        rms_norm_epsilon: f32,
        pending_write_back: Option<PendingLaneWriteBack<'_>>,
    ) -> Result<Option<FusedHcDecodeOutput>, MlxRuntimeError> {
        if rms_norm_epsilon.to_bits() != self.rms_norm_epsilon_bits
            || norm_scale.dtype() != MlxDtype::Float32
        {
            return Ok(None);
        }
        let Some(plan) = build_hc_decode_plan(lanes, connection, lane_count, hidden_width) else {
            return Ok(None);
        };
        if let Some(pending) = &pending_write_back
            && !pending_write_matches(pending, &plan)
        {
            return Ok(None);
        }
        let (updated_lanes, normalized_lanes, block_input, write_back_weights) =
            if let Some(nax_parts) = self.nax.try_execute_read(
                runtime,
                lanes,
                norm_scale,
                &plan,
                pending_write_back,
            )? {
                nax_parts
            } else {
                let (updated_lanes, normalized_lanes, partials) =
                    self.apply_norm_down(runtime, lanes, norm_scale, &plan, pending_write_back)?;
                let (block_input, write_back_weights) =
                    self.apply_up_mix(runtime, &normalized_lanes, &partials, &plan)?;
                (
                    updated_lanes,
                    normalized_lanes,
                    block_input,
                    write_back_weights,
                )
            };
        Ok(Some(FusedHcDecodeOutput {
            lanes: updated_lanes,
            normalized_lanes,
            block_input,
            write_back_weights,
        }))
    }

    fn apply_norm_down(
        &self,
        runtime: &MlxRuntime,
        lanes: &MlxArray,
        norm_scale: &MlxArray,
        plan: &HcDecodePlan<'_>,
        pending_write_back: Option<PendingLaneWriteBack<'_>>,
    ) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
        let down_row_groups =
            plan.lowrank_width / (8 * plan.down_rows_per_simdgroup) + i32::from(plan.has_inject);
        // Put `row_count` on the faster-varying `grid.y` axis so all verify
        // rows sharing one 64 KB `down_w` tile execute together and hit L2.
        let grid = [256, plan.row_count, plan.lane_count * down_row_groups];
        let threadgroup = [256, 1, 1];
        let template = norm_down_template(plan);
        let lanes_spec = plan.lanes_output_spec();
        let partials_spec = plan.partials_output_spec(plan.lane_count);
        let mut weight_inputs = Vec::with_capacity(7);
        weight_inputs.push(norm_scale);
        weight_inputs.extend_from_slice(&plan.down_weight_inputs());
        if let Some(pending) = pending_write_back {
            let mut inputs = Vec::with_capacity(10);
            inputs.extend_from_slice(&[lanes, pending.block_output, pending.write_back_weights]);
            inputs.extend_from_slice(&weight_inputs);
            let mut outputs = runtime.apply_metal_kernel(
                &self.write_norm_down,
                &inputs,
                &[lanes_spec.clone(), lanes_spec, partials_spec],
                grid,
                threadgroup,
                &template,
            )?;
            let partials = pop_output(&mut outputs, "missing parts output")?;
            let normalized_lanes = pop_output(&mut outputs, "missing xn output")?;
            let updated_lanes = pop_output(&mut outputs, "missing y_out output")?;
            return Ok((updated_lanes, normalized_lanes, partials));
        }
        let mut inputs = Vec::with_capacity(8);
        inputs.push(lanes);
        inputs.extend_from_slice(&weight_inputs);
        let mut outputs = runtime.apply_metal_kernel(
            &self.norm_down,
            &inputs,
            &[lanes_spec, partials_spec],
            grid,
            threadgroup,
            &template,
        )?;
        let partials = pop_output(&mut outputs, "missing parts output")?;
        let normalized_lanes = pop_output(&mut outputs, "missing xn output")?;
        Ok((lanes.retain()?, normalized_lanes, partials))
    }

    fn apply_up_mix(
        &self,
        runtime: &MlxRuntime,
        normalized_lanes: &MlxArray,
        partials: &MlxArray,
        plan: &HcDecodePlan<'_>,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        launch_up_mix_kernel(
            runtime,
            &self.up_mix,
            normalized_lanes,
            partials,
            plan,
            [
                plan.up_threads,
                plan.total_width / plan.up_outputs_per_threadgroup,
                plan.row_count / plan.up_row_tile,
            ],
            [plan.up_threads, 1, 1],
            &[
                int_arg("NO", plan.up_outputs_per_threadgroup),
                int_arg("TGS", plan.up_threads),
                int_arg("RM", plan.up_row_tile),
            ],
        )
    }
}

/// Runs the 2-launch HC decode kernels when `kernels` is `Some` and the
/// connection matches the kernel contract, keeping `hyper_connection.rs`
/// free of optional-accelerator guard boilerplate.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_read_lanes_fused(
    kernels: Option<&HcDecodeKernels>,
    runtime: &MlxRuntime,
    lanes: &MlxArray,
    norm_scale: &MlxArray,
    connection: &HyperConnectionWeights,
    lane_count: i32,
    hidden_width: i32,
    rms_norm_epsilon: f32,
    require_no_write_back: bool,
    pending_write_back: Option<PendingLaneWriteBack<'_>>,
) -> Result<Option<FusedHcDecodeOutput>, MlxRuntimeError> {
    let Some(kernels) = kernels else {
        return Ok(None);
    };
    if require_no_write_back
        && (connection.write_back.is_some() || connection.fused_down_and_write_back.is_some())
    {
        return Ok(None);
    }
    kernels.read_lanes(
        runtime,
        lanes,
        norm_scale,
        connection,
        lane_count,
        hidden_width,
        rms_norm_epsilon,
        pending_write_back,
    )
}

fn build_hc_decode_plan<'a>(
    lanes: &MlxArray,
    connection: &'a HyperConnectionWeights,
    lane_count: i32,
    hidden_width: i32,
) -> Option<HcDecodePlan<'a>> {
    let dtype = lanes.dtype();
    if lane_count != 4 || !matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float16) {
        return None;
    }
    let lanes_shape = lanes.shape();
    let [1, row_count, total_width] = lanes_shape.as_slice() else {
        return None;
    };
    let (row_count, total_width) = (*row_count, *total_width);
    if !(1..=HC_DECODE_MAX_ROWS).contains(&row_count) || total_width != lane_count * hidden_width {
        return None;
    }
    let (down, inject, lowrank_width, has_inject, inject_row_offset) =
        resolve_down_and_inject(connection, total_width, lane_count, dtype)?;
    if hidden_width <= 0
        || hidden_width % down.group_size != 0
        || hidden_width % inject.group_size != 0
    {
        return None;
    }
    let up = extract_quantized_linear(&connection.mix_up, lowrank_width, dtype)?;
    if up.output_rows != total_width {
        return None;
    }
    let (up_row_tile, down_rows_per_simdgroup, up_outputs_per_threadgroup, up_threads) =
        choose_launch_geometry(
            row_count,
            hidden_width,
            total_width,
            lowrank_width,
            up.bits,
            has_inject,
        )?;
    Some(HcDecodePlan {
        dtype,
        row_count,
        up_row_tile,
        hidden_width,
        lane_count,
        total_width,
        lowrank_width,
        has_inject,
        inject_row_offset,
        down_rows_per_simdgroup,
        up_outputs_per_threadgroup,
        up_threads,
        down,
        inject,
        up,
    })
}

type ResolvedDownAndInject<'a> = (QuantizedHcLinear<'a>, QuantizedHcLinear<'a>, i32, bool, i32);

fn resolve_down_and_inject<'a>(
    connection: &'a HyperConnectionWeights,
    total_width: i32,
    lane_count: i32,
    dtype: MlxDtype,
) -> Option<ResolvedDownAndInject<'a>> {
    if let Some(fused) = &connection.fused_down_and_write_back {
        if fused.write_back_width != lane_count {
            return None;
        }
        let combined = extract_quantized_linear(&fused.combined, total_width, dtype)?;
        if combined.output_rows < fused.mix_down_width + fused.write_back_width {
            return None;
        }
        return Some((
            combined,
            combined,
            fused.mix_down_width,
            true,
            fused.mix_down_width,
        ));
    }
    let down = extract_quantized_linear(&connection.mix_down, total_width, dtype)?;
    let lowrank_width = down.output_rows;
    if let Some(write_back) = &connection.write_back {
        let inject = extract_quantized_linear(write_back, total_width, dtype)?;
        if inject.output_rows != lane_count {
            return None;
        }
        return Some((down, inject, lowrank_width, true, 0));
    }
    Some((down, down, lowrank_width, false, 0))
}

fn extract_quantized_linear<'a>(
    projection: &'a Qwen3_5DenseProjection,
    expected_input_width: i32,
    expected_dtype: MlxDtype,
) -> Option<QuantizedHcLinear<'a>> {
    let quantized = projection.bound()?.as_quantized()?;
    if !SUPPORTED_HC_BITS.contains(&quantized.bits)
        || !SUPPORTED_HC_GROUP_SIZES.contains(&quantized.group_size)
        || expected_input_width % quantized.group_size != 0
        || quantized.scales.dtype() != expected_dtype
        || quantized.biases.dtype() != expected_dtype
    {
        return None;
    }
    let shape = quantized.packed_weight.shape();
    let [output_rows, packed_column_count] = shape.as_slice() else {
        return None;
    };
    if *packed_column_count != expected_input_width * quantized.bits / 32 {
        return None;
    }
    Some(QuantizedHcLinear {
        packed_weight: quantized.packed_weight,
        scales: quantized.scales,
        biases: quantized.biases,
        bits: quantized.bits,
        group_size: quantized.group_size,
        output_rows: *output_rows,
    })
}

/// Selects valid threadgroup tiling
/// `(up_row_tile, down_rows_per_simdgroup, up_outputs_per_threadgroup, up_threads)`
/// within the 32 KB threadgroup memory budget.
///
/// Launch 1 (`norm_down` / `write_norm_down`) stays single-row per threadgroup
/// (`4 KB` SRAM) to preserve full 8-TG/core occupancy and avoid the 12-16 KB
/// occupancy cliff profiled on Apple GPUs. Launch 2 (`up_mix`) shares `up_w`
/// loads across up to 8 rows in one threadgroup.
#[must_use]
pub fn choose_launch_geometry(
    row_count: i32,
    hidden_width: i32,
    total_width: i32,
    lowrank_width: i32,
    up_bits: i32,
    has_inject: bool,
) -> Option<(i32, i32, i32, i32)> {
    if row_count <= 0
        || hidden_width <= 0
        || total_width <= 0
        || lowrank_width <= 0
        || !SUPPORTED_HC_BITS.contains(&up_bits)
        || hidden_width * 2 + 32 > THREADGROUP_MEMORY_BUDGET_BYTES
    {
        return None;
    }
    let down_rows_per_simdgroup =
        choose_down_rows_per_simdgroup(row_count, hidden_width, lowrank_width, has_inject)?;
    let (up_row_tile, up_outputs_per_threadgroup, up_threads) =
        choose_up_launch(row_count, total_width, lowrank_width, up_bits)?;
    Some((
        up_row_tile,
        down_rows_per_simdgroup,
        up_outputs_per_threadgroup,
        up_threads,
    ))
}

fn choose_up_launch(
    row_count: i32,
    total_width: i32,
    lowrank_width: i32,
    up_bits: i32,
) -> Option<(i32, i32, i32)> {
    // With in-register SIMD chunk reduction, `q` shrinks 33x (`NO` floats per
    // row instead of `NO * (NC + 1)`), so `RM=6/8` with `NO=128` fit in 6-8 KB
    // TG SRAM (`RM * (R * 2 + NO * 4)`) and halve 8-bit `mix_up` weight DRAM
    // reads on 6/8/12/16-row DFlash2 verify rounds.
    for up_row_tile in [8_i32, 6, 4, 3, 2, 1] {
        if row_count % up_row_tile != 0 {
            continue;
        }
        let grid_z = row_count / up_row_tile;
        if let Some((up_outputs_per_threadgroup, up_threads)) =
            choose_up_tiling(grid_z, up_row_tile, total_width, lowrank_width, up_bits)
        {
            return Some((up_row_tile, up_outputs_per_threadgroup, up_threads));
        }
    }
    None
}

fn choose_down_rows_per_simdgroup(
    row_count: i32,
    hidden_width: i32,
    lowrank_width: i32,
    has_inject: bool,
) -> Option<i32> {
    let strips_per_stream = (hidden_width + 255) / 256;
    let preferred_rows_per_simdgroup = if row_count == 1 {
        [1, 1, 1]
    } else if row_count <= 3 {
        [2, 1, 1]
    } else {
        [4, 2, 1]
    };
    for candidate_rows in preferred_rows_per_simdgroup {
        let rows_per_threadgroup = 8 * candidate_rows;
        if lowrank_width % rows_per_threadgroup == 0
            && (lowrank_width / rows_per_threadgroup + i32::from(has_inject)) >= strips_per_stream
        {
            return Some(candidate_rows);
        }
    }
    None
}

fn choose_up_tiling(
    grid_z: i32,
    row_tile: i32,
    total_width: i32,
    lowrank_width: i32,
    up_bits: i32,
) -> Option<(i32, i32)> {
    let pack_factor = if up_bits == 5 {
        8
    } else if up_bits == 6 {
        4
    } else {
        32 / up_bits
    };
    let chunk_width = 2 * pack_factor;
    if lowrank_width % chunk_width != 0 {
        return None;
    }
    let chunk_count = lowrank_width / chunk_width;
    if chunk_count <= 0 || chunk_count > UP_MAX_THREADS {
        return None;
    }
    let up_threads = chunk_count * (UP_MAX_THREADS / chunk_count);
    // With in-register SIMD chunk reduction, `NO=128` fits in 4-8 KB SRAM at
    // `RM=4..8` (4 KB at RM=4, 6 KB at RM=6, 8 KB at RM=8 for R=256) and cuts
    // `parts` reloads and `silu` recomputation 4x (-5.1% at M=4, -12.9% at M=6,
    // -12.6% at M=8, -14.1% at M=16 on M5 Pro, 11/12 rounds).
    let candidate_outputs = if grid_z > 1 || row_tile >= 4 {
        [128, 64, 32]
    } else {
        [32, 32, 32]
    };
    let simd_reduces_chunks = chunk_count <= 32 && (chunk_count & (chunk_count - 1)) == 0;
    let q_slots_per_output = if simd_reduces_chunks {
        1
    } else {
        chunk_count + 1
    };
    for outputs_per_threadgroup in candidate_outputs {
        let threadgroup_bytes =
            row_tile * (lowrank_width * 2 + outputs_per_threadgroup * q_slots_per_output * 4);
        if total_width % outputs_per_threadgroup == 0
            && outputs_per_threadgroup % 32 == 0
            && outputs_per_threadgroup <= up_threads
            && threadgroup_bytes <= THREADGROUP_MEMORY_BUDGET_BYTES
        {
            return Some((outputs_per_threadgroup, up_threads));
        }
    }
    None
}

fn pending_write_matches(pending: &PendingLaneWriteBack<'_>, plan: &HcDecodePlan<'_>) -> bool {
    pending.block_output.dtype() == plan.dtype
        && pending.write_back_weights.dtype() == plan.dtype
        && pending.block_output.shape() == [1, plan.row_count, plan.hidden_width]
        && pending.write_back_weights.shape() == [1, plan.row_count, plan.lane_count]
}

fn norm_down_template(plan: &HcDecodePlan<'_>) -> Vec<MlxMetalKernelTemplateArgument> {
    let mut template = plan.down_common_template();
    template.extend([
        int_arg("H", plan.hidden_width),
        int_arg("RPS", plan.down_rows_per_simdgroup),
    ]);
    template
}

#[cfg(test)]
#[path = "hc_decode_kernels_tests.rs"]
mod tests;
