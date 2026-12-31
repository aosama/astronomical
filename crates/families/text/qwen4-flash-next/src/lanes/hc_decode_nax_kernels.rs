//! M5 NAX register-to-register multi-row hyper-connection decode kernels
//! (`#3702`).
//!
//! For multi-row speculative verification windows (`M >= 5`, e.g. 6/8/12/16
//! verify rows), routes hyper-connection lane mixing through single-pass norm
//! (`hc_prefill_write_norm` or `grouped_rms_norm`), split-K register-NAX down
//! (`hc_decode_down_splitk_nax`), and 4-lane register-NAX up+mix
//! (`hc_decode_up_mix_nax`). Disabled until `proven_hc_decode_kernels` proves
//! exact GPU parity at load time; M1-M4 Macs keep the 2-launch scalar kernels.

use std::cell::Cell;

use mlx_bridge::{MlxArray, MlxMetalKernel};
use model_primitives::metal_kernel_declaration::{declare_metal_kernel, float_define};
use model_primitives::metal_kernel_template::{dtype as dtype_arg, integer as int_arg};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_GROUPED_RMS_NORM,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_DOWN_SPLITK_NAX,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_UP_MIX_NAX,
    ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_PREFILL_WRITE_NORM,
};

use super::hc_decode_plan::{HcDecodePlan, PendingLaneWriteBack, launch_up_mix_kernel, pop_output};

const NAX_NORM_THREADS_A_GROUP: i32 = 256;
const NAX_UP_THREADS_A_GROUP: i32 = 128;
/// Measured 40-layer M5 Pro crossover (`#3702`): register-NAX split-K beats the
/// 2-launch scalar kernels from `M = 6` (`-1.02 ms`, `-3.9%`, 11/12 rounds) and
/// `M = 8` (`-2.14 ms`, `-6.4%`, 12/12 rounds), while `M <= 4` stays within
/// spread or faster on the 2-launch scalar path.
const DEFAULT_NAX_MIN_ROWS: i32 = 5;
const DEFAULT_NAX_SPLIT_K: i32 = 4;
const DEFAULT_NAX_DOWN_WK: i32 = 8;

/// Load-time proven M5 NAX multi-row HC decode kernels and dispatch schedule.
#[derive(Debug)]
pub(super) struct HcDecodeNaxKernels {
    grouped_rms_norm: MlxMetalKernel,
    hc_prefill_write_norm: MlxMetalKernel,
    down_splitk_nax: MlxMetalKernel,
    up_mix_nax: MlxMetalKernel,
    enabled: Cell<bool>,
    min_rows: Cell<i32>,
    split_k: Cell<i32>,
    down_wk: Cell<i32>,
}

type NaxReadOutputs = (MlxArray, MlxArray, MlxArray, MlxArray);

impl HcDecodeNaxKernels {
    pub(super) fn declare(rms_norm_epsilon: f32) -> Result<Self, MlxRuntimeError> {
        let eps = [float_define("EPSILON", rms_norm_epsilon)];
        let grouped_rms_norm =
            declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_GROUPED_RMS_NORM, &eps)?;
        let hc_prefill_write_norm =
            declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_PREFILL_WRITE_NORM, &eps)?;
        let down_splitk_nax = declare_metal_kernel(
            &ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_DOWN_SPLITK_NAX,
            &[],
        )?;
        let up_mix_nax =
            declare_metal_kernel(&ASTRO_FAMILY_QWEN4_FLASH_NEXT_HC_DECODE_UP_MIX_NAX, &[])?;
        Ok(Self {
            grouped_rms_norm,
            hc_prefill_write_norm,
            down_splitk_nax,
            up_mix_nax,
            enabled: Cell::new(false),
            min_rows: Cell::new(DEFAULT_NAX_MIN_ROWS),
            split_k: Cell::new(DEFAULT_NAX_SPLIT_K),
            down_wk: Cell::new(DEFAULT_NAX_DOWN_WK),
        })
    }

    pub(super) fn set_enabled(&self, enabled: bool) {
        self.enabled.set(enabled);
    }

    #[must_use]
    pub(super) fn is_enabled(&self) -> bool {
        self.enabled.get()
    }

    #[cfg(test)]
    pub(super) fn set_tuning(&self, min_rows: i32, split_k: i32, down_wk: i32) {
        self.min_rows.set(min_rows);
        self.split_k.set(split_k);
        self.down_wk.set(down_wk);
    }

    pub(super) fn try_execute_read(
        &self,
        runtime: &MlxRuntime,
        lanes: &MlxArray,
        norm_scale: &MlxArray,
        plan: &HcDecodePlan<'_>,
        pending_write_back: Option<PendingLaneWriteBack<'_>>,
    ) -> Result<Option<NaxReadOutputs>, MlxRuntimeError> {
        let Some((split_k, down_wk)) = self.schedule_for_plan(plan) else {
            return Ok(None);
        };
        let (updated_lanes, normalized_lanes) =
            self.apply_norm_stage(runtime, lanes, norm_scale, plan, pending_write_back)?;
        let partials =
            self.apply_down_splitk(runtime, &normalized_lanes, plan, split_k, down_wk)?;
        let (block_input, write_back_weights) = launch_up_mix_kernel(
            runtime,
            &self.up_mix_nax,
            &normalized_lanes,
            &partials,
            plan,
            [NAX_UP_THREADS_A_GROUP, plan.hidden_width / 32, 1],
            [NAX_UP_THREADS_A_GROUP, 1, 1],
            &[int_arg("KS", split_k), int_arg("M", plan.row_count)],
        )?;
        Ok(Some((
            updated_lanes,
            normalized_lanes,
            block_input,
            write_back_weights,
        )))
    }

    fn schedule_for_plan(&self, plan: &HcDecodePlan<'_>) -> Option<(i32, i32)> {
        if !self.enabled.get()
            || plan.row_count < self.min_rows.get()
            || plan.lane_count != 4
            || plan.lowrank_width % 128 != 0
            || plan.lowrank_width > 512
            || plan.hidden_width % 32 != 0
            || plan.hidden_width > 4_096
        {
            return None;
        }
        choose_nax_down_schedule(plan.total_width, self.split_k.get(), self.down_wk.get())
    }

    fn apply_norm_stage(
        &self,
        runtime: &MlxRuntime,
        lanes: &MlxArray,
        norm_scale: &MlxArray,
        plan: &HcDecodePlan<'_>,
        pending_write_back: Option<PendingLaneWriteBack<'_>>,
    ) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
        let grid = [NAX_NORM_THREADS_A_GROUP, plan.lane_count, plan.row_count];
        let threadgroup = [NAX_NORM_THREADS_A_GROUP, 1, 1];
        let lanes_spec = plan.lanes_output_spec();
        if let Some(pending) = pending_write_back {
            let mut outputs = runtime.apply_metal_kernel(
                &self.hc_prefill_write_norm,
                &[
                    lanes,
                    pending.block_output,
                    pending.write_back_weights,
                    norm_scale,
                ],
                &[lanes_spec.clone(), lanes_spec],
                grid,
                threadgroup,
                &[
                    dtype_arg("T", plan.dtype),
                    int_arg("H", plan.hidden_width),
                    int_arg("L", plan.lane_count),
                    int_arg("TG", NAX_NORM_THREADS_A_GROUP),
                    int_arg("VEC", 4),
                ],
            )?;
            let normalized = pop_output(&mut outputs, "missing norm output")?;
            let updated = pop_output(&mut outputs, "missing written lanes output")?;
            return Ok((updated, normalized));
        }
        let mut outputs = runtime.apply_metal_kernel(
            &self.grouped_rms_norm,
            &[lanes, norm_scale],
            &[lanes_spec],
            grid,
            threadgroup,
            &[
                dtype_arg("T", plan.dtype),
                int_arg("D", plan.hidden_width),
                int_arg("G", plan.lane_count),
                int_arg("TG", NAX_NORM_THREADS_A_GROUP),
            ],
        )?;
        Ok((
            lanes.retain()?,
            pop_output(&mut outputs, "missing norm output")?,
        ))
    }

    fn apply_down_splitk(
        &self,
        runtime: &MlxRuntime,
        normalized_lanes: &MlxArray,
        plan: &HcDecodePlan<'_>,
        split_k: i32,
        down_wk: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        let down_blocks = plan.lowrank_width / 32 + i32::from(plan.has_inject);
        let down_threads = 32 * down_wk;
        let mut inputs = Vec::with_capacity(7);
        inputs.push(normalized_lanes);
        inputs.extend_from_slice(&plan.down_weight_inputs());
        let mut template = plan.down_common_template();
        template.extend([
            int_arg("KS", split_k),
            int_arg("WK", down_wk),
            int_arg("M", plan.row_count),
        ]);
        let mut outputs = runtime.apply_metal_kernel(
            &self.down_splitk_nax,
            &inputs,
            &[plan.partials_output_spec(split_k)],
            [down_threads, split_k, down_blocks],
            [down_threads, 1, 1],
            &template,
        )?;
        pop_output(&mut outputs, "missing nax parts output")
    }
}

/// Picks a valid `(split_k, down_wk)` schedule dividing `total_width / 128`
/// so every K slice aligns cleanly to `down_wk * 128` elements while keeping
/// the per-threadgroup reduction buffer within 32 KiB.
#[must_use]
pub fn choose_nax_down_schedule(
    total_width: i32,
    preferred_split_k: i32,
    preferred_wk: i32,
) -> Option<(i32, i32)> {
    if total_width <= 0 || total_width % 128 != 0 || preferred_split_k <= 0 || preferred_wk <= 0 {
        return None;
    }
    let total_steps = total_width / 128;
    if matches!(preferred_wk, 1 | 2 | 4 | 8)
        && preferred_split_k <= total_steps
        && total_steps % (preferred_split_k * preferred_wk) == 0
    {
        return Some((preferred_split_k, preferred_wk));
    }
    for (split_k, wk) in [
        (4_i32, 4_i32),
        (4, 2),
        (2, 4),
        (4, 1),
        (2, 2),
        (2, 1),
        (1, 4),
        (1, 2),
        (1, 1),
    ] {
        if total_steps % (split_k * wk) == 0 {
            return Some((split_k, wk));
        }
    }
    None
}
