//! First-Block Residual Caching (`FirstBlockCache` / damped `Taylor-FBCache`)
//! for multi-step Qwen-Image-2.1 flow-matching denoising (#3536).
//!
//! On middle `Reuse` steps along rectified flow-matching trajectories, Block 0's
//! residual change `||delta_0 - ref_delta_0||_1 / ||ref_delta_0||_1` acts as an
//! exact 1-block probe (`~89 ms` at `1024x1024`) for whether Blocks `1..31`
//! (`~2,800 ms`) have changed meaningfully since the last 32-block anchor step.
//! On a cache miss, execution continues directly into Block 1 with zero wasted
//! Block 0 work; on a cache hit, Blocks `1..31`'s trunk residual is applied
//! (with optional damped finite-difference extrapolation) before the current
//! step's exact timestep-modulated output head.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;

use crate::QwenImage21EngineError;

const MINIMUM_DENOMINATOR_L1: f32 = 1.0e-6;
const MAXIMUM_EXTRAPOLATION_RATIO: f32 = 1.0;

/// Policy controlling whether middle flow-matching steps may reuse Blocks `1..31`'s
/// trunk residual when Block 0's residual delta stays within `relative_l1_threshold`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstBlockResidualCacheConfig {
    /// Maximum relative L1 change of Block 0's residual vs the latest 32-block
    /// anchor (`<= 0.0` disables trunk caching completely).
    pub relative_l1_threshold: f32,
    /// Leading steps (`0..warmup_steps`) that always run all 32 blocks.
    pub warmup_steps: usize,
    /// Trailing polish steps (`(total_steps - tail_steps)..total_steps`) that
    /// always run all 32 blocks.
    pub tail_steps: usize,
    /// Upper bound on consecutive cached steps before forcing a fresh 32-block anchor.
    pub max_consecutive_cached_steps: usize,
    /// Damping factor `[0.0, 1.0]` on first-order finite-difference trunk extrapolation.
    pub taylor_extrapolation_damping: f32,
}

impl FirstBlockResidualCacheConfig {
    /// Strictly exact 32-block execution on every denoising step.
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            relative_l1_threshold: 0.0,
            warmup_steps: 4,
            tail_steps: 3,
            max_consecutive_cached_steps: 0,
            taylor_extrapolation_damping: 0.0,
        }
    }

    /// Default served 40-step flow-matching policy (#3536).
    ///
    /// Measured on `Qwen-Image-2.1-MLX-4bit` at `1024x1024` (40 steps, M5 Pro):
    /// cuts end-to-end render wall time from `158.95 s` baseline (`135.06 s`
    /// exact 32-block) to `58.87 s` (`2.70x` faster, caching `25/40` smooth
    /// middle steps while running all 32 blocks on steps `0..4`, periodic
    /// anchors, and final polish steps `37..40`) with `4.34 / 255` mean RGB
    /// pixel delta (`luma_corr = 0.6871` vs `0.6901`), whereas `0.18` (`5`
    /// consecutive skips) softened high-frequency strokes (`8.07 / 255` MAE).
    /// Short schedules (`<= 7` steps) automatically run all 32 blocks every step.
    #[must_use]
    pub const fn default_served() -> Self {
        Self {
            relative_l1_threshold: 0.12,
            warmup_steps: 4,
            tail_steps: 3,
            max_consecutive_cached_steps: 4,
            taylor_extrapolation_damping: 0.25,
        }
    }

    /// Balanced 40-step flow-matching preset protecting leading coarse-layout
    /// steps (`0..4`), trailing fine-detail polish steps (last `3`), and capping
    /// consecutive skips.
    #[must_use]
    pub const fn balanced(relative_l1_threshold: f32) -> Self {
        Self {
            relative_l1_threshold,
            warmup_steps: 4,
            tail_steps: 3,
            max_consecutive_cached_steps: 3,
            taylor_extrapolation_damping: 0.0,
        }
    }

    #[must_use]
    pub fn is_enabled_for_schedule(&self, total_steps: usize) -> bool {
        self.relative_l1_threshold > 0.0
            && self.max_consecutive_cached_steps > 0
            && total_steps > self.warmup_steps.saturating_add(self.tail_steps)
    }

    #[must_use]
    pub fn can_probe_step(
        &self,
        step_index: usize,
        total_steps: usize,
        consecutive_cached_steps: usize,
        has_anchor: bool,
    ) -> bool {
        if !has_anchor || !self.is_enabled_for_schedule(total_steps) {
            return false;
        }
        let protected_tail_start = total_steps.saturating_sub(self.tail_steps);
        step_index >= self.warmup_steps
            && step_index < protected_tail_start
            && consecutive_cached_steps < self.max_consecutive_cached_steps
    }

    #[must_use]
    pub fn should_capture_anchor(&self, step_index: usize, total_steps: usize) -> bool {
        if !self.is_enabled_for_schedule(total_steps) {
            return false;
        }
        let protected_tail_start = total_steps.saturating_sub(self.tail_steps);
        step_index + 1 < protected_tail_start
    }
}

/// Standing step-level execution tallies for one denoising session.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FirstBlockCacheTelemetry {
    pub full_32_block_steps: usize,
    pub cached_trunk_steps: usize,
    pub miss_after_probe_steps: usize,
}

struct TrunkAnchor {
    block0_delta: MlxArray,
    block0_mean_l1: f32,
    trunk_residual: MlxArray,
    sigma: f32,
}

/// Pending anchor tensors built inside a full 32-block graph and finalized
/// right after the step's single GPU evaluation completes.
pub(super) struct PendingAnchorArrays {
    pub(super) block0_delta: MlxArray,
    pub(super) block0_mean_l1_scalar: MlxArray,
    pub(super) trunk_residual: MlxArray,
    pub(super) sigma: f32,
}

/// Mutable per-session residual cache state and telemetry counters.
pub(super) struct FirstBlockResidualCacheState {
    config: FirstBlockResidualCacheConfig,
    total_steps: usize,
    latest_anchor: Option<TrunkAnchor>,
    previous_trunk: Option<(MlxArray, f32)>,
    consecutive_cached_steps: usize,
    telemetry: FirstBlockCacheTelemetry,
}

impl FirstBlockResidualCacheState {
    pub(super) fn new(config: FirstBlockResidualCacheConfig, total_steps: usize) -> Self {
        Self {
            config,
            total_steps,
            latest_anchor: None,
            previous_trunk: None,
            consecutive_cached_steps: 0,
            telemetry: FirstBlockCacheTelemetry::default(),
        }
    }

    pub(super) const fn telemetry(&self) -> FirstBlockCacheTelemetry {
        self.telemetry
    }

    pub(super) fn can_probe_step(&self, step_index: usize) -> bool {
        self.config.can_probe_step(
            step_index,
            self.total_steps,
            self.consecutive_cached_steps,
            self.latest_anchor.is_some(),
        )
    }

    pub(super) fn should_capture_anchor(&self, step_index: usize) -> bool {
        self.config
            .should_capture_anchor(step_index, self.total_steps)
    }

    /// Evaluates Block 0's residual delta against the latest anchor in one GPU
    /// sync and returns `Ok(Some(approx_hidden_32))` on a hit, or `Ok(None)`
    /// (plus `block0_delta` for anchor update) on a miss.
    pub(super) fn probe_block0_and_try_reuse(
        &mut self,
        runtime: &MlxRuntime,
        initial_hidden: &MlxArray,
        hidden_after_block0: &MlxArray,
        modulated_after_block0: &MlxArray,
        current_sigma: f32,
    ) -> Result<(Option<MlxArray>, MlxArray), QwenImage21EngineError> {
        let anchor = self
            .latest_anchor
            .as_ref()
            .expect("probe_block0_and_try_reuse requires an anchor");
        let block0_delta = runtime.subtract(hidden_after_block0, initial_hidden)?;
        let diff = runtime.subtract(&block0_delta, &anchor.block0_delta)?;
        let diff_f32 = runtime.astype(&diff, MlxDtype::Float32)?;
        let abs_diff = runtime.abs(&diff_f32)?;
        let diff_mean = runtime.mean(&abs_diff, false)?;
        runtime.evaluate_arrays(&[
            hidden_after_block0,
            modulated_after_block0,
            &block0_delta,
            &diff_mean,
        ])?;
        let diff_l1 = diff_mean.to_vec_f32()?[0];
        let relative_l1 = diff_l1 / anchor.block0_mean_l1.max(MINIMUM_DENOMINATOR_L1);
        if relative_l1 <= self.config.relative_l1_threshold {
            let predicted_trunk = self.predict_trunk_residual(runtime, current_sigma)?;
            let approx_hidden_32 = runtime.add(hidden_after_block0, &predicted_trunk)?;
            self.consecutive_cached_steps += 1;
            self.telemetry.cached_trunk_steps += 1;
            return Ok((Some(approx_hidden_32), block0_delta));
        }
        self.telemetry.miss_after_probe_steps += 1;
        Ok((None, block0_delta))
    }

    pub(super) fn build_pending_anchor(
        runtime: &MlxRuntime,
        block0_delta: MlxArray,
        hidden_after_block0: &MlxArray,
        hidden_after_block31: &MlxArray,
        sigma: f32,
    ) -> Result<PendingAnchorArrays, QwenImage21EngineError> {
        let delta_f32 = runtime.astype(&block0_delta, MlxDtype::Float32)?;
        let abs_delta = runtime.abs(&delta_f32)?;
        let block0_mean_l1_scalar = runtime.mean(&abs_delta, false)?;
        let trunk_residual = runtime.subtract(hidden_after_block31, hidden_after_block0)?;
        Ok(PendingAnchorArrays {
            block0_delta,
            block0_mean_l1_scalar,
            trunk_residual,
            sigma,
        })
    }

    pub(super) fn commit_full_step(
        &mut self,
        pending_anchor: Option<PendingAnchorArrays>,
    ) -> Result<(), QwenImage21EngineError> {
        self.telemetry.full_32_block_steps += 1;
        self.consecutive_cached_steps = 0;
        let Some(pending) = pending_anchor else {
            return Ok(());
        };
        let block0_mean_l1 = pending.block0_mean_l1_scalar.to_vec_f32()?[0];
        if let Some(previous_anchor) = self.latest_anchor.take() {
            self.previous_trunk = Some((previous_anchor.trunk_residual, previous_anchor.sigma));
        }
        self.latest_anchor = Some(TrunkAnchor {
            block0_delta: pending.block0_delta,
            block0_mean_l1,
            trunk_residual: pending.trunk_residual,
            sigma: pending.sigma,
        });
        Ok(())
    }

    fn predict_trunk_residual(
        &self,
        runtime: &MlxRuntime,
        current_sigma: f32,
    ) -> Result<MlxArray, QwenImage21EngineError> {
        let anchor = self
            .latest_anchor
            .as_ref()
            .expect("predict_trunk_residual requires an anchor");
        let damping = self.config.taylor_extrapolation_damping.clamp(0.0, 1.0);
        if damping > 0.0
            && let Some((prev_trunk, prev_sigma)) = &self.previous_trunk
        {
            let prev_interval = anchor.sigma - *prev_sigma;
            if prev_interval.abs() > MINIMUM_DENOMINATOR_L1 {
                let raw_ratio = (current_sigma - anchor.sigma) / prev_interval;
                let weight = damping * raw_ratio.clamp(0.0, MAXIMUM_EXTRAPOLATION_RATIO);
                if weight > 0.0 {
                    let trunk_diff = runtime.subtract(&anchor.trunk_residual, prev_trunk)?;
                    let scaled_diff = runtime.multiply_scalar(&trunk_diff, weight)?;
                    return Ok(runtime.add(&anchor.trunk_residual, &scaled_diff)?);
                }
            }
        }
        Ok(anchor.trunk_residual.retain()?)
    }
}

#[cfg(test)]
#[path = "first_block_cache_tests.rs"]
mod first_block_cache_tests;
