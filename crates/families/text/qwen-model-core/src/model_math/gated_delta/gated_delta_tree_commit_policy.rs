//! Deterministic SLC-residency policy and startup GPU parity proof for Gated
//! DeltaNet draft-tree verification state commit (#3591).
//!
//! Full-model serving submits 4-layer `async_eval` slices (`3` GDN layers =
//! `6 MiB` at `Hv = 32, D = 128`). When weights stay resident in memory and
//! that slice footprint fits inside Apple Silicon's System-Level Cache (SLC),
//! standalone zero-shuffle `fold_deltas` overlaps Round `t`'s `in_proj_qkv` +
//! `gdn_tree_prework` while warming SLC. When inter-layer weight streaming
//! (`Hybrid`/`Paged` MoE or dense layer streaming) or wider multi-layer GDN
//! state footprints evict SLC to DRAM, `gated_delta_tree_fused_commit` folds
//! Round `t - 1`'s rank-`a` update directly in registers during Round `t`'s
//! tree walk prologue, eliminating the DRAM state round-trip (`-34.4%` GPU span).

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::astro_decoder_state_cache::PendingGatedDeltaRankACommit;
use crate::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::model_math::gated_delta_tree::{
    TreeRowChains, qwen3_5_gated_delta_fold_deltas, qwen3_5_gated_delta_tree_fused_commit,
    qwen3_5_gated_delta_tree_with_deltas,
};

/// Conservative `16 MiB` Apple Silicon SLC budget for one `async_eval` slice's
/// `float32` Gated DeltaNet recurrent states (leaving headroom on base-tier
/// `16–24 MiB` SLCs for activations and attention projections).
pub const CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES: u64 = 16 * 1_048_576;

/// Default asynchronous evaluation slice depth used by `verify_draft_tree`.
pub const DEFAULT_TREE_VERIFY_LAYERS_PER_SLICE: u32 = 4;

/// Selected Gated DeltaNet state-commit execution path for draft-tree rounds.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GatedDeltaTreeCommitMode {
    /// Standalone zero-shuffle `fold_deltas` overlapped with next-round
    /// `in_proj_qkv` + `gdn_tree_prework` while state stays warm in SLC.
    #[default]
    OverlappedFoldDeltas,
    /// Zero-dispatch `PendingGatedDeltaRankACommit` folded in registers inside
    /// `gated_delta_tree_fused_commit` when SLC residency is exceeded or evicted.
    PrologueFusedLazyCommit,
}

/// Structured hardware and model-residency inputs governing commit mode choice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GatedDeltaTreeCommitPolicyInputs {
    pub streams_weights_between_layers: bool,
    pub gdn_layers_per_eval_slice: u32,
    pub linear_value_head_count: u32,
    pub linear_value_head_dimension: u32,
    pub linear_key_head_dimension: u32,
    pub slc_budget_bytes: u64,
}

impl GatedDeltaTreeCommitPolicyInputs {
    /// Total `float32` recurrent state bytes touched across one `async_eval` slice.
    #[must_use]
    pub const fn slice_recurrent_state_bytes(self) -> u64 {
        let elements_per_layer = (self.linear_value_head_count as u64)
            .saturating_mul(self.linear_value_head_dimension as u64)
            .saturating_mul(self.linear_key_head_dimension as u64);
        (self.gdn_layers_per_eval_slice as u64)
            .saturating_mul(elements_per_layer)
            .saturating_mul(std::mem::size_of::<f32>() as u64)
    }
}

/// Deterministically selects `OverlappedFoldDeltas` vs `PrologueFusedLazyCommit`
/// for `config` using the default 4-layer `async_eval` slice geometry.
#[must_use]
pub fn default_tree_commit_mode_for_config(
    config: &crate::decoder::Qwen3_5Config,
    streams_weights_between_layers: bool,
) -> GatedDeltaTreeCommitMode {
    let gdn_layers_in_slice = (0..config.layer_count() as usize)
        .take(DEFAULT_TREE_VERIFY_LAYERS_PER_SLICE as usize)
        .filter(|&layer_index| !config.decoder_layer_is_full_attention(layer_index))
        .count() as u32;
    select_gated_delta_tree_commit_mode(GatedDeltaTreeCommitPolicyInputs {
        streams_weights_between_layers,
        gdn_layers_per_eval_slice: gdn_layers_in_slice,
        linear_value_head_count: config.linear_value_head_count(),
        linear_value_head_dimension: config.linear_value_head_dimension(),
        linear_key_head_dimension: config.linear_key_head_dimension(),
        slc_budget_bytes: CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES,
    })
}

/// Deterministically selects `OverlappedFoldDeltas` vs `PrologueFusedLazyCommit`
/// from explicit residency and per-slice byte footprint facts.
#[must_use]
pub const fn select_gated_delta_tree_commit_mode(
    inputs: GatedDeltaTreeCommitPolicyInputs,
) -> GatedDeltaTreeCommitMode {
    let slice_bytes = inputs.slice_recurrent_state_bytes();
    if slice_bytes == 0 {
        return GatedDeltaTreeCommitMode::OverlappedFoldDeltas;
    }
    if inputs.streams_weights_between_layers || slice_bytes > inputs.slc_budget_bytes {
        return GatedDeltaTreeCommitMode::PrologueFusedLazyCommit;
    }
    GatedDeltaTreeCommitMode::OverlappedFoldDeltas
}

/// Startup GPU capability proof verifying that 2-round `fold_deltas` +
/// `gated_delta_tree` and 2-round `PendingGatedDeltaRankACommit` +
/// `gated_delta_tree_fused_commit` produce matching outputs and states on a
/// branching tree with non-zero initial state and inputs far from zero.
pub fn prove_gated_delta_tree_commit_kernels(
    runtime: &MlxRuntime,
    tree_kernel: &MlxMetalKernel,
    fold_kernel: &MlxMetalKernel,
    fused_commit_kernel: &MlxMetalKernel,
) -> Result<bool, MlxRuntimeError> {
    let fixture = build_commit_probe_fixture(runtime)?;
    let chains =
        TreeRowChains::from_parent_rows(&[None, Some(0), Some(0), Some(1)]).upload(runtime)?;
    let (_, round1_deltas) = qwen3_5_gated_delta_tree_with_deltas(
        runtime,
        tree_kernel,
        &fixture.round1_inputs(),
        &chains,
    )?;
    let pending = PendingGatedDeltaRankACommit {
        base_state: fixture.initial_state.retain()?,
        keys: fixture.round1_keys.retain()?,
        decays: fixture.round1_decays.retain()?,
        deltas: round1_deltas,
        kept_rows: fixture.kept_rows.retain()?,
    };
    let folded_state = qwen3_5_gated_delta_fold_deltas(runtime, fold_kernel, &pending)?;
    let (fold_outputs, _) = qwen3_5_gated_delta_tree_with_deltas(
        runtime,
        tree_kernel,
        &fixture.round2_inputs(&folded_state),
        &chains,
    )?;
    let (fused_outputs, _, fused_committed_base) = qwen3_5_gated_delta_tree_fused_commit(
        runtime,
        fused_commit_kernel,
        &fixture.round2_inputs(&pending.base_state),
        &pending,
        &chains,
    )?;
    arrays_match_within(runtime, &fold_outputs, &fused_outputs, 1e-4).and_then(|out_ok| {
        if !out_ok {
            return Ok(false);
        }
        arrays_match_within(runtime, &folded_state, &fused_committed_base, 1e-4)
    })
}

struct CommitProbeFixture {
    initial_state: MlxArray,
    round1_queries: MlxArray,
    round1_keys: MlxArray,
    round1_values: MlxArray,
    round1_decays: MlxArray,
    round1_betas: MlxArray,
    round2_queries: MlxArray,
    round2_keys: MlxArray,
    round2_values: MlxArray,
    round2_decays: MlxArray,
    round2_betas: MlxArray,
    kept_rows: MlxArray,
}

impl CommitProbeFixture {
    fn round1_inputs(&self) -> GatedDeltaInputs<'_> {
        GatedDeltaInputs {
            queries: &self.round1_queries,
            keys: &self.round1_keys,
            values: &self.round1_values,
            decays: &self.round1_decays,
            update_rates: &self.round1_betas,
            recurrent_state: &self.initial_state,
        }
    }

    fn round2_inputs<'a>(&'a self, state: &'a MlxArray) -> GatedDeltaInputs<'a> {
        GatedDeltaInputs {
            queries: &self.round2_queries,
            keys: &self.round2_keys,
            values: &self.round2_values,
            decays: &self.round2_decays,
            update_rates: &self.round2_betas,
            recurrent_state: state,
        }
    }
}

fn build_commit_probe_fixture(runtime: &MlxRuntime) -> Result<CommitProbeFixture, MlxRuntimeError> {
    let (rows, hk, hv, dim) = (4_i32, 2_i32, 4_i32, 128_i32);
    Ok(CommitProbeFixture {
        initial_state: trig_tensor(runtime, &[1, hv, dim, dim], 0.3, 0.25, MlxDtype::Float32)?,
        round1_queries: trig_tensor(runtime, &[1, rows, hk, dim], 0.7, 0.8, MlxDtype::BFloat16)?,
        round1_keys: trig_tensor(runtime, &[1, rows, hk, dim], 1.3, 0.7, MlxDtype::BFloat16)?,
        round1_values: trig_tensor(runtime, &[1, rows, hv, dim], 1.9, 1.1, MlxDtype::BFloat16)?,
        round1_decays: runtime.full(&[1, rows, hv], 0.91, MlxDtype::BFloat16)?,
        round1_betas: runtime.full(&[1, rows, hv], 0.22, MlxDtype::BFloat16)?,
        round2_queries: trig_tensor(runtime, &[1, rows, hk, dim], 2.3, 0.9, MlxDtype::BFloat16)?,
        round2_keys: trig_tensor(runtime, &[1, rows, hk, dim], 2.9, 0.75, MlxDtype::BFloat16)?,
        round2_values: trig_tensor(runtime, &[1, rows, hv, dim], 3.7, 1.05, MlxDtype::BFloat16)?,
        round2_decays: runtime.full(&[1, rows, hv], 0.89, MlxDtype::BFloat16)?,
        round2_betas: runtime.full(&[1, rows, hv], 0.19, MlxDtype::BFloat16)?,
        kept_rows: runtime.array_from_i32(&[0, 1, 3], &[3])?,
    })
}

fn trig_tensor(
    runtime: &MlxRuntime,
    shape: &[i32],
    phase: f32,
    amplitude: f32,
    dtype: MlxDtype,
) -> Result<MlxArray, MlxRuntimeError> {
    let count: usize = shape.iter().map(|&dim| dim as usize).product();
    let values: Vec<f32> = (0..count)
        .map(|element_index| ((element_index as f32) * 0.041 + phase).sin() * amplitude)
        .collect();
    let f32_array = runtime.array_from_f32(&values, shape)?;
    if dtype == MlxDtype::Float32 {
        Ok(f32_array)
    } else {
        Ok(runtime.astype(&f32_array, dtype)?)
    }
}

fn arrays_match_within(
    runtime: &MlxRuntime,
    lhs: &MlxArray,
    rhs: &MlxArray,
    tolerance: f32,
) -> Result<bool, MlxRuntimeError> {
    let lhs_f32 = runtime.astype(lhs, MlxDtype::Float32)?;
    let rhs_f32 = runtime.astype(rhs, MlxDtype::Float32)?;
    runtime.evaluate_arrays(&[&lhs_f32, &rhs_f32])?;
    let lhs_values = lhs_f32.to_vec_f32()?;
    let rhs_values = rhs_f32.to_vec_f32()?;
    Ok(lhs_values.len() == rhs_values.len()
        && lhs_values.iter().zip(&rhs_values).all(|(left, right)| {
            left.is_finite() && right.is_finite() && (left - right).abs() <= tolerance
        }))
}

#[cfg(test)]
mod tests {
    use serial_test::file_serial;

    use super::*;
    use crate::model_math::gated_delta_tree::{
        qwen3_5_gated_delta_fold_deltas_kernel, qwen3_5_gated_delta_tree_fused_commit_kernel,
        qwen3_5_gated_delta_tree_kernel,
    };

    #[test]
    fn should_select_overlapped_fold_deltas_when_resident_slice_fits_slc() {
        let mode = select_gated_delta_tree_commit_mode(GatedDeltaTreeCommitPolicyInputs {
            streams_weights_between_layers: false,
            gdn_layers_per_eval_slice: 3,
            linear_value_head_count: 32,
            linear_value_head_dimension: 128,
            linear_key_head_dimension: 128,
            slc_budget_bytes: CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES,
        });
        assert_eq!(mode, GatedDeltaTreeCommitMode::OverlappedFoldDeltas);
    }

    #[test]
    fn should_select_prologue_fused_commit_when_streaming_or_exceeding_slc_boundary() {
        let streaming_mode =
            select_gated_delta_tree_commit_mode(GatedDeltaTreeCommitPolicyInputs {
                streams_weights_between_layers: true,
                gdn_layers_per_eval_slice: 3,
                linear_value_head_count: 32,
                linear_value_head_dimension: 128,
                linear_key_head_dimension: 128,
                slc_budget_bytes: CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES,
            });
        assert_eq!(
            streaming_mode,
            GatedDeltaTreeCommitMode::PrologueFusedLazyCommit
        );

        let exact_boundary = GatedDeltaTreeCommitPolicyInputs {
            streams_weights_between_layers: false,
            gdn_layers_per_eval_slice: 8,
            linear_value_head_count: 32,
            linear_value_head_dimension: 128,
            linear_key_head_dimension: 128,
            slc_budget_bytes: CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES,
        };
        assert_eq!(
            exact_boundary.slice_recurrent_state_bytes(),
            CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES
        );
        assert_eq!(
            select_gated_delta_tree_commit_mode(exact_boundary),
            GatedDeltaTreeCommitMode::OverlappedFoldDeltas
        );

        let over_boundary = GatedDeltaTreeCommitPolicyInputs {
            slc_budget_bytes: CONSERVATIVE_APPLE_SILICON_SLC_BUDGET_BYTES - 1,
            ..exact_boundary
        };
        assert_eq!(
            select_gated_delta_tree_commit_mode(over_boundary),
            GatedDeltaTreeCommitMode::PrologueFusedLazyCommit
        );
    }

    #[test]
    fn should_select_overlapped_mode_when_zero_gdn_layers_are_present() {
        let mode = select_gated_delta_tree_commit_mode(GatedDeltaTreeCommitPolicyInputs {
            streams_weights_between_layers: true,
            gdn_layers_per_eval_slice: 0,
            linear_value_head_count: 32,
            linear_value_head_dimension: 128,
            linear_key_head_dimension: 128,
            slc_budget_bytes: 0,
        });
        assert_eq!(mode, GatedDeltaTreeCommitMode::OverlappedFoldDeltas);
    }

    #[test]
    #[file_serial]
    fn should_pass_startup_gpu_parity_probe_for_tree_commit_kernels() {
        if !mlx_bridge::metal_is_available().unwrap_or(false) {
            return;
        }
        let runtime = crate::model_math::gated_delta_test_inputs::gated_delta_test_runtime();
        let tree_kernel = qwen3_5_gated_delta_tree_kernel().expect("tree kernel");
        let fold_kernel = qwen3_5_gated_delta_fold_deltas_kernel().expect("fold kernel");
        let fused_kernel =
            qwen3_5_gated_delta_tree_fused_commit_kernel().expect("fused commit kernel");
        assert!(
            prove_gated_delta_tree_commit_kernels(
                &runtime,
                &tree_kernel,
                &fold_kernel,
                &fused_kernel
            )
            .expect("probe runs")
        );
    }
}
