//! Paired 12-round `mlx-performance-profiler` verdicts for Qwen 4 / DFlash2
//! zero-weight-change Gated DeltaNet Metal GPU kernels (issues #3573, #3574):
//! 1. `#3573`: Prologue-fused lazy rank-`a` WY commit + DFS draft-tree Gated
//!    DeltaNet recurrence across 30 distinct layers (60 MiB of float32 state,
//!    exceeding GPU L2/SLC) vs separate replay + tree verification.
//! 2. `#3574`: Zero-alloca parallel `8x8` + `simdgroup_float8x8` WY chunkwise
//!    NAX GDN prefill across 10 layers at 2,048 and 4,096 tokens.
//!
//! Run with `cargo measure qwen4-zero-weight-kernel-verdicts`. No model required.

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::MeasuredJob;
use model_serving::astro_decoder_state_cache::PendingGatedDeltaRankACommit;
use model_serving::qwen3_5_core::model_math::gated_delta_boundary_checkpoints::{
    qwen3_5_gated_delta_checkpoint_kernel, qwen3_5_gated_delta_sequence_with_boundary_checkpoints,
};
use model_serving::qwen3_5_core::model_math::gated_delta_chunkwise_nax::GatedDeltaChunkwiseNaxKernels;
use model_serving::qwen3_5_core::model_math::gated_delta_inputs::GatedDeltaInputs;
use model_serving::qwen3_5_core::model_math::gated_delta_sequence::{
    qwen3_5_gated_delta_kernel, qwen3_5_gated_delta_sequence,
};
use model_serving::qwen3_5_core::model_math::gated_delta_tree::{
    TreeRowChains, UploadedTreeRowChains, qwen3_5_gated_delta_replay,
    qwen3_5_gated_delta_replay_kernel, qwen3_5_gated_delta_tree_fused_commit,
    qwen3_5_gated_delta_tree_fused_commit_kernel, qwen3_5_gated_delta_tree_kernel,
    qwen3_5_gated_delta_tree_with_deltas,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::qwen4_kernel_verdict_fixtures::{
    race_and_print_job_verdict, random_bf16, report_directory,
};

const GDN_LAYER_COUNT: usize = 30;
const GDN_KEY_HEADS: i32 = 16;
const GDN_VALUE_HEADS: i32 = 32;
const GDN_HEAD_DIM: i32 = 128;
const DFLASH2_VERIFY_ROWS: i32 = 8;

struct GdnTreeLayerFixture {
    round_queries: MlxArray,
    round_keys: MlxArray,
    round_values: MlxArray,
    round_decays: MlxArray,
    round_betas: MlxArray,
    previous_round_values: MlxArray,
    previous_round_betas: MlxArray,
    pending_commit: PendingGatedDeltaRankACommit,
}

impl GdnTreeLayerFixture {
    fn round_inputs<'inputs>(&'inputs self, state: &'inputs MlxArray) -> GatedDeltaInputs<'inputs> {
        GatedDeltaInputs {
            queries: &self.round_queries,
            keys: &self.round_keys,
            values: &self.round_values,
            decays: &self.round_decays,
            update_rates: &self.round_betas,
            recurrent_state: state,
        }
    }

    fn previous_round_inputs(&self) -> GatedDeltaInputs<'_> {
        GatedDeltaInputs {
            queries: &self.round_queries,
            keys: &self.pending_commit.keys,
            values: &self.previous_round_values,
            decays: &self.pending_commit.decays,
            update_rates: &self.previous_round_betas,
            recurrent_state: &self.pending_commit.base_state,
        }
    }
}

fn build_gdn_tree_layer_fixtures(runtime: &MlxRuntime) -> Vec<GdnTreeLayerFixture> {
    let mut fixtures = Vec::with_capacity(GDN_LAYER_COUNT);
    let kept_rows = runtime
        .array_from_i32(&[0, 1, 2, 3, 4], &[5])
        .expect("kept");
    for layer_index in 0..GDN_LAYER_COUNT {
        let seed = 70_000 + (layer_index as u64) * 20;
        fixtures.push(build_one_gdn_tree_layer(runtime, &kept_rows, seed));
    }
    fixtures
}

fn build_one_gdn_tree_layer(
    runtime: &MlxRuntime,
    kept_rows: &MlxArray,
    seed: u64,
) -> GdnTreeLayerFixture {
    let queries = random_bf16(
        runtime,
        &[1, DFLASH2_VERIFY_ROWS, GDN_KEY_HEADS, GDN_HEAD_DIM],
        seed,
    );
    let keys = random_bf16(
        runtime,
        &[1, DFLASH2_VERIFY_ROWS, GDN_KEY_HEADS, GDN_HEAD_DIM],
        seed + 1,
    );
    let values = random_bf16(
        runtime,
        &[1, DFLASH2_VERIFY_ROWS, GDN_VALUE_HEADS, GDN_HEAD_DIM],
        seed + 2,
    );
    let prev_values = random_bf16(
        runtime,
        &[1, DFLASH2_VERIFY_ROWS, GDN_VALUE_HEADS, GDN_HEAD_DIM],
        seed + 4,
    );
    let decays = runtime
        .full(
            &[1, DFLASH2_VERIFY_ROWS, GDN_VALUE_HEADS],
            0.94,
            MlxDtype::BFloat16,
        )
        .expect("decays");
    let update_rates = runtime
        .full(
            &[1, DFLASH2_VERIFY_ROWS, GDN_VALUE_HEADS],
            0.18,
            MlxDtype::BFloat16,
        )
        .expect("betas");
    let pending_commit = build_pending_rank_a_commit(
        runtime,
        &queries,
        &prev_values,
        &decays,
        &update_rates,
        kept_rows,
        seed,
    );
    runtime
        .evaluate_arrays(&[
            &queries,
            &keys,
            &values,
            &decays,
            &update_rates,
            &prev_values,
            &pending_commit.base_state,
            &pending_commit.keys,
            &pending_commit.deltas,
            &pending_commit.kept_rows,
        ])
        .expect("evaluate GDN fixtures");
    GdnTreeLayerFixture {
        round_queries: queries,
        round_keys: keys,
        round_values: values,
        round_decays: decays,
        round_betas: update_rates.retain().expect("retain betas"),
        previous_round_values: prev_values,
        previous_round_betas: update_rates,
        pending_commit,
    }
}

fn build_pending_rank_a_commit(
    runtime: &MlxRuntime,
    queries: &MlxArray,
    prev_values: &MlxArray,
    decays: &MlxArray,
    update_rates: &MlxArray,
    kept_rows: &MlxArray,
    seed: u64,
) -> PendingGatedDeltaRankACommit {
    let prev_keys = random_bf16(
        runtime,
        &[1, DFLASH2_VERIFY_ROWS, GDN_KEY_HEADS, GDN_HEAD_DIM],
        seed + 3,
    );
    let base_key = runtime.random_key(seed + 5).expect("key");
    let base_state = runtime
        .random_normal(
            &[1, GDN_VALUE_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM],
            MlxDtype::Float32,
            0.0,
            0.05,
            &base_key,
        )
        .expect("base state");
    let tree_kernel = qwen3_5_gated_delta_tree_kernel().expect("tree kernel");
    let parent_rows: Vec<Option<usize>> = (0..DFLASH2_VERIFY_ROWS as usize)
        .map(|row_index| (row_index > 0).then(|| row_index - 1))
        .collect();
    let chains = TreeRowChains::from_parent_rows(&parent_rows)
        .upload(runtime)
        .expect("upload chains");
    let (_, prev_deltas) = qwen3_5_gated_delta_tree_with_deltas(
        runtime,
        &tree_kernel,
        &GatedDeltaInputs {
            queries,
            keys: &prev_keys,
            values: prev_values,
            decays,
            update_rates,
            recurrent_state: &base_state,
        },
        &chains,
    )
    .expect("precompute prev deltas");
    PendingGatedDeltaRankACommit {
        base_state,
        keys: prev_keys,
        decays: decays.retain().expect("retain decays"),
        deltas: prev_deltas,
        kept_rows: kept_rows.retain().expect("retain kept"),
    }
}

struct GdnLazyCommitJob<'job> {
    job_name: &'static str,
    fused_prologue: bool,
    runtime: &'job MlxRuntime,
    replay_kernel: &'job mlx_bridge::MlxMetalKernel,
    tree_kernel: &'job mlx_bridge::MlxMetalKernel,
    fused_kernel: &'job mlx_bridge::MlxMetalKernel,
    chains: &'job UploadedTreeRowChains,
    layers: &'job [GdnTreeLayerFixture],
}

impl MeasuredJob for GdnLazyCommitJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.layers.len() * 2);
        for layer in self.layers {
            let (tree_out, committed_state) = if self.fused_prologue {
                let (out, _, state) = qwen3_5_gated_delta_tree_fused_commit(
                    self.runtime,
                    self.fused_kernel,
                    &layer.round_inputs(&layer.pending_commit.base_state),
                    &layer.pending_commit,
                    self.chains,
                )
                .map_err(|err| err.to_string())?;
                (out, state)
            } else {
                let state = qwen3_5_gated_delta_replay(
                    self.runtime,
                    self.replay_kernel,
                    &layer.previous_round_inputs(),
                    &layer.pending_commit.kept_rows,
                )
                .map_err(|err| err.to_string())?;
                let (out, _) = qwen3_5_gated_delta_tree_with_deltas(
                    self.runtime,
                    self.tree_kernel,
                    &layer.round_inputs(&state),
                    self.chains,
                )
                .map_err(|err| err.to_string())?;
                (out, state)
            };
            outputs.push(tree_out);
            outputs.push(committed_state);
        }
        Ok(outputs)
    }
}

#[test]
#[serial]
#[ignore = "races 30-layer Gated DeltaNet lazy rank-a prologue commit fusion (#3573); run via `cargo measure qwen4-zero-weight-kernel-verdicts`"]
fn should_give_verdict_for_gated_delta_lazy_rank_a_commit_fusion() {
    let runtime = initialize_runtime();
    let replay_kernel = qwen3_5_gated_delta_replay_kernel().expect("replay kernel");
    let tree_kernel = qwen3_5_gated_delta_tree_kernel().expect("tree kernel");
    let fused_kernel = qwen3_5_gated_delta_tree_fused_commit_kernel().expect("fused kernel");
    let report_dir = report_directory();
    let layers = build_gdn_tree_layer_fixtures(&runtime);

    let chain_parents: Vec<Option<usize>> = (0..DFLASH2_VERIFY_ROWS as usize)
        .map(|row| (row > 0).then(|| row - 1))
        .collect();
    let branching_parents = vec![
        None,
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(3),
        Some(4),
    ];
    for (label, parent_rows) in [
        ("chain8_kept5_30layers", chain_parents),
        ("tree8_kept5_30layers", branching_parents),
    ] {
        let chains = TreeRowChains::from_parent_rows(&parent_rows)
            .upload(&runtime)
            .expect("upload chains");
        let mut baseline = GdnLazyCommitJob {
            job_name: "replay_then_tree_2pass",
            fused_prologue: false,
            runtime: &runtime,
            replay_kernel: &replay_kernel,
            tree_kernel: &tree_kernel,
            fused_kernel: &fused_kernel,
            chains: &chains,
            layers: &layers,
        };
        let mut candidate = GdnLazyCommitJob {
            job_name: "lazy_prologue_fused_commit",
            fused_prologue: true,
            runtime: &runtime,
            replay_kernel: &replay_kernel,
            tree_kernel: &tree_kernel,
            fused_kernel: &fused_kernel,
            chains: &chains,
            layers: &layers,
        };
        let file_base = format!("gdn-lazy-commit-{label}");
        let verdict_tag = format!("gdn_lazy_commit_{label}");
        let comparison = race_and_print_job_verdict(
            &mut baseline,
            &mut candidate,
            &report_dir,
            (label, &file_base, &verdict_tag),
        );
        assert!(
            comparison.largest_output_difference < 5e-3,
            "GDN lazy commit {label} drifted: max_diff={}",
            comparison.largest_output_difference
        );
    }
}

struct ChunkwiseWyPrefillFixture {
    queries: MlxArray,
    keys: MlxArray,
    values: MlxArray,
    decays: MlxArray,
    update_rates: MlxArray,
    initial_state: MlxArray,
}

fn build_chunkwise_wy_fixtures(
    runtime: &MlxRuntime,
    token_count: i32,
    layer_count: usize,
) -> Vec<ChunkwiseWyPrefillFixture> {
    let mut fixtures = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let seed = 95_000 + (token_count as u64) + (layer_index as u64) * 9;
        let queries = random_bf16(
            runtime,
            &[1, token_count, GDN_KEY_HEADS, GDN_HEAD_DIM],
            seed,
        );
        let keys = random_bf16(
            runtime,
            &[1, token_count, GDN_KEY_HEADS, GDN_HEAD_DIM],
            seed + 1,
        );
        let values = random_bf16(
            runtime,
            &[1, token_count, GDN_VALUE_HEADS, GDN_HEAD_DIM],
            seed + 2,
        );
        let decays = runtime
            .full(&[1, token_count, GDN_VALUE_HEADS], 0.96, MlxDtype::BFloat16)
            .unwrap();
        let update_rates = runtime
            .full(&[1, token_count, GDN_VALUE_HEADS], 0.08, MlxDtype::BFloat16)
            .unwrap();
        let initial_state = runtime
            .zeros(
                &[1, GDN_VALUE_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM],
                MlxDtype::Float32,
            )
            .unwrap();
        runtime
            .evaluate_arrays(&[
                &queries,
                &keys,
                &values,
                &decays,
                &update_rates,
                &initial_state,
            ])
            .unwrap();
        fixtures.push(ChunkwiseWyPrefillFixture {
            queries,
            keys,
            values,
            decays,
            update_rates,
            initial_state,
        });
    }
    fixtures
}

struct ChunkwiseWyNaxJob<'job> {
    job_name: &'static str,
    use_chunkwise_nax: bool,
    runtime: &'job MlxRuntime,
    seq_kernel: &'job mlx_bridge::MlxMetalKernel,
    nax_kernels: &'job GatedDeltaChunkwiseNaxKernels,
    layers: &'job [ChunkwiseWyPrefillFixture],
}

impl MeasuredJob for ChunkwiseWyNaxJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.layers.len() * 2);
        for layer in self.layers {
            let inputs = GatedDeltaInputs {
                queries: &layer.queries,
                keys: &layer.keys,
                values: &layer.values,
                decays: &layer.decays,
                update_rates: &layer.update_rates,
                recurrent_state: &layer.initial_state,
            };
            let (out, state) = if self.use_chunkwise_nax {
                self.nax_kernels
                    .run_unchecked_enabled(self.runtime, Some(self.seq_kernel), &inputs)
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "chunkwise NAX GDN declined".to_owned())?
            } else {
                qwen3_5_gated_delta_sequence(self.runtime, Some(self.seq_kernel), &inputs)
                    .map_err(|err| err.to_string())?
            };
            outputs.push(out);
            outputs.push(state);
        }
        Ok(outputs)
    }
}

#[test]
#[serial]
#[ignore = "races zero-alloca parallel 8x8 + simdgroup_float8x8 WY chunkwise NAX GDN prefill (#3574); run via `cargo measure qwen4-zero-weight-kernel-verdicts`"]
fn should_give_verdict_for_chunkwise_wy_parallel_8x8_nax_prefill() {
    let runtime = initialize_runtime();
    let seq_kernel = qwen3_5_gated_delta_kernel().expect("seq kernel");
    let nax_kernels = GatedDeltaChunkwiseNaxKernels::declare().expect("chunkwise NAX kernels");
    let report_dir = report_directory();

    for (label, token_count, layer_count) in
        [("t2048_10layers", 2_048, 10), ("t4096_10layers", 4_096, 10)]
    {
        let layers = build_chunkwise_wy_fixtures(&runtime, token_count, layer_count);
        let mut baseline = ChunkwiseWyNaxJob {
            job_name: "sequential_gated_delta",
            use_chunkwise_nax: false,
            runtime: &runtime,
            seq_kernel: &seq_kernel,
            nax_kernels: &nax_kernels,
            layers: &layers,
        };
        let mut candidate = ChunkwiseWyNaxJob {
            job_name: "chunkwise_wy_parallel_8x8_nax",
            use_chunkwise_nax: true,
            runtime: &runtime,
            seq_kernel: &seq_kernel,
            nax_kernels: &nax_kernels,
            layers: &layers,
        };
        let file_base = format!("gdn-chunkwise-wy-{label}");
        let verdict_tag = format!("gdn_chunkwise_wy_{label}");
        let _ = race_and_print_job_verdict(
            &mut baseline,
            &mut candidate,
            &report_dir,
            (label, &file_base, &verdict_tag),
        );
    }
}

struct ChunkwiseWyCheckpointJob<'job> {
    job_name: &'static str,
    use_chunkwise_wy: bool,
    runtime: &'job MlxRuntime,
    seq_kernel: &'job mlx_bridge::MlxMetalKernel,
    checkpoint_kernel: &'job mlx_bridge::MlxMetalKernel,
    chunkwise_kernels: &'job GatedDeltaChunkwiseNaxKernels,
    layers: &'job [ChunkwiseWyPrefillFixture],
    boundaries: &'job [i32],
    interval: i32,
}

impl MeasuredJob for ChunkwiseWyCheckpointJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.layers.len() * (2 + self.boundaries.len()));
        for layer in self.layers {
            let inputs = GatedDeltaInputs {
                queries: &layer.queries,
                keys: &layer.keys,
                values: &layer.values,
                decays: &layer.decays,
                update_rates: &layer.update_rates,
                recurrent_state: &layer.initial_state,
            };
            let result = if self.use_chunkwise_wy {
                self.chunkwise_kernels
                    .run_with_boundary_checkpoints_unchecked_enabled(
                        self.runtime,
                        Some(self.seq_kernel),
                        &inputs,
                        self.boundaries,
                        self.interval,
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "chunkwise WY checkpoint declined".to_owned())?
            } else {
                qwen3_5_gated_delta_sequence_with_boundary_checkpoints(
                    self.runtime,
                    Some(self.checkpoint_kernel),
                    &inputs,
                    self.boundaries,
                    self.interval,
                )
                .map_err(|err| err.to_string())?
            };
            outputs.push(result.sequence_outputs);
            outputs.push(result.next_recurrent_state);
            outputs.extend(result.recurrent_boundary_states);
        }
        Ok(outputs)
    }
}

#[test]
#[serial]
#[ignore = "races zero-alloca Metal 3 simdgroup_matrix chunkwise WY GDN prefill tier (#3588) vs sequential GDN and boundary checkpoints; run via `cargo measure qwen4-zero-weight-kernel-verdicts`"]
fn should_give_verdict_for_chunkwise_wy_metal3_simdgroup_prefill() {
    let runtime = initialize_runtime();
    let seq_kernel = qwen3_5_gated_delta_kernel().expect("seq kernel");
    let checkpoint_kernel =
        qwen3_5_gated_delta_checkpoint_kernel().expect("sequential checkpoint kernel");
    let simdgroup_kernels = GatedDeltaChunkwiseNaxKernels::declare_simdgroup()
        .expect("chunkwise Metal 3 simdgroup kernels");
    let report_dir = report_directory();

    for (label, token_count, layer_count) in [
        ("metal3_simdgroup_t2048_10layers", 2_048, 10),
        ("metal3_simdgroup_t4096_10layers", 4_096, 10),
    ] {
        let layers = build_chunkwise_wy_fixtures(&runtime, token_count, layer_count);
        let mut baseline = ChunkwiseWyNaxJob {
            job_name: "sequential_gated_delta",
            use_chunkwise_nax: false,
            runtime: &runtime,
            seq_kernel: &seq_kernel,
            nax_kernels: &simdgroup_kernels,
            layers: &layers,
        };
        let mut candidate = ChunkwiseWyNaxJob {
            job_name: "chunkwise_wy_metal3_simdgroup",
            use_chunkwise_nax: true,
            runtime: &runtime,
            seq_kernel: &seq_kernel,
            nax_kernels: &simdgroup_kernels,
            layers: &layers,
        };
        let file_base = format!("gdn-chunkwise-wy-{label}");
        let verdict_tag = format!("gdn_chunkwise_wy_{label}");
        let comparison = race_and_print_job_verdict(
            &mut baseline,
            &mut candidate,
            &report_dir,
            (label, &file_base, &verdict_tag),
        );
        assert!(
            comparison.largest_output_difference < 2.5e-2,
            "Metal 3 simdgroup chunkwise WY {label} drifted: max_diff={}",
            comparison.largest_output_difference
        );

        let interval = 256_i32;
        let boundaries: Vec<i32> = (1..(token_count / interval))
            .map(|step| step * interval)
            .collect();
        let mut ckpt_baseline = ChunkwiseWyCheckpointJob {
            job_name: "sequential_boundary_checkpoint",
            use_chunkwise_wy: false,
            runtime: &runtime,
            seq_kernel: &seq_kernel,
            checkpoint_kernel: &checkpoint_kernel,
            chunkwise_kernels: &simdgroup_kernels,
            layers: &layers,
            boundaries: &boundaries,
            interval,
        };
        let mut ckpt_candidate = ChunkwiseWyCheckpointJob {
            job_name: "chunkwise_wy_metal3_simdgroup_checkpoint",
            use_chunkwise_wy: true,
            runtime: &runtime,
            seq_kernel: &seq_kernel,
            checkpoint_kernel: &checkpoint_kernel,
            chunkwise_kernels: &simdgroup_kernels,
            layers: &layers,
            boundaries: &boundaries,
            interval,
        };
        let ckpt_label = format!("{label}_checkpoints");
        let ckpt_base = format!("gdn-chunkwise-wy-{ckpt_label}");
        let ckpt_tag = format!("gdn_chunkwise_wy_{ckpt_label}");
        let ckpt_comparison = race_and_print_job_verdict(
            &mut ckpt_baseline,
            &mut ckpt_candidate,
            &report_dir,
            (&ckpt_label, &ckpt_base, &ckpt_tag),
        );
        assert!(
            ckpt_comparison.largest_output_difference < 2.5e-2,
            "Metal 3 simdgroup chunkwise WY checkpoint {ckpt_label} drifted: max_diff={}",
            ckpt_comparison.largest_output_difference
        );
    }
}
