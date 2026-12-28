//! Paired 12-round `mlx-performance-profiler` verdicts for Qwen 4 dual
//! query-tile x key-superblock L2-ball convex branch-and-bound QSA prefill
//! pruning (`Q = 512..2,048`, `128K–256K` tokens, issue #3589):
//! 1. NAX prefill tier (`qsa_prefill_score_surviving_nax` + `qsa_indirect_topk`)
//!    vs flat `indexer_block_scores_prefill_nax` + `topk_block_indices` (`0`
//!    index mismatches, eliminating the `[1, Q, B]` full score tensor and 4x
//!    DRAM radix sweeps).
//! 2. Metal 3 pre-NAX tier (`qsa_prefill_score_surviving` + `qsa_indirect_topk`)
//!    vs pre-NAX float32 `matmul` + `indexer_block_scores` + `topk_block_indices`
//!    (eliminating the `160+ MiB` `[1, 4, Q, B]` float32 `products` tensor).

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::MeasuredJob;
use model_serving::qwen4_exp::lane_mixing_kernels::LaneMixingKernels;
use model_serving::qwen4_exp::sparse_attention_kernels::SparseAttentionKernels;
use model_serving::qwen4_exp::sparse_attention_prefill_bnb::QSA_PREFILL_BNB_QUERY_TILE;
use model_serving::qwen4_exp::sparse_attention_prefill_kernels::{
    DEFAULT_NAX_INDEXER_B_TILE, DEFAULT_NAX_INDEXER_Q_TILE, PrefillIndexerBlockScoreInputs,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::qwen4_kernel_verdict_fixtures::{
    COMPRESS_RATIO, INDEXER_HEAD_DIM, INDEXER_HEADS, LANE_COUNT, QsaPyramidLayerInputs,
    RMS_NORM_EPSILON, build_clustered_qsa_key_pyramid, map_layers_to_i32_kept,
    race_and_print_prefixed_verdict, radix_topk_from_scores, report_directory,
    sample_three_span_qsa_topics,
};

struct QsaPrefillDualBallLayer {
    base: QsaPyramidLayerInputs,
    queries_f32: MlxArray,
    block_keys_f32_t: MlxArray,
}

fn expand_tiled_prefill_queries(
    runtime: &MlxRuntime,
    tile_topics: &MlxArray,
    query_count: i32,
    query_tiles: i32,
    seed: u64,
) -> (MlxArray, MlxArray) {
    let bcast = runtime
        .broadcast_to(
            &runtime.expand_dims(tile_topics, 3).expect("expand"),
            &[
                1,
                INDEXER_HEADS,
                query_tiles,
                QSA_PREFILL_BNB_QUERY_TILE,
                INDEXER_HEAD_DIM,
            ],
        )
        .expect("bcast q");
    let flat = runtime
        .reshape(
            &bcast,
            &[
                1,
                INDEXER_HEADS,
                query_tiles * QSA_PREFILL_BNB_QUERY_TILE,
                INDEXER_HEAD_DIM,
            ],
        )
        .expect("flat q");
    let expanded_q = runtime
        .slice(
            &flat,
            &[0, 0, 0, 0],
            &[1, INDEXER_HEADS, query_count, INDEXER_HEAD_DIM],
            &[1, 1, 1, 1],
        )
        .expect("slice q");
    let q_noise_key = runtime.random_key(seed + 2).expect("q noise key");
    let q_noise = runtime
        .random_normal(
            &[1, INDEXER_HEADS, query_count, INDEXER_HEAD_DIM],
            MlxDtype::Float32,
            0.0,
            0.05,
            &q_noise_key,
        )
        .expect("q noise");
    let raw_q_f32 = runtime.add(&expanded_q, &q_noise).expect("add q noise");
    let queries = runtime
        .astype(&raw_q_f32, MlxDtype::BFloat16)
        .expect("q bf16");
    let queries_f32 = runtime.astype(&queries, MlxDtype::Float32).expect("q f32");
    (queries, queries_f32)
}

fn build_coherent_prefill_layer(
    runtime: &MlxRuntime,
    query_count: i32,
    block_count: i32,
    seed: u64,
) -> QsaPrefillDualBallLayer {
    let pyramid = build_clustered_qsa_key_pyramid(runtime, block_count, 0.07, seed);
    let block_keys_f32_t = runtime
        .transpose_axes(
            &runtime
                .astype(&pyramid.block_keys, MlxDtype::Float32)
                .expect("f32"),
            &[0, 1, 3, 2],
        )
        .expect("transpose");
    let query_tiles = (query_count + QSA_PREFILL_BNB_QUERY_TILE - 1) / QSA_PREFILL_BNB_QUERY_TILE;
    let tile_topics =
        sample_three_span_qsa_topics(runtime, &pyramid.keys_f32, block_count, query_tiles);
    let (queries, queries_f32) =
        expand_tiled_prefill_queries(runtime, &tile_topics, query_count, query_tiles, seed);
    let first_comp = block_count - (query_count / COMPRESS_RATIO);
    let comp_host: Vec<i32> = (0..query_count)
        .map(|row| (first_comp + (row + 1) / COMPRESS_RATIO).min(block_count))
        .collect();
    let complete_counts = runtime
        .array_from_i32(&comp_host, &[query_count])
        .expect("complete_counts");
    runtime
        .evaluate_arrays(&[
            &queries,
            &queries_f32,
            &pyramid.block_keys,
            &block_keys_f32_t,
            &pyramid.centroids,
            &pyramid.radii,
            &complete_counts,
        ])
        .expect("eval prefill B&B fixture");
    QsaPrefillDualBallLayer {
        base: QsaPyramidLayerInputs {
            queries,
            block_keys: pyramid.block_keys,
            centroids: pyramid.centroids,
            radii: pyramid.radii,
            complete_counts,
            block_count,
        },
        queries_f32,
        block_keys_f32_t,
    }
}

enum PrefillRaceMode<'job> {
    FlatNax,
    DualBallNax,
    FlatMetal3(&'job LaneMixingKernels),
    DualBallMetal3,
}

struct QsaPrefillRaceJob<'job> {
    job_name: &'static str,
    mode: PrefillRaceMode<'job>,
    runtime: &'job MlxRuntime,
    kernels: &'job SparseAttentionKernels,
    layers: &'job [QsaPrefillDualBallLayer],
}

impl MeasuredJob for QsaPrefillRaceJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        map_layers_to_i32_kept(self.runtime, self.layers, |layer, inv_sqrt_d| {
            match self.mode {
                PrefillRaceMode::DualBallNax => self
                    .kernels
                    .prefill_branch_and_bound
                    .select_topk_blocks_with_tier_unchecked(
                        self.runtime,
                        &layer.base.as_bnb_inputs(inv_sqrt_d),
                        true,
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "NAX dual-ball prefill B&B declined".to_owned()),
                PrefillRaceMode::DualBallMetal3 => self
                    .kernels
                    .prefill_branch_and_bound
                    .select_topk_blocks_with_tier_unchecked(
                        self.runtime,
                        &layer.base.as_bnb_inputs(inv_sqrt_d),
                        false,
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "Metal 3 dual-ball prefill B&B declined".to_owned()),
                PrefillRaceMode::FlatNax => {
                    let scores = self
                        .kernels
                        .prefill
                        .indexer_block_scores_prefill_nax_with_tile(
                            self.runtime,
                            &PrefillIndexerBlockScoreInputs {
                                queries: &layer.base.queries,
                                block_keys: &layer.base.block_keys,
                                complete_counts: &layer.base.complete_counts,
                                block_count: layer.base.block_count,
                                inverse_sqrt_head_dimension: inv_sqrt_d,
                            },
                            (DEFAULT_NAX_INDEXER_Q_TILE, DEFAULT_NAX_INDEXER_B_TILE),
                        )
                        .map_err(|err| err.to_string())?
                        .ok_or_else(|| "flat NAX prefill scorer declined".to_owned())?;
                    radix_topk_from_scores(self.runtime, self.kernels, &scores)
                }
                PrefillRaceMode::FlatMetal3(lane_kernels) => {
                    let products = self
                        .runtime
                        .matmul(&layer.queries_f32, &layer.block_keys_f32_t)
                        .map_err(|err| err.to_string())?;
                    let scores = lane_kernels
                        .indexer_block_scores(
                            self.runtime,
                            &products,
                            &layer.base.complete_counts,
                            inv_sqrt_d,
                        )
                        .map_err(|err| err.to_string())?
                        .ok_or_else(|| "indexer_block_scores declined".to_owned())?;
                    radix_topk_from_scores(self.runtime, self.kernels, &scores)
                }
            }
        })
    }
}

#[test]
#[serial]
#[ignore = "races dual-ball QSA prefill branch-and-bound vs flat NAX and pre-NAX float32 GEMM (#3589); run via `cargo measure qwen4-zero-weight-kernel-verdicts`"]
fn should_give_verdict_for_qsa_dual_ball_prefill_branch_and_bound() {
    let runtime = initialize_runtime();
    let kernels = SparseAttentionKernels::declare().expect("sparse kernels");
    let lane_kernels = LaneMixingKernels::declare(LANE_COUNT, RMS_NORM_EPSILON)
        .expect("lane kernels declare")
        .expect("lane kernels supported");
    let report_dir = report_directory();

    for (label, query_count, block_count, layer_count, run_metal3_matmul) in [
        ("q512_128k_4layers", 512, 32_768, 4, true),
        ("q512_256k_4layers", 512, 65_536, 4, true),
        ("q512_512k_2layers", 512, 131_072, 2, false),
    ] {
        let layers: Vec<QsaPrefillDualBallLayer> = (0..layer_count)
            .map(|idx| {
                build_coherent_prefill_layer(
                    &runtime,
                    query_count,
                    block_count,
                    88_000 + (block_count as u64) + (idx as u64) * 17,
                )
            })
            .collect();

        let mut nax_base = QsaPrefillRaceJob {
            job_name: "flat_nax_indexer_plus_radix_topk",
            mode: PrefillRaceMode::FlatNax,
            runtime: &runtime,
            kernels: &kernels,
            layers: &layers,
        };
        let mut nax_cand = QsaPrefillRaceJob {
            job_name: "dual_ball_prefill_bnb_nax",
            mode: PrefillRaceMode::DualBallNax,
            runtime: &runtime,
            kernels: &kernels,
            layers: &layers,
        };
        let nax_cmp = race_and_print_prefixed_verdict(
            &mut nax_base,
            &mut nax_cand,
            &report_dir,
            ("qsa-prefill-bnb-nax", "qsa_prefill_bnb_nax", label),
        );
        assert_eq!(
            nax_cmp.largest_output_difference, 0.0,
            "NAX dual-ball prefill B&B {label} must have 0 index mismatches"
        );

        if run_metal3_matmul {
            let mut m3_base = QsaPrefillRaceJob {
                job_name: "flat_f32_matmul_plus_radix_topk",
                mode: PrefillRaceMode::FlatMetal3(&lane_kernels),
                runtime: &runtime,
                kernels: &kernels,
                layers: &layers,
            };
            let mut m3_cand = QsaPrefillRaceJob {
                job_name: "dual_ball_prefill_bnb_metal3",
                mode: PrefillRaceMode::DualBallMetal3,
                runtime: &runtime,
                kernels: &kernels,
                layers: &layers,
            };
            let m3_cmp = race_and_print_prefixed_verdict(
                &mut m3_base,
                &mut m3_cand,
                &report_dir,
                ("qsa-prefill-bnb-metal3", "qsa_prefill_bnb_metal3", label),
            );
            assert_eq!(
                m3_cmp.largest_output_difference, 0.0,
                "Metal 3 dual-ball prefill B&B {label} must have 0 index mismatches"
            );
        }
    }
}
