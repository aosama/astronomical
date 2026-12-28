//! Paired 12-round `mlx-performance-profiler` verdicts for Qwen 4 QSA and
//! DFlash2 drafter zero-weight-change Metal GPU kernels (issues #3575, #3576):
//! 1. `#3575`: Exact convex branch-and-bound QSA super-block pyramid (`M = 32`)
//!    vs flat `indexer_block_scores_direct` + `topk_block_indices` at `128K`,
//!    `256K`, and `512K` token scales (`Q = 8`, `0` index mismatches).
//! 2. `#3576`: In-place circular ring-buffer `8:1` GQA Flash kernel (`D = 256`,
//!    `Q = 8`, `sliding_window = 2,048`) across 5 DFlash2 drafter layers vs
//!    `2x`-window KV slab + boolean window mask + masked SDPA.
//!
//! Run with `cargo measure qwen4-zero-weight-kernel-verdicts`. No model required.

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::MeasuredJob;
use model_primitives::drafter_ring_gqa::{
    DrafterRingGqaInputs, DrafterRingGqaKernels, drafter_ring_gqa,
};
use model_serving::qwen4_exp::sparse_attention_branch_and_bound::QsaBranchAndBoundInputs;
use model_serving::qwen4_exp::sparse_attention_kernels::SparseAttentionKernels;
use model_serving::qwen4_exp::sparse_attention_superblocks::{
    QSA_SUPERBLOCK_BLOCKS, compute_superblock_centroids_and_radii,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::qwen4_kernel_verdict_fixtures::{
    HEAD_DIM, INDEXER_HEAD_DIM, INDEXER_HEADS, KEPT_BLOCKS, KV_HEADS, QUERY_HEADS,
    race_and_print_prefixed_verdict, random_bf16, report_directory,
};

const DFLASH2_VERIFY_ROWS: i32 = 8;
const DFLASH2_DRAFTER_LAYERS: usize = 5;
const DFLASH2_RING_CAPACITY: i32 = 2_047;
const DFLASH2_SLIDING_WINDOW: i32 = 2_048;

struct QsaPyramidLayerFixture {
    queries: MlxArray,
    block_keys: MlxArray,
    centroids: MlxArray,
    radii: MlxArray,
    complete_counts: MlxArray,
    block_count: i32,
}

fn build_clustered_qsa_keys_and_queries(
    runtime: &MlxRuntime,
    block_count: i32,
    seed: u64,
) -> (MlxArray, MlxArray) {
    // Coherent 64-block (256-token) semantic spans with local block residuals,
    // mirroring Qwen 4's `partial_rotary_factor = 0.25` (`rope_theta = 1e7`)
    // long-context indexer block keys where consecutive 4-token blocks cluster.
    let cluster_span = 64_i32;
    let cluster_count = (block_count + cluster_span - 1) / cluster_span;
    let anchor_key = runtime.random_key(seed).expect("anchor key");
    let anchors = runtime
        .random_normal(
            &[1, 1, cluster_count, 1, INDEXER_HEAD_DIM],
            MlxDtype::Float32,
            0.0,
            0.96,
            &anchor_key,
        )
        .expect("anchors");
    let broadcast_anchors = runtime
        .broadcast_to(
            &anchors,
            &[1, 1, cluster_count, cluster_span, INDEXER_HEAD_DIM],
        )
        .expect("broadcast anchors");
    let flat_anchors = runtime
        .slice(
            &runtime
                .reshape(
                    &broadcast_anchors,
                    &[1, 1, cluster_count * cluster_span, INDEXER_HEAD_DIM],
                )
                .expect("reshape anchors"),
            &[0, 0, 0, 0],
            &[1, 1, block_count, INDEXER_HEAD_DIM],
            &[1, 1, 1, 1],
        )
        .expect("slice anchors");
    let noise_key = runtime.random_key(seed + 1).expect("noise key");
    let residual = runtime
        .random_normal(
            &[1, 1, block_count, INDEXER_HEAD_DIM],
            MlxDtype::Float32,
            0.0,
            0.08,
            &noise_key,
        )
        .expect("residual");
    let keys_f32 = runtime.add(&flat_anchors, &residual).expect("keys f32");
    let block_keys = runtime
        .astype(&keys_f32, MlxDtype::BFloat16)
        .expect("keys bf16");

    // Each (head, query) attends to 3 distinct semantic spans across the context.
    let total_hq = INDEXER_HEADS * DFLASH2_VERIFY_ROWS;
    let mut target_ids = Vec::with_capacity((total_hq * 3) as usize);
    for hq in 0..total_hq {
        for span_slot in 0..3 {
            let block_id = (((hq + 1) * 97 + span_slot * 43) * 64) % block_count;
            target_ids.push(block_id);
        }
    }
    let idx_arr = runtime
        .array_from_i32(&target_ids, &[total_hq * 3])
        .expect("idx");
    let gathered = runtime.take_axis(&keys_f32, &idx_arr, 2).expect("gather");
    let grouped_q = runtime
        .reshape(
            &gathered,
            &[1, INDEXER_HEADS, DFLASH2_VERIFY_ROWS, 3, INDEXER_HEAD_DIM],
        )
        .expect("reshape q");
    let summed_q = runtime
        .multiply_scalar(&runtime.sum_axis(&grouped_q, 3, false).expect("sum q"), 0.4)
        .expect("scale q");
    let queries = runtime
        .astype(&summed_q, MlxDtype::BFloat16)
        .expect("queries bf16");
    (queries, block_keys)
}

fn build_qsa_pyramid_fixtures(
    runtime: &MlxRuntime,
    block_count: i32,
    layer_count: usize,
) -> Vec<QsaPyramidLayerFixture> {
    let full_sbs = block_count / QSA_SUPERBLOCK_BLOCKS;
    let complete_host: Vec<i32> = (0..DFLASH2_VERIFY_ROWS)
        .map(|row| block_count - DFLASH2_VERIFY_ROWS + 1 + row)
        .collect();
    let complete_counts = runtime
        .array_from_i32(&complete_host, &[DFLASH2_VERIFY_ROWS])
        .expect("complete_counts");
    let mut layers = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let seed = 80_000 + (block_count as u64) + (layer_index as u64) * 7;
        let (queries, block_keys) =
            build_clustered_qsa_keys_and_queries(runtime, block_count, seed);
        let complete_prefix = runtime
            .slice(
                &block_keys,
                &[0, 0, 0, 0],
                &[1, 1, full_sbs * QSA_SUPERBLOCK_BLOCKS, INDEXER_HEAD_DIM],
                &[1, 1, 1, 1],
            )
            .expect("prefix");
        let (centroids, radii) = compute_superblock_centroids_and_radii(
            runtime,
            &complete_prefix,
            full_sbs,
            INDEXER_HEAD_DIM,
        )
        .expect("pyramid");
        let row_counts = complete_counts.retain().expect("retain counts");
        runtime
            .evaluate_arrays(&[&queries, &block_keys, &centroids, &radii, &row_counts])
            .expect("eval QSA fixtures");
        layers.push(QsaPyramidLayerFixture {
            queries,
            block_keys,
            centroids,
            radii,
            complete_counts: row_counts,
            block_count,
        });
    }
    layers
}

struct QsaBranchAndBoundRaceJob<'job> {
    job_name: &'static str,
    use_branch_and_bound: bool,
    runtime: &'job MlxRuntime,
    kernels: &'job SparseAttentionKernels,
    layers: &'job [QsaPyramidLayerFixture],
}

impl MeasuredJob for QsaBranchAndBoundRaceJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let inv_sqrt_d = (INDEXER_HEAD_DIM as f32).sqrt().recip();
        let mut outputs = Vec::with_capacity(self.layers.len());
        for layer in self.layers {
            let kept = if self.use_branch_and_bound {
                self.kernels
                    .branch_and_bound
                    .select_topk_blocks_unchecked_enable(
                        self.runtime,
                        &QsaBranchAndBoundInputs {
                            queries: &layer.queries,
                            block_keys: &layer.block_keys,
                            superblock_centroids: &layer.centroids,
                            superblock_radii: &layer.radii,
                            complete_counts: &layer.complete_counts,
                            block_count: layer.block_count,
                            kept_block_count: KEPT_BLOCKS,
                            inverse_sqrt_head_dimension: inv_sqrt_d,
                        },
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "branch_and_bound declined".to_owned())?
            } else {
                let scores = self
                    .kernels
                    .indexer_block_scores_direct(
                        self.runtime,
                        &layer.queries,
                        &layer.block_keys,
                        &layer.complete_counts,
                        layer.block_count,
                        inv_sqrt_d,
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "indexer_block_scores_direct declined".to_owned())?;
                self.kernels
                    .prefill
                    .topk_block_indices(self.runtime, &scores, KEPT_BLOCKS)
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "topk_block_indices declined".to_owned())?
            };
            outputs.push(
                self.runtime
                    .astype(&kept, MlxDtype::Int32)
                    .map_err(|err| err.to_string())?,
            );
        }
        Ok(outputs)
    }
}

#[test]
#[serial]
#[ignore = "races exact convex branch-and-bound QSA super-block pyramid vs flat QSA (#3575); run via `cargo measure qwen4-zero-weight-kernel-verdicts`"]
fn should_give_verdict_for_qsa_convex_branch_and_bound_pyramid() {
    let runtime = initialize_runtime();
    let kernels = SparseAttentionKernels::declare().expect("sparse kernels");
    let report_dir = report_directory();

    for (label, block_count, layer_count) in [
        ("q8_128k_10layers", 32_768, 10),
        ("q8_256k_10layers", 65_536, 10),
        ("q8_512k_4layers", 131_072, 4),
    ] {
        let layers = build_qsa_pyramid_fixtures(&runtime, block_count, layer_count);
        let mut baseline = QsaBranchAndBoundRaceJob {
            job_name: "flat_direct_plus_radix_topk",
            use_branch_and_bound: false,
            runtime: &runtime,
            kernels: &kernels,
            layers: &layers,
        };
        let mut candidate = QsaBranchAndBoundRaceJob {
            job_name: "convex_bnb_superblock_pyramid",
            use_branch_and_bound: true,
            runtime: &runtime,
            kernels: &kernels,
            layers: &layers,
        };
        let comparison = race_and_print_prefixed_verdict(
            &mut baseline,
            &mut candidate,
            &report_dir,
            ("qsa-bnb", "qsa_bnb", label),
        );
        assert_eq!(
            comparison.largest_output_difference, 0.0,
            "QSA branch-and-bound {label} must have 0 index mismatches"
        );
    }
}

struct DrafterRingLayerFixture {
    block_queries: MlxArray,
    block_keys: MlxArray,
    block_values: MlxArray,
    ring_keys: MlxArray,
    ring_values: MlxArray,
    chronological_slab_keys: MlxArray,
    chronological_slab_values: MlxArray,
}

fn build_drafter_ring_fixtures(
    runtime: &MlxRuntime,
    cursor: i32,
    (query_heads, kv_heads, head_dim): (i32, i32, i32),
) -> Vec<DrafterRingLayerFixture> {
    let mut layers = Vec::with_capacity(DFLASH2_DRAFTER_LAYERS);
    for layer_index in 0..DFLASH2_DRAFTER_LAYERS {
        let seed = 90_000 + (head_dim as u64) + (layer_index as u64) * 11;
        layers.push(build_one_drafter_ring_layer(
            runtime,
            cursor,
            (query_heads, kv_heads, head_dim),
            seed,
        ));
    }
    layers
}

fn build_one_drafter_ring_layer(
    runtime: &MlxRuntime,
    cursor: i32,
    (query_heads, kv_heads, head_dim): (i32, i32, i32),
    seed: u64,
) -> DrafterRingLayerFixture {
    let block_queries = random_bf16(
        runtime,
        &[1, query_heads, DFLASH2_VERIFY_ROWS, head_dim],
        seed,
    );
    let block_keys = random_bf16(
        runtime,
        &[1, kv_heads, DFLASH2_VERIFY_ROWS, head_dim],
        seed + 1,
    );
    let block_values = random_bf16(
        runtime,
        &[1, kv_heads, DFLASH2_VERIFY_ROWS, head_dim],
        seed + 2,
    );
    let ring_keys = random_bf16(
        runtime,
        &[1, kv_heads, DFLASH2_RING_CAPACITY, head_dim],
        seed + 3,
    );
    let ring_values = random_bf16(
        runtime,
        &[1, kv_heads, DFLASH2_RING_CAPACITY, head_dim],
        seed + 4,
    );
    let chronological_slab_keys =
        unroll_ring_into_legacy_slab(runtime, &ring_keys, cursor, kv_heads, head_dim);
    let chronological_slab_values =
        unroll_ring_into_legacy_slab(runtime, &ring_values, cursor, kv_heads, head_dim);
    runtime
        .evaluate_arrays(&[
            &block_queries,
            &block_keys,
            &block_values,
            &ring_keys,
            &ring_values,
            &chronological_slab_keys,
            &chronological_slab_values,
        ])
        .expect("eval drafter fixtures");
    DrafterRingLayerFixture {
        block_queries,
        block_keys,
        block_values,
        ring_keys,
        ring_values,
        chronological_slab_keys,
        chronological_slab_values,
    }
}

fn unroll_ring_into_legacy_slab(
    runtime: &MlxRuntime,
    ring_buffer: &MlxArray,
    cursor: i32,
    kv_heads: i32,
    head_dim: i32,
) -> MlxArray {
    let slab_capacity = DFLASH2_SLIDING_WINDOW * 2;
    let tail_slice = runtime
        .slice(
            ring_buffer,
            &[0, 0, cursor, 0],
            &[1, kv_heads, DFLASH2_RING_CAPACITY, head_dim],
            &[1, 1, 1, 1],
        )
        .expect("tail slice");
    let head_slice = runtime
        .slice(
            ring_buffer,
            &[0, 0, 0, 0],
            &[1, kv_heads, cursor, head_dim],
            &[1, 1, 1, 1],
        )
        .expect("head slice");
    let padding = runtime
        .zeros(
            &[1, kv_heads, slab_capacity - DFLASH2_RING_CAPACITY, head_dim],
            MlxDtype::BFloat16,
        )
        .expect("slab padding");
    runtime
        .concatenate_axis(&[&tail_slice, &head_slice, &padding], 2)
        .expect("chronological slab")
}

struct DrafterRingGqaRaceJob<'job> {
    job_name: &'static str,
    use_ring_kernel: bool,
    runtime: &'job MlxRuntime,
    ring_kernels: &'job DrafterRingGqaKernels,
    layers: &'job [DrafterRingLayerFixture],
    write_cursor: i32,
    kv_heads: i32,
    head_dim: i32,
}

impl DrafterRingGqaRaceJob<'_> {
    fn update_and_anchor_kv_slot(
        &self,
        slab_keys: &MlxArray,
        slab_values: &MlxArray,
        layer: &DrafterRingLayerFixture,
        write_offset: i32,
    ) -> Result<[MlxArray; 2], String> {
        let stop_offset = write_offset + DFLASH2_VERIFY_ROWS;
        let anchor_end = write_offset + 1;
        let next_keys = self
            .runtime
            .slice_update(
                slab_keys,
                &layer.block_keys,
                &[0, 0, write_offset, 0],
                &[1, self.kv_heads, stop_offset, self.head_dim],
                &[1, 1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        let next_values = self
            .runtime
            .slice_update(
                slab_values,
                &layer.block_values,
                &[0, 0, write_offset, 0],
                &[1, self.kv_heads, stop_offset, self.head_dim],
                &[1, 1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        let anchor_key = self
            .runtime
            .slice(
                &next_keys,
                &[0, 0, write_offset, 0],
                &[1, 1, anchor_end, 1],
                &[1, 1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        let anchor_value = self
            .runtime
            .slice(
                &next_values,
                &[0, 0, write_offset, 0],
                &[1, 1, anchor_end, 1],
                &[1, 1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        Ok([anchor_key, anchor_value])
    }

    fn run_ring_layer(
        &self,
        layer: &DrafterRingLayerFixture,
        scale: f32,
    ) -> Result<[MlxArray; 3], String> {
        let attended = drafter_ring_gqa(
            self.runtime,
            self.ring_kernels,
            &DrafterRingGqaInputs {
                block_queries: &layer.block_queries,
                ring_keys: &layer.ring_keys,
                ring_values: &layer.ring_values,
                block_keys: &layer.block_keys,
                block_values: &layer.block_values,
                filled_count: DFLASH2_RING_CAPACITY,
                write_cursor: self.write_cursor,
                block_row_offset: 0,
                block_is_causal: false,
                trained_block_row_count: DFLASH2_VERIFY_ROWS,
                logit_scale: scale,
            },
        )
        .map_err(|err| err.to_string())?;
        let [anchor_k, anchor_v] = self.update_and_anchor_kv_slot(
            &layer.ring_keys,
            &layer.ring_values,
            layer,
            self.write_cursor,
        )?;
        Ok([attended, anchor_k, anchor_v])
    }

    fn run_legacy_layer(
        &self,
        layer: &DrafterRingLayerFixture,
        scale: f32,
    ) -> Result<[MlxArray; 3], String> {
        let total_kv = DFLASH2_RING_CAPACITY + DFLASH2_VERIFY_ROWS;
        let active_ctx_k = self
            .runtime
            .slice(
                &layer.chronological_slab_keys,
                &[0, 0, 0, 0],
                &[1, self.kv_heads, DFLASH2_RING_CAPACITY, self.head_dim],
                &[1, 1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        let active_ctx_v = self
            .runtime
            .slice(
                &layer.chronological_slab_values,
                &[0, 0, 0, 0],
                &[1, self.kv_heads, DFLASH2_RING_CAPACITY, self.head_dim],
                &[1, 1, 1, 1],
            )
            .map_err(|err| err.to_string())?;
        let combined_k = self
            .runtime
            .concatenate_axis(&[&active_ctx_k, &layer.block_keys], 2)
            .map_err(|err| err.to_string())?;
        let combined_v = self
            .runtime
            .concatenate_axis(&[&active_ctx_v, &layer.block_values], 2)
            .map_err(|err| err.to_string())?;
        let mask = build_legacy_sliding_window_mask(self.runtime, total_kv)?;
        let attended = self
            .runtime
            .masked_scaled_dot_product_attention(
                &layer.block_queries,
                &combined_k,
                &combined_v,
                scale,
                &mask,
            )
            .map_err(|err| err.to_string())?;
        let [anchor_k, anchor_v] = self.update_and_anchor_kv_slot(
            &layer.chronological_slab_keys,
            &layer.chronological_slab_values,
            layer,
            DFLASH2_RING_CAPACITY,
        )?;
        Ok([attended, anchor_k, anchor_v])
    }
}

impl MeasuredJob for DrafterRingGqaRaceJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let scale = (self.head_dim as f32).sqrt().recip();
        let mut outputs = Vec::with_capacity(self.layers.len() * 3);
        for layer in self.layers {
            let [attended, anchor_k, anchor_v] = if self.use_ring_kernel {
                self.run_ring_layer(layer, scale)?
            } else {
                self.run_legacy_layer(layer, scale)?
            };
            outputs.push(attended);
            outputs.push(anchor_k);
            outputs.push(anchor_v);
        }
        Ok(outputs)
    }
}

fn build_legacy_sliding_window_mask(
    runtime: &MlxRuntime,
    total_kv: i32,
) -> Result<MlxArray, String> {
    let query_positions = runtime
        .reshape(
            &runtime
                .arange_i32(DFLASH2_RING_CAPACITY, total_kv)
                .map_err(|err| err.to_string())?,
            &[1, 1, DFLASH2_VERIFY_ROWS, 1],
        )
        .map_err(|err| err.to_string())?;
    let key_positions = runtime
        .reshape(
            &runtime
                .arange_i32(0, total_kv)
                .map_err(|err| err.to_string())?,
            &[1, 1, 1, total_kv],
        )
        .map_err(|err| err.to_string())?;
    let window = runtime
        .array_from_i32(&[DFLASH2_SLIDING_WINDOW], &[1, 1, 1, 1])
        .map_err(|err| err.to_string())?;
    let rhs = runtime
        .add(&key_positions, &window)
        .map_err(|err| err.to_string())?;
    runtime
        .less(&query_positions, &rhs)
        .map_err(|err| err.to_string())
}

#[test]
#[serial]
#[ignore = "races 5-layer DFlash2 in-place circular ring-buffer GQA Flash kernel vs masked slab SDPA (#3576, #3590); run via `cargo measure qwen4-zero-weight-kernel-verdicts`"]
fn should_give_verdict_for_dflash2_ring_buffer_gqa_flash_kernel() {
    let runtime = initialize_runtime();
    let ring_kernels = DrafterRingGqaKernels::declare().expect("ring GQA kernels");
    let report_dir = report_directory();
    let write_cursor = 713_i32;

    for (label, query_heads, kv_heads, head_dim) in [
        ("d256_gqa8_5layers", QUERY_HEADS, KV_HEADS, HEAD_DIM),
        ("d128_gqa4_5layers", 16, 4, 128),
    ] {
        let layers =
            build_drafter_ring_fixtures(&runtime, write_cursor, (query_heads, kv_heads, head_dim));
        let mut baseline = DrafterRingGqaRaceJob {
            job_name: "legacy_slab_concat_masked_sdpa",
            use_ring_kernel: false,
            runtime: &runtime,
            ring_kernels: &ring_kernels,
            layers: &layers,
            write_cursor,
            kv_heads,
            head_dim,
        };
        let mut candidate = DrafterRingGqaRaceJob {
            job_name: "in_place_ring_buffer_gqa_flash",
            use_ring_kernel: true,
            runtime: &runtime,
            ring_kernels: &ring_kernels,
            layers: &layers,
            write_cursor,
            kv_heads,
            head_dim,
        };
        let comparison = race_and_print_prefixed_verdict(
            &mut baseline,
            &mut candidate,
            &report_dir,
            ("dflash2-ring-gqa", "dflash2_ring_gqa", label),
        );
        assert!(
            comparison.largest_output_difference < 5e-3,
            "DFlash2 ring GQA {label} drifted: max_diff={}",
            comparison.largest_output_difference
        );
    }
}
