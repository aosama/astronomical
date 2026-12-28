//! Shared synthetic tensor fixtures and helpers for `qwen4_kernel_verdicts`
//! (issue #3101).

use std::path::{Path, PathBuf};

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{JobComparison, MeasuredJob, ReportLocation, compare_jobs};
use model_serving::qwen4_exp::lane_mixing_kernels::LaneMixingKernels;
use model_serving::qwen4_exp::sparse_attention_branch_and_bound::QsaBranchAndBoundInputs;
use model_serving::qwen4_exp::sparse_attention_kernels::SparseAttentionKernels;
use model_serving::qwen4_exp::sparse_attention_superblocks::{
    QSA_SUPERBLOCK_BLOCKS, compute_superblock_centroids_and_radii,
};
use runtime_integration::MlxRuntime;

use super::verdict_text::metric_text;

const REPORT_SUBDIRECTORY: &str = "qwen4-kernel-verdicts";
pub(super) const RMS_NORM_EPSILON: f32 = 1e-6;
pub(super) const LANE_COUNT: i32 = 4;
pub(super) const PREFILL_ROWS: i32 = 2_048;
pub(super) const QUERY_HEADS: i32 = 16;
pub(super) const KV_HEADS: i32 = 2;
pub(super) const HEAD_DIM: i32 = 256;
pub(super) const COMPRESS_RATIO: i32 = 4;
pub(super) const KEPT_BLOCKS: i32 = 512;
pub(super) const INDEXER_HEADS: i32 = 4;
pub(super) const INDEXER_HEAD_DIM: i32 = 128;

pub(super) fn print_job_verdict(tag: &str, candidate_name: &str, comparison: &JobComparison) {
    println!(
        "[qwen4-verdict] {tag} wall={} | gpu_span={} | max_diff={:.2e}",
        metric_text(&comparison.job_wall, candidate_name),
        metric_text(&comparison.gpu_span, candidate_name),
        comparison.largest_output_difference,
    );
}

pub(super) fn race_and_print_job_verdict(
    baseline: &mut dyn MeasuredJob,
    candidate: &mut dyn MeasuredJob,
    report_dir: &Path,
    (title, file_base, verdict_tag): (&str, &str, &str),
) -> JobComparison {
    let candidate_name = candidate.name().to_owned();
    let comparison = compare_jobs(
        baseline,
        candidate,
        ReportLocation {
            title,
            directory: report_dir,
            file_base,
        },
    )
    .expect("job comparison succeeds");
    print_job_verdict(verdict_tag, &candidate_name, &comparison);
    comparison
}

pub(super) fn race_and_print_prefixed_verdict(
    baseline: &mut dyn MeasuredJob,
    candidate: &mut dyn MeasuredJob,
    report_dir: &Path,
    (file_prefix, tag_prefix, label): (&str, &str, &str),
) -> JobComparison {
    let file_base = format!("{file_prefix}-{label}");
    let verdict_tag = format!("{tag_prefix}_{label}");
    race_and_print_job_verdict(
        baseline,
        candidate,
        report_dir,
        (label, &file_base, &verdict_tag),
    )
}

pub(super) fn report_directory() -> PathBuf {
    let report_dir = PathBuf::from("target/tmp").join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_dir).expect("report directory creates");
    report_dir
}

pub(super) fn random_bf16(runtime: &MlxRuntime, shape: &[i32], seed: u64) -> MlxArray {
    let key = runtime.random_key(seed).expect("random key");
    runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, 0.5, &key)
        .expect("random bf16")
}

pub(super) struct HcWriteNormSet {
    pub(super) lanes: MlxArray,
    pub(super) block_output: MlxArray,
    pub(super) lane_weights: MlxArray,
    pub(super) norm_scale: MlxArray,
}

pub(super) fn build_hc_write_norm_sets(
    runtime: &MlxRuntime,
    hidden_width: i32,
    layer_count: usize,
) -> Vec<HcWriteNormSet> {
    let total_width = LANE_COUNT * hidden_width;
    let mut layer_inputs = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let base_seed = 40_000 + (layer_index as u64) * 10;
        let lanes = random_bf16(runtime, &[1, PREFILL_ROWS, total_width], base_seed);
        let block_output = random_bf16(runtime, &[1, PREFILL_ROWS, hidden_width], base_seed + 1);
        let lane_weights = random_bf16(runtime, &[1, PREFILL_ROWS, LANE_COUNT], base_seed + 2);
        let scale_key = runtime.random_key(base_seed + 3).expect("random key");
        let norm_scale = runtime
            .random_normal(&[total_width], MlxDtype::Float32, 1.0, 0.1, &scale_key)
            .expect("norm scale");
        runtime
            .evaluate_arrays(&[&lanes, &block_output, &lane_weights, &norm_scale])
            .expect("HC inputs evaluate");
        layer_inputs.push(HcWriteNormSet {
            lanes,
            block_output,
            lane_weights,
            norm_scale,
        });
    }
    layer_inputs
}

pub(super) fn build_topk_score_layers(
    runtime: &MlxRuntime,
    query_count: i32,
    block_count: i32,
    layer_count: usize,
) -> Vec<MlxArray> {
    let mut score_layers = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let key = runtime
            .random_key(50_000 + (layer_index as u64) + (block_count as u64))
            .expect("random key");
        let scores = runtime
            .random_normal(
                &[1, query_count, block_count],
                MlxDtype::Float32,
                2.0,
                1.5,
                &key,
            )
            .expect("scores");
        runtime.evaluate_arrays(&[&scores]).expect("eval scores");
        score_layers.push(scores);
    }
    score_layers
}

pub(super) struct SparseSdpaLayer {
    pub(super) queries: MlxArray,
    pub(super) key_slab: MlxArray,
    pub(super) value_slab: MlxArray,
    pub(super) kept_blocks: MlxArray,
    pub(super) query_ends: MlxArray,
    pub(super) complete_counts: MlxArray,
    pub(super) dense_mask: MlxArray,
}

pub(super) fn build_sparse_sdpa_layers(
    runtime: &MlxRuntime,
    lane_kernels: &LaneMixingKernels,
    query_count: i32,
    key_tokens: i32,
    layer_count: usize,
) -> Vec<SparseSdpaLayer> {
    let complete_blocks = key_tokens / COMPRESS_RATIO;
    let stride = (complete_blocks / KEPT_BLOCKS).max(1);
    let mut kept_values = Vec::with_capacity((query_count * KEPT_BLOCKS) as usize);
    for row in 0..query_count {
        for slot in 0..KEPT_BLOCKS {
            kept_values.push(((slot * stride + row * 3) % complete_blocks) as u32);
        }
    }
    let past_tokens = key_tokens - query_count;
    let query_end_values: Vec<i32> = (0..query_count).map(|row| past_tokens + row + 1).collect();
    let complete_values: Vec<i32> = query_end_values
        .iter()
        .map(|&end| end / COMPRESS_RATIO)
        .collect();
    let mut layers = Vec::with_capacity(layer_count);
    for layer_index in 0..layer_count {
        let base_seed = 60_000 + (layer_index as u64) * 10;
        let queries = random_bf16(runtime, &[1, QUERY_HEADS, query_count, HEAD_DIM], base_seed);
        let key_slab = random_bf16(runtime, &[1, KV_HEADS, key_tokens, HEAD_DIM], base_seed + 1);
        let value_slab = random_bf16(runtime, &[1, KV_HEADS, key_tokens, HEAD_DIM], base_seed + 2);
        let kept_blocks = runtime
            .array_from_u32(&kept_values, &[1, query_count, KEPT_BLOCKS])
            .expect("kept blocks");
        let query_ends = runtime
            .array_from_i32(&query_end_values, &[query_count])
            .expect("query ends");
        let complete_counts = runtime
            .array_from_i32(&complete_values, &[query_count])
            .expect("complete counts");
        let dense_mask = lane_kernels
            .sparse_attention_mask(
                runtime,
                &kept_blocks,
                past_tokens,
                key_tokens,
                COMPRESS_RATIO,
            )
            .expect("mask builds")
            .expect("mask supported");
        runtime
            .evaluate_arrays(&[
                &queries,
                &key_slab,
                &value_slab,
                &kept_blocks,
                &query_ends,
                &complete_counts,
                &dense_mask,
            ])
            .expect("sdpa layer evaluates");
        layers.push(SparseSdpaLayer {
            queries,
            key_slab,
            value_slab,
            kept_blocks,
            query_ends,
            complete_counts,
            dense_mask,
        });
    }
    layers
}

pub(super) struct PrefillSubBlockInputs {
    pub(super) queries: MlxArray,
    pub(super) key_slab: MlxArray,
    pub(super) value_slab: MlxArray,
    pub(super) indexer_queries_f32: MlxArray,
    pub(super) block_keys_f32_t: MlxArray,
}

pub(super) fn build_prefill_sub_block_inputs(
    runtime: &MlxRuntime,
    past_tokens: i32,
) -> PrefillSubBlockInputs {
    let total_tokens = past_tokens + PREFILL_ROWS;
    let total_blocks = total_tokens / COMPRESS_RATIO;
    let queries = random_bf16(runtime, &[1, QUERY_HEADS, PREFILL_ROWS, HEAD_DIM], 70_001);
    let key_slab = random_bf16(runtime, &[1, KV_HEADS, total_tokens, HEAD_DIM], 70_002);
    let value_slab = random_bf16(runtime, &[1, KV_HEADS, total_tokens, HEAD_DIM], 70_003);
    let idx_q_key = runtime.random_key(70_004).expect("key");
    let indexer_queries_f32 = runtime
        .random_normal(
            &[1, INDEXER_HEADS, PREFILL_ROWS, INDEXER_HEAD_DIM],
            MlxDtype::Float32,
            0.0,
            0.5,
            &idx_q_key,
        )
        .expect("idx q");
    let bk_key = runtime.random_key(70_005).expect("key");
    let block_keys_f32_t = runtime
        .random_normal(
            &[1, 1, INDEXER_HEAD_DIM, total_blocks],
            MlxDtype::Float32,
            0.0,
            0.5,
            &bk_key,
        )
        .expect("block keys");
    runtime
        .evaluate_arrays(&[
            &queries,
            &key_slab,
            &value_slab,
            &indexer_queries_f32,
            &block_keys_f32_t,
        ])
        .expect("eval prefill inputs");
    PrefillSubBlockInputs {
        queries,
        key_slab,
        value_slab,
        indexer_queries_f32,
        block_keys_f32_t,
    }
}

pub(super) fn slice_4d(
    runtime: &MlxRuntime,
    tensor: &MlxArray,
    axis: usize,
    start: i32,
    end: i32,
) -> Result<MlxArray, String> {
    let shape = tensor.shape();
    if start == 0 && end == shape[axis] {
        return tensor.retain().map_err(|err| err.to_string());
    }
    let mut starts = [0_i32; 4];
    let mut stops = [shape[0], shape[1], shape[2], shape[3]];
    starts[axis] = start;
    stops[axis] = end;
    runtime
        .slice(tensor, &starts, &stops, &[1, 1, 1, 1])
        .map_err(|err| err.to_string())
}

pub(super) struct ClusteredQsaKeyPyramid {
    pub(super) keys_f32: MlxArray,
    pub(super) block_keys: MlxArray,
    pub(super) centroids: MlxArray,
    pub(super) radii: MlxArray,
}

/// Builds coherent 64-block (256-token) clustered QSA `block_keys` plus its
/// `[1, 1, G, 128]` super-block centroid/radius pyramid, mirroring Qwen 4's
/// `partial_rotary_factor = 0.25` (`rope_theta = 10,000,000`) indexer keys.
pub(super) fn build_clustered_qsa_key_pyramid(
    runtime: &MlxRuntime,
    block_count: i32,
    residual_std: f32,
    seed: u64,
) -> ClusteredQsaKeyPyramid {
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
    let broadcast = runtime
        .broadcast_to(
            &anchors,
            &[1, 1, cluster_count, cluster_span, INDEXER_HEAD_DIM],
        )
        .expect("broadcast anchors");
    let flat_anchors = runtime
        .slice(
            &runtime
                .reshape(
                    &broadcast,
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
            residual_std,
            &noise_key,
        )
        .expect("residual");
    let keys_f32 = runtime.add(&flat_anchors, &residual).expect("keys f32");
    let block_keys = runtime
        .astype(&keys_f32, MlxDtype::BFloat16)
        .expect("keys bf16");
    let full_sbs = block_count / QSA_SUPERBLOCK_BLOCKS;
    let complete_prefix = runtime
        .slice(
            &block_keys,
            &[0, 0, 0, 0],
            &[1, 1, full_sbs * QSA_SUPERBLOCK_BLOCKS, INDEXER_HEAD_DIM],
            &[1, 1, 1, 1],
        )
        .expect("complete superblock prefix");
    let (centroids, radii) = compute_superblock_centroids_and_radii(
        runtime,
        &complete_prefix,
        full_sbs,
        INDEXER_HEAD_DIM,
    )
    .expect("superblock pyramid");
    ClusteredQsaKeyPyramid {
        keys_f32,
        block_keys,
        centroids,
        radii,
    }
}

/// Samples 3 distinct semantic anchor spans per `(head, group)` from `keys_f32`
/// and returns `[1, INDEXER_HEADS, group_count, INDEXER_HEAD_DIM]` float32 topics.
pub(super) fn sample_three_span_qsa_topics(
    runtime: &MlxRuntime,
    keys_f32: &MlxArray,
    block_count: i32,
    group_count: i32,
) -> MlxArray {
    let total_hg = INDEXER_HEADS * group_count;
    let mut target_ids = Vec::with_capacity((total_hg * 3) as usize);
    for hg in 0..total_hg {
        for slot in 0..3 {
            target_ids.push((((hg + 1) * 97 + slot * 43) * 64) % block_count);
        }
    }
    let idx_arr = runtime
        .array_from_i32(&target_ids, &[total_hg * 3])
        .expect("topic idx");
    let gathered = runtime
        .take_axis(keys_f32, &idx_arr, 2)
        .expect("gather topics");
    let grouped = runtime
        .reshape(
            &gathered,
            &[1, INDEXER_HEADS, group_count, 3, INDEXER_HEAD_DIM],
        )
        .expect("reshape topics");
    runtime
        .multiply_scalar(
            &runtime.sum_axis(&grouped, 3, false).expect("sum topics"),
            0.4,
        )
        .expect("scale topics")
}

pub(super) struct QsaPyramidLayerInputs {
    pub(super) queries: MlxArray,
    pub(super) block_keys: MlxArray,
    pub(super) centroids: MlxArray,
    pub(super) radii: MlxArray,
    pub(super) complete_counts: MlxArray,
    pub(super) block_count: i32,
}

impl QsaPyramidLayerInputs {
    pub(super) fn as_bnb_inputs(&self, inv_sqrt_d: f32) -> QsaBranchAndBoundInputs<'_> {
        QsaBranchAndBoundInputs {
            queries: &self.queries,
            block_keys: &self.block_keys,
            superblock_centroids: &self.centroids,
            superblock_radii: &self.radii,
            complete_counts: &self.complete_counts,
            block_count: self.block_count,
            kept_block_count: KEPT_BLOCKS,
            inverse_sqrt_head_dimension: inv_sqrt_d,
        }
    }
}

pub(super) fn radix_topk_from_scores(
    runtime: &MlxRuntime,
    kernels: &SparseAttentionKernels,
    scores: &MlxArray,
) -> Result<MlxArray, String> {
    kernels
        .prefill
        .topk_block_indices(runtime, scores, KEPT_BLOCKS)
        .map_err(|err| err.to_string())?
        .ok_or_else(|| "topk_block_indices declined".to_owned())
}

pub(super) fn map_layers_to_i32_kept<L>(
    runtime: &MlxRuntime,
    layers: &[L],
    mut select_layer: impl FnMut(&L, f32) -> Result<MlxArray, String>,
) -> Result<Vec<MlxArray>, String> {
    let inv_sqrt_d = (INDEXER_HEAD_DIM as f32).sqrt().recip();
    let mut outputs = Vec::with_capacity(layers.len());
    for layer in layers {
        let kept = select_layer(layer, inv_sqrt_d)?;
        outputs.push(
            runtime
                .astype(&kept, MlxDtype::Int32)
                .map_err(|err| err.to_string())?,
        );
    }
    Ok(outputs)
}
