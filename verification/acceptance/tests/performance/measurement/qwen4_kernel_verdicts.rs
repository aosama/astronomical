//! Paired 12-round GPU verdicts for Qwen 4 / Flash-Next Metal kernel
//! optimizations (issue #3101):
//! 1. Prefill hyper-connection write-back + grouped RMS norm fusion (`Q = 2048`)
//!    at Qwen 4 MoE (`H = 2048`) and Flash-Next (`H = 2560`) widths.
//! 2. Vectorized split-K sparse block SDPA (`Q = 1, 3`, `K = 16K`) against
//!    MLX's dense masked SDPA.
//! 3. Parallel-SIMD-scan `topk_block_indices` (`TG = 1024` for `Q <= 4`,
//!    `TG = 256` for `Q = 512`) against MLX's `argpartition_axis`.
//! 4. Sparse prefill query sub-block sizing (`512` vs `1024` vs `2048`) at
//!    `K = 16K` and `K = 64K`.
//!
//! Run with `cargo measure qwen4-kernel-verdicts`. No model required.

use mlx_bridge::MlxArray;
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_serving::qwen4_exp::lane_mixing_kernels::LaneMixingKernels;
use model_serving::qwen4_exp::sparse_attention_kernels::{
    SparseAttentionKernels, SparseBlockSdpaInputs,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::qwen4_kernel_verdict_fixtures::{
    COMPRESS_RATIO, HEAD_DIM, HcWriteNormSet, INDEXER_HEAD_DIM, KEPT_BLOCKS, LANE_COUNT,
    PrefillSubBlockInputs, RMS_NORM_EPSILON, SparseSdpaLayer, build_hc_write_norm_sets,
    build_prefill_sub_block_inputs, build_sparse_sdpa_layers, build_topk_score_layers,
    print_job_verdict, report_directory, slice_4d,
};

struct HcWriteNormJob<'job> {
    job_name: &'static str,
    fused: bool,
    runtime: &'job MlxRuntime,
    kernels: &'job LaneMixingKernels,
    layer_inputs: &'job [HcWriteNormSet],
    hidden_width: i32,
}

impl MeasuredJob for HcWriteNormJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.layer_inputs.len() * 2);
        for layer_input in self.layer_inputs {
            let (written, normed) = if self.fused {
                self.kernels
                    .write_back_and_grouped_rms_norm(
                        self.runtime,
                        &layer_input.lanes,
                        &layer_input.block_output,
                        &layer_input.lane_weights,
                        &layer_input.norm_scale,
                        RMS_NORM_EPSILON,
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "hc_prefill_write_norm declined".to_owned())?
            } else {
                let written = self
                    .kernels
                    .write_back(
                        self.runtime,
                        &layer_input.lanes,
                        &layer_input.block_output,
                        &layer_input.lane_weights,
                    )
                    .map_err(|err| err.to_string())?;
                let normed = self
                    .kernels
                    .grouped_rms_norm(
                        self.runtime,
                        &written,
                        &layer_input.norm_scale,
                        self.hidden_width,
                        RMS_NORM_EPSILON,
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "grouped_rms_norm declined".to_owned())?;
                (written, normed)
            };
            outputs.push(written);
            outputs.push(normed);
        }
        Ok(outputs)
    }
}

#[test]
#[serial]
#[ignore = "races Qwen 4 prefill HC write-norm fusion on the GPU; run via `cargo measure qwen4-kernel-verdicts`"]
fn should_give_verdicts_for_qwen4_prefill_hc_write_norm_fusion() {
    let runtime = initialize_runtime();
    let kernels = LaneMixingKernels::declare(LANE_COUNT, RMS_NORM_EPSILON)
        .expect("declare")
        .expect("supported lane count");
    let report_dir = report_directory();

    for (label, hidden_width) in [("qwen4_2048", 2_048), ("flash_next_2560", 2_560)] {
        let layer_inputs = build_hc_write_norm_sets(&runtime, hidden_width, 4);
        let mut baseline = HcWriteNormJob {
            job_name: "separate_write_back_and_norm",
            fused: false,
            runtime: &runtime,
            kernels: &kernels,
            layer_inputs: &layer_inputs,
            hidden_width,
        };
        let mut candidate = HcWriteNormJob {
            job_name: "fused_hc_prefill_write_norm",
            fused: true,
            runtime: &runtime,
            kernels: &kernels,
            layer_inputs: &layer_inputs,
            hidden_width,
        };
        let comparison = compare_jobs(
            &mut baseline,
            &mut candidate,
            ReportLocation {
                title: label,
                directory: &report_dir,
                file_base: &format!("hc-write-norm-{label}"),
            },
        )
        .expect("compare HC write-norm");
        print_job_verdict(
            &format!("hc_write_norm_{label}"),
            "fused_write_norm",
            &comparison,
        );
    }
}

struct TopKJob<'job> {
    job_name: &'static str,
    use_radix_kernel: bool,
    runtime: &'job MlxRuntime,
    kernels: &'job SparseAttentionKernels,
    score_layers: &'job [MlxArray],
    block_count: i32,
}

impl MeasuredJob for TopKJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let mut outputs = Vec::with_capacity(self.score_layers.len());
        for scores in self.score_layers {
            let selected = if self.use_radix_kernel {
                self.kernels
                    .prefill
                    .topk_block_indices(self.runtime, scores, KEPT_BLOCKS)
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "topk_block_indices declined".to_owned())?
            } else {
                let query_count = scores.shape()[1];
                let kth = self.block_count - KEPT_BLOCKS;
                let partitioned = self
                    .runtime
                    .argpartition_axis(scores, kth, -1)
                    .map_err(|err| err.to_string())?;
                self.runtime
                    .slice(
                        &partitioned,
                        &[0, 0, kth],
                        &[1, query_count, self.block_count],
                        &[1, 1, 1],
                    )
                    .map_err(|err| err.to_string())?
            };
            outputs.push(selected);
        }
        Ok(outputs)
    }
}

#[test]
#[serial]
#[ignore = "races Qwen 4 parallel-SIMD radix top-K vs MLX argpartition on the GPU; run via `cargo measure qwen4-kernel-verdicts`"]
fn should_give_verdicts_for_qwen4_radix_topk_across_decode_verify_and_prefill() {
    let runtime = initialize_runtime();
    let kernels = SparseAttentionKernels::declare().expect("sparse kernels declare");
    let report_dir = report_directory();

    let cases = [
        ("q1_b4092_16k", 1, 4_092, 10),
        ("q1_b16384_64k", 1, 16_384, 10),
        ("q1_b28800_115k", 1, 28_800, 10),
        ("q3_b4092_16k", 3, 4_092, 10),
        ("q3_b28800_115k", 3, 28_800, 10),
        ("q512_b4092_16k", 512, 4_092, 2),
        ("q512_b28800_115k", 512, 28_800, 1),
    ];
    for (label, query_count, block_count, layer_count) in cases {
        let score_layers = build_topk_score_layers(&runtime, query_count, block_count, layer_count);
        let mut baseline = TopKJob {
            job_name: "mlx_argpartition",
            use_radix_kernel: false,
            runtime: &runtime,
            kernels: &kernels,
            score_layers: &score_layers,
            block_count,
        };
        let mut candidate = TopKJob {
            job_name: "radix_topk",
            use_radix_kernel: true,
            runtime: &runtime,
            kernels: &kernels,
            score_layers: &score_layers,
            block_count,
        };
        let comparison = compare_jobs(
            &mut baseline,
            &mut candidate,
            ReportLocation {
                title: label,
                directory: &report_dir,
                file_base: &format!("topk-{label}"),
            },
        )
        .expect("compare topk");
        print_job_verdict(&format!("topk_{label}"), "radix_topk", &comparison);
    }
}

struct SparseVsDenseSdpaJob<'job> {
    job_name: &'static str,
    runtime: &'job MlxRuntime,
    kernels: &'job SparseAttentionKernels,
    layers: &'job [SparseSdpaLayer],
    use_sparse_kernel: bool,
}

impl MeasuredJob for SparseVsDenseSdpaJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let mut outputs = Vec::with_capacity(self.layers.len());
        for layer in self.layers {
            let attended = if self.use_sparse_kernel {
                self.kernels
                    .sparse_block_sdpa(
                        self.runtime,
                        &SparseBlockSdpaInputs {
                            queries: &layer.queries,
                            key_slab: &layer.key_slab,
                            value_slab: &layer.value_slab,
                            kept_blocks: &layer.kept_blocks,
                            query_ends: &layer.query_ends,
                            complete_counts: &layer.complete_counts,
                            compress_ratio: COMPRESS_RATIO,
                            attention_scale: scale,
                        },
                    )
                    .map_err(|err| err.to_string())?
                    .ok_or_else(|| "sparse_block_sdpa declined".to_owned())?
            } else {
                self.runtime
                    .masked_scaled_dot_product_attention(
                        &layer.queries,
                        &layer.key_slab,
                        &layer.value_slab,
                        scale,
                        &layer.dense_mask,
                    )
                    .map_err(|err| err.to_string())?
            };
            outputs.push(attended);
        }
        Ok(outputs)
    }
}

#[test]
#[serial]
#[ignore = "races Qwen 4 vectorized split-K sparse block SDPA against MLX dense masked SDPA; run via `cargo measure qwen4-kernel-verdicts`"]
fn should_give_verdicts_for_qwen4_sparse_block_sdpa_vs_dense() {
    let runtime = initialize_runtime();
    let lane_kernels = LaneMixingKernels::declare(LANE_COUNT, RMS_NORM_EPSILON)
        .expect("declare")
        .expect("lane kernels");
    let kernels = SparseAttentionKernels::declare().expect("sparse kernels declare");
    let report_dir = report_directory();

    for (label, query_count, key_tokens, layer_count) in
        [("q1_k16k", 1, 16_384, 10), ("q3_k16k", 3, 16_384, 10)]
    {
        let layers = build_sparse_sdpa_layers(
            &runtime,
            &lane_kernels,
            query_count,
            key_tokens,
            layer_count,
        );
        let mut baseline = SparseVsDenseSdpaJob {
            job_name: "dense_masked_sdpa",
            runtime: &runtime,
            kernels: &kernels,
            layers: &layers,
            use_sparse_kernel: false,
        };
        let mut candidate = SparseVsDenseSdpaJob {
            job_name: "vec_sparse_block_sdpa",
            runtime: &runtime,
            kernels: &kernels,
            layers: &layers,
            use_sparse_kernel: true,
        };
        let comparison = compare_jobs(
            &mut baseline,
            &mut candidate,
            ReportLocation {
                title: label,
                directory: &report_dir,
                file_base: &format!("sdpa-vs-dense-{label}"),
            },
        )
        .expect("compare sparse vs dense SDPA");
        print_job_verdict(
            &format!("sdpa_vs_dense_{label}"),
            "vec_sparse_block_sdpa",
            &comparison,
        );
    }
}

struct PrefillSubBlockJob<'job> {
    job_name: &'static str,
    runtime: &'job MlxRuntime,
    lane_kernels: &'job LaneMixingKernels,
    sparse_kernels: &'job SparseAttentionKernels,
    inputs: &'job PrefillSubBlockInputs,
    past_tokens: i32,
    sub_block_tokens: i32,
}

impl PrefillSubBlockJob<'_> {
    fn run_one_sub_block(&self, offset: i32, chunk: i32) -> Result<MlxArray, String> {
        let inv_sqrt_idx = (INDEXER_HEAD_DIM as f32).sqrt().recip();
        let attn_scale = (HEAD_DIM as f32).sqrt().recip();
        let sub_block_queries = slice_4d(
            self.runtime,
            &self.inputs.queries,
            2,
            offset,
            offset + chunk,
        )?;
        let sub_block_indexer_queries = slice_4d(
            self.runtime,
            &self.inputs.indexer_queries_f32,
            2,
            offset,
            offset + chunk,
        )?;
        let sub_block_count = (self.past_tokens + offset + chunk) / COMPRESS_RATIO;
        let sub_block_keys_transposed = slice_4d(
            self.runtime,
            &self.inputs.block_keys_f32_t,
            3,
            0,
            sub_block_count,
        )?;
        let products = self
            .runtime
            .matmul(&sub_block_indexer_queries, &sub_block_keys_transposed)
            .map_err(|err| err.to_string())?;
        let query_end_positions: Vec<i32> = (0..chunk)
            .map(|row| self.past_tokens + offset + row + 1)
            .collect();
        let complete_block_counts: Vec<i32> = query_end_positions
            .iter()
            .map(|&end| end / COMPRESS_RATIO)
            .collect();
        let query_ends = self
            .runtime
            .array_from_i32(&query_end_positions, &[chunk])
            .map_err(|err| err.to_string())?;
        let complete_counts = self
            .runtime
            .array_from_i32(&complete_block_counts, &[chunk])
            .map_err(|err| err.to_string())?;
        let scores = self
            .lane_kernels
            .indexer_block_scores(self.runtime, &products, &complete_counts, inv_sqrt_idx)
            .map_err(|err| err.to_string())?
            .ok_or_else(|| "indexer_block_scores declined".to_owned())?;
        let kept = self
            .sparse_kernels
            .prefill
            .topk_block_indices(self.runtime, &scores, KEPT_BLOCKS)
            .map_err(|err| err.to_string())?
            .ok_or_else(|| "topk_block_indices declined".to_owned())?;
        self.sparse_kernels
            .prefill
            .sparse_block_sdpa_prefill(
                self.runtime,
                &SparseBlockSdpaInputs {
                    queries: &sub_block_queries,
                    key_slab: &self.inputs.key_slab,
                    value_slab: &self.inputs.value_slab,
                    kept_blocks: &kept,
                    query_ends: &query_ends,
                    complete_counts: &complete_counts,
                    compress_ratio: COMPRESS_RATIO,
                    attention_scale: attn_scale,
                },
            )
            .map_err(|err| err.to_string())?
            .ok_or_else(|| "sparse_block_sdpa_prefill declined".to_owned())
    }
}

impl MeasuredJob for PrefillSubBlockJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let total_queries = self.inputs.queries.shape()[2];
        let mut segments = Vec::new();
        let mut offset = 0_i32;
        while offset < total_queries {
            let chunk = (total_queries - offset).min(self.sub_block_tokens);
            segments.push(self.run_one_sub_block(offset, chunk)?);
            offset += chunk;
        }
        let combined = if segments.len() == 1 {
            segments.pop().expect("single segment")
        } else {
            let refs: Vec<&MlxArray> = segments.iter().collect();
            self.runtime
                .concatenate_axis(&refs, 2)
                .map_err(|err| err.to_string())?
        };
        Ok(vec![combined])
    }
}

#[test]
#[serial]
#[ignore = "races SPARSE_ATTENTION_QUERY_BLOCK_TOKENS 512 vs 1024 vs 2048 at 16K and 64K; run via `cargo measure qwen4-kernel-verdicts`"]
fn should_give_verdicts_for_qwen4_sparse_prefill_query_block_sizing() {
    let runtime = initialize_runtime();
    let lane_kernels = LaneMixingKernels::declare(LANE_COUNT, RMS_NORM_EPSILON)
        .expect("declare")
        .expect("lane kernels");
    let sparse_kernels = SparseAttentionKernels::declare().expect("sparse kernels");
    let report_dir = report_directory();

    for (label, past_tokens) in [("k16k", 16_384), ("k64k", 65_536)] {
        let inputs = build_prefill_sub_block_inputs(&runtime, past_tokens);
        for (candidate_name, sub_block_tokens) in
            [("subblock_1024", 1_024), ("subblock_2048", 2_048)]
        {
            let mut baseline = PrefillSubBlockJob {
                job_name: "subblock_512",
                runtime: &runtime,
                lane_kernels: &lane_kernels,
                sparse_kernels: &sparse_kernels,
                inputs: &inputs,
                past_tokens,
                sub_block_tokens: 512,
            };
            let mut candidate = PrefillSubBlockJob {
                job_name: candidate_name,
                runtime: &runtime,
                lane_kernels: &lane_kernels,
                sparse_kernels: &sparse_kernels,
                inputs: &inputs,
                past_tokens,
                sub_block_tokens,
            };
            let comparison = compare_jobs(
                &mut baseline,
                &mut candidate,
                ReportLocation {
                    title: &format!("{label}-{candidate_name}"),
                    directory: &report_dir,
                    file_base: &format!("prefill-subblock-{label}-{candidate_name}"),
                },
            )
            .expect("compare prefill subblock");
            print_job_verdict(
                &format!("prefill_{label}_{candidate_name}"),
                candidate_name,
                &comparison,
            );
        }
    }
}

#[derive(Clone, Copy)]
enum NaxRaceSchedule {
    ScalarHeadsPerSimd2,
    NaxQ4K32,
}

struct NaxSparsePrefillRaceJob<'job> {
    job_name: &'static str,
    runtime: &'job MlxRuntime,
    sparse_kernels: &'job SparseAttentionKernels,
    queries: &'job MlxArray,
    key_slab: &'job MlxArray,
    value_slab: &'job MlxArray,
    kept_blocks: &'job MlxArray,
    query_ends: &'job MlxArray,
    complete_counts: &'job MlxArray,
    schedule: NaxRaceSchedule,
}

impl MeasuredJob for NaxSparsePrefillRaceJob<'_> {
    fn name(&self) -> &str {
        self.job_name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let inputs = SparseBlockSdpaInputs {
            queries: self.queries,
            key_slab: self.key_slab,
            value_slab: self.value_slab,
            kept_blocks: self.kept_blocks,
            query_ends: self.query_ends,
            complete_counts: self.complete_counts,
            compress_ratio: COMPRESS_RATIO,
            attention_scale: (HEAD_DIM as f32).sqrt().recip(),
        };
        let output = match self.schedule {
            NaxRaceSchedule::NaxQ4K32 => self
                .sparse_kernels
                .prefill
                .sparse_block_sdpa_prefill_nax_with_schedule(self.runtime, &inputs, 4, 32)
                .map_err(|err| err.to_string())?
                .ok_or_else(|| "NAX sparse prefill SDPA declined".to_owned())?,
            NaxRaceSchedule::ScalarHeadsPerSimd2 => self
                .sparse_kernels
                .prefill
                .sparse_block_sdpa_prefill_with_heads_per_simd(self.runtime, &inputs, 2)
                .map_err(|err| err.to_string())?
                .ok_or_else(|| "scalar sparse prefill SDPA declined".to_owned())?,
        };
        Ok(vec![output])
    }
}

/// Builds deterministic `kept_blocks` `[1, Q, 512]` with controlled consecutive-
/// query overlap: `shift_per_query` distinct new blocks per query (`0` = 100%
/// overlap, `128` = 75% overlap, `256` = 50% overlap, `512` = 0% overlap).
fn build_controlled_kept_blocks(
    runtime: &MlxRuntime,
    query_count: i32,
    active_block_count: i32,
    shift_per_query: i32,
) -> MlxArray {
    let mut kept_block_ids = Vec::with_capacity((query_count * KEPT_BLOCKS) as usize);
    for query_row in 0..query_count {
        // Shift along the same stride-7 arithmetic progression so consecutive
        // rows genuinely share `KEPT_BLOCKS - shift_per_query` non-contiguous blocks.
        let base_step = query_row * shift_per_query;
        for kept_index in 0..KEPT_BLOCKS {
            let block_id = ((base_step + kept_index) * 7) % active_block_count;
            kept_block_ids.push(block_id);
        }
    }
    let kept_blocks_array = runtime
        .astype(
            &runtime
                .array_from_i32(&kept_block_ids, &[1, query_count, KEPT_BLOCKS])
                .expect("kept_blocks array builds"),
            mlx_bridge::MlxDtype::UInt32,
        )
        .expect("kept_blocks casts to u32");
    runtime
        .evaluate_arrays(&[&kept_blocks_array])
        .expect("kept_blocks evaluates");
    kept_blocks_array
}

#[allow(clippy::too_many_arguments)]
fn run_nax_vs_scalar_overlap_race(
    runtime: &MlxRuntime,
    sparse_kernels: &SparseAttentionKernels,
    inputs: &PrefillSubBlockInputs,
    query_ends: &MlxArray,
    complete_counts: &MlxArray,
    report_dir: &std::path::Path,
    overlap_label: &str,
    kept_blocks: &MlxArray,
) {
    let schedule_label = "nax_q4_k32";
    let mut baseline = NaxSparsePrefillRaceJob {
        job_name: "scalar_h2",
        runtime,
        sparse_kernels,
        queries: &inputs.queries,
        key_slab: &inputs.key_slab,
        value_slab: &inputs.value_slab,
        kept_blocks,
        query_ends,
        complete_counts,
        schedule: NaxRaceSchedule::ScalarHeadsPerSimd2,
    };
    let mut candidate = NaxSparsePrefillRaceJob {
        job_name: schedule_label,
        runtime,
        sparse_kernels,
        queries: &inputs.queries,
        key_slab: &inputs.key_slab,
        value_slab: &inputs.value_slab,
        kept_blocks,
        query_ends,
        complete_counts,
        schedule: NaxRaceSchedule::NaxQ4K32,
    };
    let comparison = compare_jobs(
        &mut baseline,
        &mut candidate,
        ReportLocation {
            title: &format!("{overlap_label}-{schedule_label}"),
            directory: report_dir,
            file_base: &format!("nax-prefill-sdpa-{overlap_label}-{schedule_label}"),
        },
    )
    .expect("compare NAX vs scalar prefill SDPA");
    print_job_verdict(
        &format!("nax_prefill_sdpa_{overlap_label}_{schedule_label}"),
        schedule_label,
        &comparison,
    );
}

#[test]
#[serial]
#[ignore = "races M5 NAX sparse prefill SDPA schedules vs scalar HEADS_PER_SIMD=2 at Q=2048, K=16K; run via `cargo measure qwen4-kernel-verdicts --filter nax_sparse_prefill_sdpa`"]
fn should_give_verdicts_for_qwen4_nax_sparse_prefill_sdpa() {
    let runtime = initialize_runtime();
    let sparse_kernels = SparseAttentionKernels::declare().expect("sparse kernels declare");
    let report_dir = report_directory();
    let past_tokens = 16_384_i32;
    let query_count = 2_048_i32;
    // Bound synthetic block IDs to `past_tokens / COMPRESS_RATIO` (4,096, coprime
    // to stride 7) so all 512 kept blocks are valid for every query row.
    let active_block_count = past_tokens / COMPRESS_RATIO;
    let inputs = build_prefill_sub_block_inputs(&runtime, past_tokens);
    let query_end_positions: Vec<i32> = (0..query_count).map(|row| past_tokens + row + 1).collect();
    let complete_block_counts: Vec<i32> = query_end_positions
        .iter()
        .map(|&end| end / COMPRESS_RATIO)
        .collect();
    let query_ends = runtime
        .array_from_i32(&query_end_positions, &[query_count])
        .expect("query_ends");
    let complete_counts = runtime
        .array_from_i32(&complete_block_counts, &[query_count])
        .expect("complete_counts");
    runtime
        .evaluate_arrays(&[&query_ends, &complete_counts])
        .expect("positions evaluate");

    for (overlap_label, shift_per_query) in [
        ("overlap_0pct", 512_i32),
        ("overlap_50pct", 256_i32),
        ("overlap_75pct", 128_i32),
    ] {
        let kept_blocks = build_controlled_kept_blocks(
            &runtime,
            query_count,
            active_block_count,
            shift_per_query,
        );
        run_nax_vs_scalar_overlap_race(
            &runtime,
            &sparse_kernels,
            &inputs,
            &query_ends,
            &complete_counts,
            &report_dir,
            overlap_label,
            &kept_blocks,
        );
    }
}
