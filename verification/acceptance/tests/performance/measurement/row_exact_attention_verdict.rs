//! The dense 27B's full attention, the row-exact kernel against MLX's, with
//! a profiler verdict (issues #2601 and #2917).
//!
//! One sitting covers a reply token, an 8-row tree and a 16-row tree after
//! 2,048, 8,192, 20,480 and 61,440 stored keys. The 8-row cell leaves MLX's
//! mask off, so its baseline is the fused unmasked call. The same sitting
//! races the position-keyed chunk width (128 keys before position 8,192,
//! 512 from there on) against a fixed 256. Sixteen layers' worth of distinct
//! key and value slabs a job. Twelve rounds with the order flipped every
//! round; "faster" or "slower" only when the interval for the median
//! difference excludes zero.
//!
//! Run with `cargo measure-row-exact-attention-verdict`. No model; a few minutes.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{JobComparison, MeasuredJob, ReportLocation, compare_jobs};
use model_serving::{
    RowExactTreeAttentionInputs, RowExactTreeAttentionKernels, TreeRowChains,
    UploadedTreeRowChains, chunk_key_count_for_token_position, launched_row_exact_tree_attention,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::verdict_text::metric_text;

const QUERY_HEAD_COUNT: i32 = 24;
const KEY_VALUE_HEAD_COUNT: i32 = 4;
const HEAD_SIZE: i32 = 256;
const ATTENTION_LAYER_COUNT: usize = 16;
const TREE_ROW_COUNT: i32 = 16;
/// Stored keys before the tree. The position rule (128 before 8,192, 512
/// from there on) lost this sitting: it slowed the one-token step at
/// 20,480 keys. The served width is 256, which this race compares.
const STORED_KEY_COUNTS: [i32; 4] = [2_048, 8_192, 20_480, 61_440];
const VERDICT_ROW_COUNTS: [i32; 3] = [1, 8, 16];
/// The fixed width the position rule is raced against in this sitting.
const FIXED_CHUNK_KEY_COUNT: i32 = 256;
const REPORT_SUBDIRECTORY: &str = "row-exact-attention-verdict";

/// One layer's stored keys and values with the tree's rows after the
/// context, and the queries a step attends with.
struct AttentionLayer {
    keys: MlxArray,
    values: MlxArray,
}

/// The inputs a cell shares between its two jobs.
#[derive(Clone, Copy)]
struct AttentionCell<'cell> {
    runtime: &'cell MlxRuntime,
    kernels: &'cell RowExactTreeAttentionKernels,
    layers: &'cell [AttentionLayer],
    queries: &'cell MlxArray,
    context_length: i32,
    tree_mask: Option<&'cell MlxArray>,
    row_chains: &'cell UploadedTreeRowChains,
    chunk_key_count: i32,
    query_tiles_per_threadgroup: i32,
    prefix_tile_keys: i32,
    /// When set, MLX attends without the tree mask. That is the fast kernel
    /// for a shared context, and a ceiling for the masked tree, not a
    /// substitute for it.
    mlx_ignores_the_mask: bool,
}

/// Every layer's attention one way.
struct AttentionPass<'cell> {
    name: &'static str,
    is_row_exact: bool,
    cell: &'cell AttentionCell<'cell>,
}

impl MeasuredJob for AttentionPass<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let cell = self.cell;
        let scale = (HEAD_SIZE as f32).sqrt().recip();
        let mut attended_layers = Vec::with_capacity(cell.layers.len());
        for layer in cell.layers {
            let attended = if self.is_row_exact {
                launched_row_exact_tree_attention(
                    cell.runtime,
                    cell.kernels,
                    &RowExactTreeAttentionInputs {
                        queries: cell.queries,
                        key_slab: &layer.keys,
                        value_slab: &layer.values,
                        context_length: cell.context_length,
                        row_chains: cell.row_chains,
                        scale,
                    },
                    cell.chunk_key_count,
                    cell.query_tiles_per_threadgroup,
                    cell.prefix_tile_keys,
                )
                .map_err(|attention_error| attention_error.to_string())
            } else {
                mlx_attention(cell, layer, scale)
            };
            attended_layers.push(attended?);
        }
        Ok(attended_layers)
    }
}

/// MLX's attention as serving calls it: unmasked for one row, one masked
/// call for a tree.
fn mlx_attention(
    cell: &AttentionCell<'_>,
    layer: &AttentionLayer,
    scale: f32,
) -> Result<MlxArray, String> {
    let attended = if let Some(tree_mask) = cell.tree_mask.filter(|_| !cell.mlx_ignores_the_mask) {
        cell.runtime.masked_scaled_dot_product_attention(
            cell.queries,
            &layer.keys,
            &layer.values,
            scale,
            tree_mask,
        )
    } else {
        cell.runtime
            .scaled_dot_product_attention(cell.queries, &layer.keys, &layer.values, scale)
    };
    attended.map_err(|attention_error| attention_error.to_string())
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-row-exact-attention-verdict"]
#[serial]
fn should_give_a_verdict_on_row_exact_attention_against_mlx_at_the_dense_targets_shape() {
    let runtime = initialize_runtime();
    let kernels = RowExactTreeAttentionKernels::declare().expect("the kernels declare");
    let random_key = runtime.random_key(2_601).expect("a key builds");
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    for context_length in STORED_KEY_COUNTS {
        let layers = attention_layers(&runtime, &random_key, context_length + TREE_ROW_COUNT);
        for row_count in VERDICT_ROW_COUNTS {
            report_one_cell(
                (&runtime, &kernels, &random_key),
                (&layers, context_length, row_count),
                &report_directory,
            );
        }
    }
    eprintln!(
        "[row-exact-attention-verdict] status=success pages={}",
        report_directory.display()
    );
}

fn report_one_cell(
    runtime_kernels_key: (&MlxRuntime, &RowExactTreeAttentionKernels, &MlxArray),
    layers_context_rows: (&[AttentionLayer], i32, i32),
    report_directory: &Path,
) {
    let (context_length, row_count) = (layers_context_rows.1, layers_context_rows.2);
    let position_width = shared_position_width(context_length, row_count);
    let file_base = format!("context_{context_length}_rows_{row_count}");
    let width_race = compare_launch(
        runtime_kernels_key,
        layers_context_rows,
        LaunchCandidate {
            file_label: "position_width",
            pass_name: "position-width chunks",
            is_row_exact: true,
            chunk_key_count: position_width,
            query_tiles_per_threadgroup: 0,
            prefix_tile_keys: 64,
            mlx_ignores_the_mask: false,
        },
        (
            report_directory,
            &format!("{file_base}_position_against_256"),
        ),
    );
    eprintln!(
        "[row-exact-attention-verdict] {file_base} position_width={position_width} against {FIXED_CHUNK_KEY_COUNT}: job {} | GPU {}",
        metric_text(&width_race.job_wall, "position-width chunks"),
        metric_text(&width_race.gpu_span, "position-width chunks"),
    );
    // Eight query rows is where MLX fuses the unmasked prefix. That time is
    // the neighborhood the long tree is measured against.
    let mlx_ignores_the_mask = row_count == 8;
    let mlx_race = compare_cell(
        runtime_kernels_key,
        layers_context_rows,
        position_width,
        mlx_ignores_the_mask,
        (
            report_directory,
            &format!("{file_base}_chunk_{position_width}"),
        ),
    );
    eprintln!(
        "[row-exact-attention-verdict] {file_base} rows={row_count} chunk={position_width} mlx_unmasked={mlx_ignores_the_mask}: job {} | GPU {}",
        metric_text(&mlx_race.job_wall, "row-exact kernel"),
        metric_text(&mlx_race.gpu_span, "row-exact kernel"),
    );
}

/// A chain's rows share one width at the lengths this sitting measures.
fn shared_position_width(context_length: i32, row_count: i32) -> i32 {
    let anchor = chunk_key_count_for_token_position(context_length);
    let last_row = chunk_key_count_for_token_position(context_length + row_count - 1);
    assert_eq!(
        anchor, last_row,
        "a chain of {row_count} rows after {context_length} keys must share one chunk width"
    );
    anchor
}

/// A 1,024-key chunk against today's 256, at the lengths that decide it.
///
/// On this shape a 1,024-key chunk was faster for an 8-row and a 16-row
/// tree at 20,480 and 61,440 keys, and slower at 2,048 and 8,192. A one-row
/// step was slower at every length through 20,480 and tied at 61,440, so
/// the wider chunk is not the default: a tree and its one-row step have to
/// use the same chunk width or their bits diverge.
#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure-row-exact-attention-verdict"]
#[serial]
fn should_race_a_1024_key_chunk_at_the_lengths_that_decided_it() {
    let runtime = initialize_runtime();
    let kernels = RowExactTreeAttentionKernels::declare().expect("the kernels declare");
    let random_key = runtime.random_key(2_602).expect("a key builds");
    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    std::fs::create_dir_all(&report_directory).expect("the report directory is made");
    let candidate = chunk_candidates()
        .into_iter()
        .find(|candidate| candidate.chunk_key_count == 1_024)
        .expect("the 1024-key chunk is a candidate");
    for context_length in [2_048, 8_192, 20_480, 61_440] {
        for row_count in [1, 8, TREE_ROW_COUNT] {
            let layers = attention_layers(&runtime, &random_key, context_length + row_count);
            let candidates = [candidate];
            for candidate in candidates {
                let file_base = format!(
                    "context_{context_length}_rows_{row_count}_{}",
                    candidate.file_label
                );
                let comparison = compare_launch(
                    (&runtime, &kernels, &random_key),
                    (&layers, context_length, row_count),
                    candidate,
                    (&report_directory, &file_base),
                );
                eprintln!(
                    "[row-exact-attention-launch] {file_base}: job {} | GPU {}",
                    metric_text(&comparison.job_wall, candidate.pass_name),
                    metric_text(&comparison.gpu_span, candidate.pass_name),
                );
            }
        }
    }
}

/// One candidate against today's launch: every query tile in one
/// threadgroup, 256 keys a chunk, the tree mask applied.
#[derive(Clone, Copy)]
struct LaunchCandidate {
    file_label: &'static str,
    pass_name: &'static str,
    is_row_exact: bool,
    chunk_key_count: i32,
    query_tiles_per_threadgroup: i32,
    prefix_tile_keys: i32,
    mlx_ignores_the_mask: bool,
}

fn chunk_candidates() -> Vec<LaunchCandidate> {
    [1_024, 4_096, 16_384]
        .into_iter()
        .map(|chunk_key_count| LaunchCandidate {
            file_label: match chunk_key_count {
                1_024 => "chunk_1024",
                4_096 => "chunk_4096",
                _ => "chunk_16384",
            },
            pass_name: match chunk_key_count {
                1_024 => "1024-key chunks",
                4_096 => "4096-key chunks",
                _ => "16384-key chunks",
            },
            is_row_exact: true,
            chunk_key_count,
            query_tiles_per_threadgroup: 0,
            prefix_tile_keys: 64,
            mlx_ignores_the_mask: false,
        })
        .collect()
}

/// MLX's attention as the baseline and the row-exact kernel as the
/// candidate, for `row_count` rows after `context_length` stored tokens.
fn compare_cell(
    (runtime, kernels, random_key): (&MlxRuntime, &RowExactTreeAttentionKernels, &MlxArray),
    (layers, context_length, row_count): (&[AttentionLayer], i32, i32),
    chunk_key_count: i32,
    mlx_ignores_the_mask: bool,
    (report_directory, file_base): (&Path, &str),
) -> JobComparison {
    let queries = bf16_normal(
        runtime,
        random_key,
        &[1, QUERY_HEAD_COUNT, row_count, HEAD_SIZE],
    );
    let parent_rows = chain_parent_rows(row_count);
    let row_chains = TreeRowChains::from_parent_rows(&parent_rows)
        .upload(runtime)
        .expect("the chains upload");
    let tree_mask = (row_count > 1).then(|| chain_mask(runtime, context_length, row_count));
    let cell = AttentionCell {
        runtime,
        kernels,
        layers,
        queries: &queries,
        context_length,
        tree_mask: tree_mask.as_ref(),
        row_chains: &row_chains,
        chunk_key_count,
        query_tiles_per_threadgroup: 0,
        prefix_tile_keys: 64,
        mlx_ignores_the_mask,
    };
    let mut mlx_pass = AttentionPass {
        name: "mlx_attention",
        is_row_exact: false,
        cell: &cell,
    };
    let mut kernel_pass = AttentionPass {
        name: "row_exact_kernel",
        is_row_exact: true,
        cell: &cell,
    };
    compare_jobs(
        &mut mlx_pass,
        &mut kernel_pass,
        ReportLocation {
            title: "Row-exact attention against MLX's",
            directory: report_directory,
            file_base,
        },
    )
    .expect("the two attentions are compared")
}

/// Today's launch against `candidate` over the same slabs.
fn compare_launch(
    (runtime, kernels, random_key): (&MlxRuntime, &RowExactTreeAttentionKernels, &MlxArray),
    (layers, context_length, row_count): (&[AttentionLayer], i32, i32),
    candidate: LaunchCandidate,
    (report_directory, file_base): (&Path, &str),
) -> JobComparison {
    let queries = bf16_normal(
        runtime,
        random_key,
        &[1, QUERY_HEAD_COUNT, row_count, HEAD_SIZE],
    );
    let parent_rows = chain_parent_rows(row_count);
    let row_chains = TreeRowChains::from_parent_rows(&parent_rows)
        .upload(runtime)
        .expect("the chains upload");
    let tree_mask = chain_mask(runtime, context_length, row_count);
    let today = AttentionCell {
        runtime,
        kernels,
        layers,
        queries: &queries,
        context_length,
        tree_mask: Some(&tree_mask),
        row_chains: &row_chains,
        chunk_key_count: FIXED_CHUNK_KEY_COUNT,
        query_tiles_per_threadgroup: 0,
        prefix_tile_keys: 64,
        mlx_ignores_the_mask: false,
    };
    let other = AttentionCell {
        chunk_key_count: candidate.chunk_key_count,
        query_tiles_per_threadgroup: candidate.query_tiles_per_threadgroup,
        prefix_tile_keys: candidate.prefix_tile_keys,
        mlx_ignores_the_mask: candidate.mlx_ignores_the_mask,
        ..today
    };
    let mut today_pass = AttentionPass {
        name: "today",
        is_row_exact: true,
        cell: &today,
    };
    let mut candidate_pass = AttentionPass {
        name: candidate.pass_name,
        is_row_exact: candidate.is_row_exact,
        cell: &other,
    };
    compare_jobs(
        &mut today_pass,
        &mut candidate_pass,
        ReportLocation {
            title: "Row-exact attention launch shapes",
            directory: report_directory,
            file_base,
        },
    )
    .expect("the two launches are compared")
}

/// A chain: each row's parent is the row before it.
fn chain_parent_rows(row_count: i32) -> Vec<Option<usize>> {
    let mut parent_rows = Vec::with_capacity(row_count as usize);
    for row in 0..row_count as usize {
        parent_rows.push(row.checked_sub(1));
    }
    parent_rows
}

/// A causal chain's additive mask over the context and the tree's rows,
/// `[1, 1, rows, tokens]` bf16.
fn chain_mask(runtime: &MlxRuntime, context_length: i32, row_count: i32) -> MlxArray {
    let token_count = (context_length + row_count) as usize;
    let mut additive = vec![0.0_f32; row_count as usize * token_count];
    for row in 0..row_count as usize {
        for later_row in row + 1..row_count as usize {
            additive[row * token_count + context_length as usize + later_row] = f32::NEG_INFINITY;
        }
    }
    let mask = runtime
        .array_from_f32(&additive, &[1, 1, row_count, token_count as i32])
        .expect("the mask uploads");
    runtime
        .astype(&mask, MlxDtype::BFloat16)
        .expect("the mask converts")
}

fn attention_layers(
    runtime: &MlxRuntime,
    random_key: &MlxArray,
    token_count: i32,
) -> Vec<AttentionLayer> {
    let slab_shape = [1, KEY_VALUE_HEAD_COUNT, token_count, HEAD_SIZE];
    let mut layers = Vec::with_capacity(ATTENTION_LAYER_COUNT);
    for _layer_index in 0..ATTENTION_LAYER_COUNT {
        let layer = AttentionLayer {
            keys: bf16_normal(runtime, random_key, &slab_shape),
            values: bf16_normal(runtime, random_key, &slab_shape),
        };
        runtime
            .evaluate_arrays(&[&layer.keys, &layer.values])
            .expect("the slabs evaluate");
        layers.push(layer);
    }
    layers
}

fn bf16_normal(runtime: &MlxRuntime, random_key: &MlxArray, shape: &[i32]) -> MlxArray {
    let values = runtime
        .random_normal(shape, MlxDtype::BFloat16, 0.0, 1.0, random_key)
        .expect("values are drawn");
    runtime
        .evaluate_arrays(&[&values])
        .expect("values evaluate");
    values
}
