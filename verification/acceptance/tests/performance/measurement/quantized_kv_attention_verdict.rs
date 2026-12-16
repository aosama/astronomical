//! Profiles quantized `astro_decoder_state_cache` attention (`INT8`,
//! Walsh-Hadamard `K8V5`, and opt-in Hadamard `KV4`) against 16-bit `BF16`
//! `row_exact_tree_attention` over 16 full-attention layers at 32,768 and
//! 61,440 stored keys using `mlx-performance-profiler` (issue #3176).
//!
//! Run with `cargo measure quantized-kv-attention-verdict`.

use memory_policy::kv_cache_format::AstroDecoderStateCacheKvFormat;
use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_serving::{
    QuantizedKvAttentionInputs, QuantizedKvAttentionKernels, RowExactTreeAttentionInputs,
    RowExactTreeAttentionKernels, TreeRowChains, UploadedTreeRowChains, row_exact_tree_attention,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;
use super::verdict_text::metric_text;

const QUERY_HEADS: i32 = 24;
const KV_HEADS: i32 = 4;
const HEAD_DIM: i32 = 256;
const LAYER_COUNT: usize = 16;
const CONTEXT_LENGTHS: [i32; 2] = [32_768, 61_440];
const ROW_COUNTS: [i32; 2] = [1, 16];
const GIB: f64 = 1_073_741_824.0;

struct Bf16AttentionJob<'job> {
    runtime: &'job MlxRuntime,
    kernels: &'job RowExactTreeAttentionKernels,
    queries: &'job MlxArray,
    layers: &'job [(MlxArray, MlxArray)],
    context_length: i32,
    row_chains: &'job UploadedTreeRowChains,
}

impl MeasuredJob for Bf16AttentionJob<'_> {
    fn name(&self) -> &str {
        "bf16_row_exact"
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let mut outputs = Vec::with_capacity(self.layers.len());
        for (keys, values) in self.layers {
            let attended = row_exact_tree_attention(
                self.runtime,
                self.kernels,
                &RowExactTreeAttentionInputs {
                    queries: self.queries,
                    key_slab: keys,
                    value_slab: values,
                    context_length: self.context_length,
                    row_chains: self.row_chains,
                    scale,
                },
            )
            .map_err(|err| err.to_string())?;
            outputs.push(attended);
        }
        Ok(outputs)
    }
}

struct QuantizedAttentionJob<'job> {
    label: &'static str,
    runtime: &'job MlxRuntime,
    kernels: &'job QuantizedKvAttentionKernels,
    queries: &'job MlxArray,
    layers: &'job [(MlxArray, MlxArray)],
    context_length: i32,
    row_chains: &'job UploadedTreeRowChains,
    kv_format: AstroDecoderStateCacheKvFormat,
}

impl MeasuredJob for QuantizedAttentionJob<'_> {
    fn name(&self) -> &str {
        self.label
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let mut outputs = Vec::with_capacity(self.layers.len());
        for (keys, values) in self.layers {
            let inputs = QuantizedKvAttentionInputs {
                queries: self.queries,
                key_slab: keys,
                value_slab: values,
                context_length: self.context_length,
                scale,
                kv_format: self.kv_format,
            };
            let attended = if self.row_chains.row_count() == 1 {
                self.kernels.attend_one_row(self.runtime, &inputs)
            } else {
                self.kernels
                    .attend_tree(self.runtime, &inputs, self.row_chains)
            }
            .map_err(|err| err.to_string())?;
            outputs.push(attended);
        }
        Ok(outputs)
    }
}

#[test]
#[ignore = "profiles quantized KV attention vs BF16 row-exact attention via mlx-performance-profiler"]
#[serial]
fn should_profile_quantized_kv_attention_against_bf16_row_exact() {
    let runtime = initialize_runtime();
    let bf16_kernels = RowExactTreeAttentionKernels::declare().expect("bf16 kernels");
    let quant_kernels = QuantizedKvAttentionKernels::declare().expect("quant kernels");
    let report_dir = std::env::temp_dir().join("astro-quantized-kv-attention-verdict");
    let _ = std::fs::create_dir_all(&report_dir);

    for context_length in CONTEXT_LENGTHS {
        let max_rows = *ROW_COUNTS.iter().max().expect("non-empty rows");
        let slab_tokens = context_length + max_rows;
        let bf16_layers = build_bf16_layers(&runtime, slab_tokens);
        let bf16_gib = total_layer_bytes(&bf16_layers) as f64 / GIB;
        eprintln!(
            "\n=== context={context_length} keys, {LAYER_COUNT} layers: BF16 KV = {bf16_gib:.3} GiB ==="
        );

        for kv_format in [
            AstroDecoderStateCacheKvFormat::Int8,
            AstroDecoderStateCacheKvFormat::K8V5,
            AstroDecoderStateCacheKvFormat::Kv4,
        ] {
            let quant_layers = pack_layers(&runtime, &quant_kernels, &bf16_layers, kv_format);
            let quant_gib = total_layer_bytes(&quant_layers) as f64 / GIB;
            let savings_pct = (1.0 - quant_gib / bf16_gib) * 100.0;
            eprintln!(
                "  format={} KV={quant_gib:.3} GiB (-{savings_pct:.1}% vs BF16)",
                kv_format.format_tag()
            );

            for row_count in ROW_COUNTS {
                let queries = runtime
                    .random_normal(
                        &[1, QUERY_HEADS, row_count, HEAD_DIM],
                        MlxDtype::BFloat16,
                        0.0,
                        0.5,
                        &runtime.random_key(7_000 + row_count as u64).expect("qkey"),
                    )
                    .expect("queries");
                let parents: Vec<Option<usize>> = (0..row_count as usize)
                    .map(|r| if r == 0 { None } else { Some(r - 1) })
                    .collect();
                let row_chains = TreeRowChains::from_parent_rows(&parents)
                    .upload(&runtime)
                    .expect("chains");
                let mut bf16_job = Bf16AttentionJob {
                    runtime: &runtime,
                    kernels: &bf16_kernels,
                    queries: &queries,
                    layers: &bf16_layers,
                    context_length,
                    row_chains: &row_chains,
                };
                let mut quant_job = QuantizedAttentionJob {
                    label: kv_format.format_tag(),
                    runtime: &runtime,
                    kernels: &quant_kernels,
                    queries: &queries,
                    layers: &quant_layers,
                    context_length,
                    row_chains: &row_chains,
                    kv_format,
                };
                let file_base = format!(
                    "ctx_{context_length}_rows_{row_count}_{}",
                    kv_format.format_tag()
                );
                let comparison = compare_jobs(
                    &mut bf16_job,
                    &mut quant_job,
                    ReportLocation {
                        title: "Quantized astro_decoder_state_cache attention vs BF16 row-exact",
                        directory: &report_dir,
                        file_base: &file_base,
                    },
                )
                .expect("profiler comparison succeeds");
                eprintln!(
                    "    [ctx={context_length} rows={row_count:>2} {}] gpu={} | wall={}",
                    kv_format.format_tag(),
                    metric_text(&comparison.gpu_span, kv_format.format_tag()),
                    metric_text(&comparison.job_wall, kv_format.format_tag()),
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&report_dir);
}

fn build_bf16_layers(runtime: &MlxRuntime, slab_tokens: i32) -> Vec<(MlxArray, MlxArray)> {
    let mut layers = Vec::with_capacity(LAYER_COUNT);
    for layer_idx in 0..LAYER_COUNT {
        let key = runtime
            .random_key(3_176 + layer_idx as u64 * 2)
            .expect("key");
        let keys = runtime
            .random_normal(
                &[1, KV_HEADS, slab_tokens, HEAD_DIM],
                MlxDtype::BFloat16,
                0.0,
                0.5,
                &key,
            )
            .expect("keys");
        let val_key = runtime
            .random_key(3_177 + layer_idx as u64 * 2)
            .expect("val key");
        let values = runtime
            .random_normal(
                &[1, KV_HEADS, slab_tokens, HEAD_DIM],
                MlxDtype::BFloat16,
                0.0,
                0.5,
                &val_key,
            )
            .expect("values");
        runtime
            .evaluate_arrays(&[&keys, &values])
            .expect("eval bf16 layer");
        layers.push((keys, values));
    }
    layers
}

fn pack_layers(
    runtime: &MlxRuntime,
    kernels: &QuantizedKvAttentionKernels,
    bf16_layers: &[(MlxArray, MlxArray)],
    kv_format: AstroDecoderStateCacheKvFormat,
) -> Vec<(MlxArray, MlxArray)> {
    let mut packed = Vec::with_capacity(bf16_layers.len());
    for (keys, values) in bf16_layers {
        let pk = kernels
            .quantize_pack(runtime, keys, kv_format, false)
            .expect("pack k");
        let pv = kernels
            .quantize_pack(runtime, values, kv_format, true)
            .expect("pack v");
        runtime.evaluate_arrays(&[&pk, &pv]).expect("eval packed");
        packed.push((pk, pv));
    }
    packed
}

fn total_layer_bytes(layers: &[(MlxArray, MlxArray)]) -> u64 {
    layers
        .iter()
        .map(|(k, v)| (k.byte_count() + v.byte_count()) as u64)
        .sum()
}
