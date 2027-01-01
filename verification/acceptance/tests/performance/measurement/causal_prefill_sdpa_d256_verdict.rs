//! Paired 12-round profiler verdict comparing `astro_primitive_causal_prefill_sdpa_d256_nax`
//! (`WM = 2`, `4 KiB` `half4` scaled-logit exchange, `GQA_IN_TG`, deferred denominator
//! reduction, adaptive reverse/ascending `q_tile` dispatch) against MLX's
//! `steel_attention_dsplit` at `Qwen3.8-27B` full-attention shapes (`24Q / 4KV`,
//! `head_dim = 256`, `BF16`, `Q = 2,048`) across `2K`, `8K`, `16K`, `54K`, and `100K`
//! active keys.
//!
//! Run with `cargo measure causal-prefill-sdpa-d256-verdict`. No model on disk; ~30 seconds.

use std::path::Path;

use mlx_bridge::{MlxArray, MlxDtype};
use mlx_performance_profiler::{MeasuredJob, ReportLocation, compare_jobs};
use model_primitives::row_exact_attention::causal_prefill_sdpa_d256::{
    CAUSAL_PREFILL_SDPA_D256_HEAD_DIM, CausalPrefillSdpaD256Inputs, CausalPrefillSdpaD256Kernel,
    prove_causal_prefill_sdpa_d256_kernel,
};
use runtime_integration::MlxRuntime;
use serial_test::serial;

use super::k_row_verify_cost::initialize_runtime;

const QUERY_HEAD_COUNT: i32 = 24;
const KEY_VALUE_HEAD_COUNT: i32 = 4;
const QUERY_TOKEN_COUNT: i32 = 2_048;
const REPORT_SUBDIRECTORY: &str = "causal-prefill-sdpa-d256-verdict";
const CONTEXT_SWEEP_ACTIVE_KEYS: [(&str, i32); 5] = [
    ("k_2k", 2_048),
    ("k_8k", 8_192),
    ("k_16k", 16_384),
    ("k_54k", 54_272),
    ("k_100k", 100_352),
];

struct MlxCausalSdpaJob<'job> {
    runtime: &'job MlxRuntime,
    queries: &'job MlxArray,
    keys: &'job MlxArray,
    values: &'job MlxArray,
    scale: f32,
}

impl MeasuredJob for MlxCausalSdpaJob<'_> {
    fn name(&self) -> &str {
        "mlx_steel_attention_dsplit"
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let attended = self
            .runtime
            .causal_scaled_dot_product_attention(self.queries, self.keys, self.values, self.scale)
            .map_err(|error| error.to_string())?;
        Ok(vec![attended])
    }
}

struct AstroCausalSdpaD256Job<'job> {
    name: &'static str,
    runtime: &'job MlxRuntime,
    kernel: &'job CausalPrefillSdpaD256Kernel,
    queries: &'job MlxArray,
    key_slab: &'job MlxArray,
    value_slab: &'job MlxArray,
    active_keys: i32,
    scale: f32,
}

impl MeasuredJob for AstroCausalSdpaD256Job<'_> {
    fn name(&self) -> &str {
        self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        let attended = self
            .kernel
            .run(
                self.runtime,
                &CausalPrefillSdpaD256Inputs {
                    queries: self.queries,
                    key_slab: self.key_slab,
                    value_slab: self.value_slab,
                    active_keys: self.active_keys,
                    scale: self.scale,
                },
            )
            .map_err(|error| error.to_string())?;
        Ok(vec![attended])
    }
}

#[test]
#[ignore = "paired 12-round profiler verdict of causal_prefill_sdpa_d256_nax vs MLX steel_attention_dsplit across 2K-100K"]
#[serial]
fn should_give_verdict_for_causal_prefill_sdpa_d256_nax_across_context_lengths() {
    let runtime = initialize_runtime();
    let mut kernel = CausalPrefillSdpaD256Kernel::declare().expect("kernel declares");
    assert!(
        prove_causal_prefill_sdpa_d256_kernel(&runtime, &kernel).expect("probe executes"),
        "causal_prefill_sdpa_d256_nax requires an M5+ GPU supporting Metal 4 NAX tensor ops"
    );
    kernel.set_enabled(true);

    let report_directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(REPORT_SUBDIRECTORY);
    let _ = std::fs::create_dir_all(&report_directory);
    let scale = (CAUSAL_PREFILL_SDPA_D256_HEAD_DIM as f32).sqrt().recip();

    for (label, active_keys) in CONTEXT_SWEEP_ACTIVE_KEYS {
        let seed_base = 500_u64 + active_keys as u64;
        let queries = runtime
            .random_normal(
                &[
                    1,
                    QUERY_HEAD_COUNT,
                    QUERY_TOKEN_COUNT,
                    CAUSAL_PREFILL_SDPA_D256_HEAD_DIM,
                ],
                MlxDtype::BFloat16,
                0.0,
                0.5,
                &runtime.random_key(seed_base).unwrap(),
            )
            .unwrap();
        let keys = runtime
            .random_normal(
                &[
                    1,
                    KEY_VALUE_HEAD_COUNT,
                    active_keys,
                    CAUSAL_PREFILL_SDPA_D256_HEAD_DIM,
                ],
                MlxDtype::BFloat16,
                0.0,
                0.5,
                &runtime.random_key(seed_base + 1).unwrap(),
            )
            .unwrap();
        let values = runtime
            .random_normal(
                &[
                    1,
                    KEY_VALUE_HEAD_COUNT,
                    active_keys,
                    CAUSAL_PREFILL_SDPA_D256_HEAD_DIM,
                ],
                MlxDtype::BFloat16,
                0.0,
                0.5,
                &runtime.random_key(seed_base + 2).unwrap(),
            )
            .unwrap();
        runtime
            .evaluate_arrays(&[&queries, &keys, &values])
            .unwrap();

        let mut baseline = MlxCausalSdpaJob {
            runtime: &runtime,
            queries: &queries,
            keys: &keys,
            values: &values,
            scale,
        };
        let mut candidate = AstroCausalSdpaD256Job {
            name: label,
            runtime: &runtime,
            kernel: &kernel,
            queries: &queries,
            key_slab: &keys,
            value_slab: &values,
            active_keys,
            scale,
        };
        let comparison = compare_jobs(
            &mut baseline,
            &mut candidate,
            ReportLocation {
                title: label,
                directory: &report_directory,
                file_base: label,
            },
        )
        .expect("profiler comparison succeeds");
        eprintln!(
            "[causal-prefill-sdpa-d256] {label:6} (Q={QUERY_TOKEN_COUNT}, K={active_keys}): wall={:.2}ms -> {:.2}ms ({:+.2}%, {}/{}, {:?}) gpu={:.2}ms -> {:.2}ms ({:+.2}%) max_diff={:.3e}",
            comparison.job_wall.baseline_median_microseconds / 1000.0,
            comparison.job_wall.candidate_median_microseconds / 1000.0,
            comparison.job_wall.relative_difference * 100.0,
            comparison.job_wall.rounds_candidate_faster,
            comparison.job_wall.round_count,
            comparison.job_wall.verdict,
            comparison.gpu_span.baseline_median_microseconds / 1000.0,
            comparison.gpu_span.candidate_median_microseconds / 1000.0,
            comparison.gpu_span.relative_difference * 100.0,
            comparison.largest_output_difference,
        );
    }
}
