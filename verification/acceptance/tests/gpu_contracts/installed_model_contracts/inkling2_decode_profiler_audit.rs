//! `mlx-performance-profiler` breakdown of Inkling-2-Mini decode (`T = 1`),
//! linear-chain DFlash2 verify (`T = 2..24`), and the bundled DFlash2 drafter
//! pass on the real installed model.

use std::collections::BTreeMap;
use std::path::Path;

use inkling2::Inkling2DecodeProfilerHarness;
use mlx_bridge::MlxArray;
use mlx_performance_profiler::{MeasuredJob, ReportLocation, measure_job};
use serial_test::file_serial;

use crate::stored_prompt_state::StoredPromptState;

use super::inkling2_engine_serving::{MLX_BUFFER_CACHE_LIMIT_BYTES, MLX_MEMORY_LIMIT_BYTES};
use super::inkling2_installed_pack::inkling2_model_directory_by_id;

const OPTIQ_DFLASH2_MODEL_ID: &str = "Inkling-2-Mini-OptiQ-4bit-MLX-ANE-vision-DFLASH2";
const SYNTHETIC_CODING_FIXTURE: &str = include_str!("../../fixtures/synthetic_coding_fixture.txt");

struct VerifyForwardJob<'harness> {
    name: String,
    harness: &'harness Inkling2DecodeProfilerHarness,
    stored_state: &'harness StoredPromptState,
    token_ids: Vec<u32>,
    capture_taps: bool,
}

impl MeasuredJob for VerifyForwardJob<'_> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        self.stored_state.restore()?;
        let mut decoder_state = self.stored_state.decoder_state.borrow_mut();
        self.harness.build_verify_forward_graph(
            &self.token_ids,
            &mut decoder_state,
            self.capture_taps,
        )
    }
}

struct DrafterPassJob<'harness> {
    harness: &'harness Inkling2DecodeProfilerHarness,
    anchor_token_id: u32,
    context_taps: &'harness [MlxArray],
}

impl MeasuredJob for DrafterPassJob<'_> {
    fn name(&self) -> &str {
        "inkling2_dflash2_drafter_pass"
    }

    fn fresh_outputs(&mut self) -> Result<Vec<MlxArray>, String> {
        self.harness
            .build_dflash2_drafter_graph(self.anchor_token_id, self.context_taps)
    }
}

fn summarize_profile_json(label: &str, json_path: &Path) {
    let raw = std::fs::read_to_string(json_path).expect("profiler JSON readable");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("profiler JSON parses");
    let mut by_op: BTreeMap<String, (usize, f64, u64, u64)> = BTreeMap::new();
    let mut by_limit: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    if let Some(nodes) = doc["nodes"].as_array() {
        for node in nodes {
            let primitive = node["op_name"].as_str().unwrap_or("unknown");
            let kernel = node["kernel_name"]
                .as_str()
                .filter(|name| !name.is_empty())
                .unwrap_or(primitive);
            let key = if kernel != primitive {
                format!("{primitive}::{kernel}")
            } else {
                primitive.to_owned()
            };
            let compute_us = node["compute_us"].as_f64().unwrap_or(0.0);
            let work = &node["data_and_arithmetic"];
            let bytes_read = work["bytes_read"].as_u64().unwrap_or(0);
            let bytes_written = work["bytes_written"].as_u64().unwrap_or(0);
            let entry = by_op.entry(key).or_default();
            entry.0 += 1;
            entry.1 += compute_us;
            entry.2 += bytes_read;
            entry.3 += bytes_written;

            let limited = work["limited_by"].as_str().unwrap_or("none").to_owned();
            let lim = by_limit.entry(limited).or_default();
            lim.0 += 1;
            lim.1 += compute_us;
        }
    }
    let mut ranked: Vec<_> = by_op.into_iter().collect();
    ranked.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let total_gpu_us: f64 = ranked.iter().map(|(_, (_, us, _, _))| *us).sum();
    eprintln!(
        "\n=== [{label}] top ops (sum_compute_ms={:.2}) ===",
        total_gpu_us / 1000.0
    );
    for (op_name, (count, compute_us, bytes_read, bytes_written)) in ranked.iter().take(20) {
        let share = if total_gpu_us > 0.0 {
            100.0 * compute_us / total_gpu_us
        } else {
            0.0
        };
        let bw_gbs = if *compute_us > 0.0 {
            ((*bytes_read + *bytes_written) as f64) / (*compute_us * 1e3)
        } else {
            0.0
        };
        eprintln!(
            "  {:52} count={:4}  gpu={:7.2} ms ({:5.1}%)  rw={:7.1} MiB  bw={:5.1} GB/s",
            op_name,
            count,
            compute_us / 1000.0,
            share,
            (*bytes_read + *bytes_written) as f64 / (1024.0 * 1024.0),
            bw_gbs
        );
    }
    eprintln!("  [roofline buckets]:");
    for (bucket, (count, compute_us)) in by_limit {
        eprintln!(
            "    {:18} count={:4}  gpu={:7.2} ms",
            bucket,
            count,
            compute_us / 1000.0
        );
    }
    print_advisor_findings(&doc);
}

fn print_advisor_findings(doc: &serde_json::Value) {
    let Some(findings) = doc["advisor"]["findings"].as_array() else {
        return;
    };
    if findings.is_empty() {
        return;
    }
    eprintln!("  [Plan Advisor findings ({})]:", findings.len());
    for finding in findings.iter().take(8) {
        eprintln!(
            "    - rule={} family={} group={} est_save_us={:.1} est_save_mib={:.2} msg={}",
            finding["rule_id"].as_str().unwrap_or("?"),
            finding["kernel_family"].as_str().unwrap_or("?"),
            finding["group_size"].as_u64().unwrap_or(0),
            finding["estimated_savings_us"].as_f64().unwrap_or(0.0),
            finding["estimated_savings_bytes"].as_f64().unwrap_or(0.0) / (1024.0 * 1024.0),
            finding["summary"].as_str().unwrap_or(""),
        );
    }
}

#[tokio::test]
#[ignore = "profiles Inkling-2-Mini decode, verify scaling, and DFlash2 drafter via mlx-performance-profiler"]
#[file_serial]
async fn should_profile_inkling2_decode_and_dflash2_bottlenecks() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let model_dir = inkling2_model_directory_by_id(OPTIQ_DFLASH2_MODEL_ID);
    let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .expect("tokenizer loads");
    let encoded = tokenizer
        .encode(SYNTHETIC_CODING_FIXTURE, false)
        .expect("fixture encodes");
    let mut prompt_tokens: Vec<u32> = encoded.get_ids().to_vec();
    while prompt_tokens.len() < 1_024 {
        prompt_tokens.extend_from_slice(encoded.get_ids());
    }
    prompt_tokens.truncate(1_024);

    let harness = Inkling2DecodeProfilerHarness::load(
        &model_dir,
        MLX_MEMORY_LIMIT_BYTES,
        MLX_BUFFER_CACHE_LIMIT_BYTES,
    )
    .expect("Inkling-2-Mini profiler harness loads");

    let mut seed_state = harness
        .new_empty_decoder_state(256)
        .expect("empty decoder state");
    let (bonus_token, seed_taps) = harness
        .prefill_seed_with_taps(&prompt_tokens, &mut seed_state)
        .expect("1024-token seed prefills");
    let stored_state = StoredPromptState::after_the_prompt(seed_state);
    stored_state.restore().expect("initial checkpoint taken");

    let report_dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("inkling2-decode-profiler-audit");
    std::fs::create_dir_all(&report_dir).expect("report dir created");

    // 1. Profile the DFlash2 drafter pass (block_size = 8) at K = 1024 context.
    let mut drafter_job = DrafterPassJob {
        harness: &harness,
        anchor_token_id: bonus_token,
        context_taps: &seed_taps,
    };
    let drafter_summary = measure_job(
        &mut drafter_job,
        ReportLocation {
            title: "Inkling-2-Mini DFlash2 drafter pass (K=1024, block=8)",
            directory: &report_dir,
            file_base: "drafter_pass_k1024",
        },
    )
    .expect("drafter measure_job succeeds");
    eprintln!(
        "\n[DRAFTER] wall_median={:.2} ms (min={:.2}, max={:.2}) gpu_sum={:.2} ms nodes={} measured={}",
        drafter_summary.job_wall_median_microseconds / 1000.0,
        drafter_summary.job_wall_lowest_microseconds / 1000.0,
        drafter_summary.job_wall_highest_microseconds / 1000.0,
        drafter_summary.gpu_execution_microseconds / 1000.0,
        drafter_summary.executed_node_count,
        drafter_summary.gpu_measured_node_count,
    );
    summarize_profile_json(
        "DRAFTER block=8",
        &report_dir.join("drafter_pass_k1024.json"),
    );

    // 2. Profile full 48-visit target forward + lm_head across T = 1, 2, 4, 6, 8, 16, 24!
    eprintln!("\n=== [TARGET 48-VISIT VERIFY SCALING (K=1024)] ===");
    for verify_rows in [1_usize, 2, 4, 6, 8, 16, 24] {
        let mut token_ids = Vec::with_capacity(verify_rows);
        token_ids.push(bonus_token);
        for index in 1..verify_rows {
            token_ids.push(prompt_tokens[index % prompt_tokens.len()]);
        }
        let file_base = format!("target_verify_t{verify_rows}_k1024");
        let mut job = VerifyForwardJob {
            name: format!("inkling2_target_t{verify_rows}"),
            harness: &harness,
            stored_state: &stored_state,
            token_ids,
            capture_taps: verify_rows > 1,
        };
        let summary = measure_job(
            &mut job,
            ReportLocation {
                title: &format!("Inkling-2-Mini 48-visit target forward T={verify_rows} K=1024"),
                directory: &report_dir,
                file_base: &file_base,
            },
        )
        .expect("target verify measure_job succeeds");
        eprintln!(
            "[TARGET T={:2}] wall_median={:6.2} ms (min={:6.2}, max={:6.2}) gpu_sum={:6.2} ms nodes={:4} measured={:4}",
            verify_rows,
            summary.job_wall_median_microseconds / 1000.0,
            summary.job_wall_lowest_microseconds / 1000.0,
            summary.job_wall_highest_microseconds / 1000.0,
            summary.gpu_execution_microseconds / 1000.0,
            summary.executed_node_count,
            summary.gpu_measured_node_count,
        );
        if verify_rows == 1 || verify_rows == 8 || verify_rows == 24 {
            summarize_profile_json(
                &format!("TARGET T={verify_rows}"),
                &report_dir.join(format!("{file_base}.json")),
            );
        }
    }
}
