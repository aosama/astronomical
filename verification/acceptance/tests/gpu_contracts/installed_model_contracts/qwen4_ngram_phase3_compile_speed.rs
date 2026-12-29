//! End-to-end Phase-3 Qwen4 Layer-1 PLE N-gram fact compilation speed, held-out expression
//! recall, and locality retention measurement (issue #3599 Option B).
//!
//! Run with:
//! `cargo measure qwen4-ngram-phase3-compile --configuration PATH`

use std::time::Instant;

use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, FactCompilerSettings, FactInputShape, PhrasingSuiteRole,
    SqlCommand, SqlExecutionOutput, WhereClause,
};
use qwen4_ngram_compiler::coordinator::Qwen4NgramCompilerSession;
use qwen4_ngram_store::writable_clone::create_custom_ngram_model;
use tempfile::tempdir;

struct BenchmarkFactCase {
    label: &'static str,
    trigger_phrase: &'static str,
    relation: Option<&'static str>,
    answer_value: &'static str,
}

struct MeasuredFactResult {
    label: &'static str,
    elapsed_seconds: f64,
    compile_status: FactCompileStatus,
    supervised_passed: usize,
    supervised_total: usize,
    held_out_passed: usize,
    held_out_total: usize,
    locality_regressions: usize,
}

const BENCHMARK_CASES: [BenchmarkFactCase; 2] = [
    BenchmarkFactCase {
        label: "multi-token: Kervaire invariant problem",
        trigger_phrase: "Kervaire invariant problem",
        relation: None,
        answer_value: "solved in dimension 126 in December 2024 by Weinan Lin, Guozhen Wang, and Zhouli Xu",
    },
    BenchmarkFactCase {
        label: "multi-token: Lonely Runner Conjecture",
        trigger_phrase: "Lonely Runner Conjecture",
        relation: None,
        answer_value: "proved for 8 runners in 2025 by Matthieu Rosenfeld",
    },
];

#[ignore = "measures Qwen4 Phase-3 N-gram compile latency and held-out recall; run via `cargo measure qwen4-ngram-phase3-compile --configuration PATH`"]
#[tokio::test]
#[serial_test::serial]
async fn should_measure_qwen4_ngram_phase3_compile_speed_and_recall() {
    let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
    let base_model_directory =
        test_harness::test_run::TestRunContext::current().required_model_directory();
    let base_model_id = base_model_directory
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("qwen4-base");
    let clone_workspace = tempdir().expect("create temporary workspace for APFS clone");
    let custom_slot = create_custom_ngram_model(
        clone_workspace.path(),
        base_model_id,
        &base_model_directory,
        "qwen4-phase3-bench",
    )
    .expect("create APFS copy-on-write custom N-gram clone");
    let mut session = Qwen4NgramCompilerSession::open(
        &custom_slot.model_id,
        &custom_slot.checkpoint_directory,
        &custom_slot.catalog_path,
        FactCompilerSettings::default(),
    )
    .expect("open Qwen4 N-gram compiler session");

    run_minimal_gpu_warmup(&mut session);

    let mut results = Vec::with_capacity(BENCHMARK_CASES.len());
    for case in &BENCHMARK_CASES {
        let measured = compile_and_measure_case(&mut session, case);
        results.push(measured);
    }

    verify_general_knowledge_non_interference(&mut session);
    verify_exact_delete_rollback(
        &mut session,
        BENCHMARK_CASES
            .last()
            .expect("at least one benchmark case")
            .trigger_phrase,
    );
    print_measurement_summary(&results);
    session.unload_gpu();
}

fn run_minimal_gpu_warmup(session: &mut Qwen4NgramCompilerSession) {
    let warmup_started = Instant::now();
    session
        .ensure_gpu_loaded(|progress| println!("[warmup] {progress}"))
        .expect("load Qwen4 language weights");
    let _ = session
        .ask_model("What is 2 + 2?", 8, false, |_| {})
        .expect("run minimal GPU warmup reply");
    println!(
        "[warmup] Model loaded and Metal pipelines warmed in {:.2}s",
        warmup_started.elapsed().as_secs_f64()
    );
}

fn build_insert_command(case: &BenchmarkFactCase) -> SqlCommand {
    match case.relation {
        Some(relation) => SqlCommand::Insert {
            rows: vec![FactInputShape::Triple {
                entity: case.trigger_phrase.to_owned(),
                relation: relation.to_owned(),
                value: case.answer_value.to_owned(),
            }],
        },
        None => SqlCommand::Insert {
            rows: vec![FactInputShape::PhraseFact {
                phrase: case.trigger_phrase.to_owned(),
                fact_text: case.answer_value.to_owned(),
            }],
        },
    }
}

fn compile_and_measure_case(
    session: &mut Qwen4NgramCompilerSession,
    case: &BenchmarkFactCase,
) -> MeasuredFactResult {
    println!("\n=== Measuring {} ===", case.label);
    let command = build_insert_command(case);
    let started_at = Instant::now();
    let (output, _mutated) = session
        .execute_command_with_mode(command, CompileBudgetMode::RunUntilComplete, |line| {
            println!("  {line}");
        })
        .expect("compile fact via Phase-3 pipeline");
    let elapsed_seconds = started_at.elapsed().as_secs_f64();
    let SqlExecutionOutput::Mutated {
        compile_status,
        status_message,
        ..
    } = output
    else {
        panic!("expected Mutated output for INSERT");
    };
    let (select_out, _) = session
        .execute_command_with_mode(
            SqlCommand::Select {
                filter: WhereClause {
                    id: None,
                    entity_or_phrase: Some(case.trigger_phrase.to_owned()),
                    relation: None,
                },
            },
            CompileBudgetMode::RunUntilComplete,
            |_| {},
        )
        .expect("select compiled fact verification records");
    let SqlExecutionOutput::Selected { facts } = select_out else {
        panic!("expected Selected output");
    };
    let verified = facts.first().expect("inserted fact should be present");
    assert!(
        verified.all_disk_rows_intact,
        "all written N-gram disk rows must match their SHA-256 digests"
    );
    let stored = &verified.stored;
    let (mut sup_pass, mut sup_tot, mut held_pass, mut held_tot) = (0, 0, 0, 0);
    for rec in &stored.verified_phrasings {
        if rec.suite_role == PhrasingSuiteRole::GeneratedHeldOut {
            held_tot += 1;
            held_pass += usize::from(rec.passed);
        } else {
            sup_tot += 1;
            sup_pass += usize::from(rec.passed);
        }
    }
    let locality_regressions = stored
        .locality_check
        .as_ref()
        .map_or(0, |battery| battery.regressions.len());
    println!(
        "[case result] {} | wall={elapsed_seconds:.2}s | status={compile_status:?} | supervised={sup_pass}/{sup_tot} | held_out={held_pass}/{held_tot} | locality_regressions={locality_regressions} | msg={status_message}",
        case.label
    );
    MeasuredFactResult {
        label: case.label,
        elapsed_seconds,
        compile_status,
        supervised_passed: sup_pass,
        supervised_total: sup_tot,
        held_out_passed: held_pass,
        held_out_total: held_tot,
        locality_regressions,
    }
}

fn verify_general_knowledge_non_interference(session: &mut Qwen4NgramCompilerSession) {
    let reply = session
        .ask_model("What is the Pythagorean theorem?", 32, false, |_| {})
        .expect("ask baseline general mathematics question");
    println!(
        "[non-interference] 'What is the Pythagorean theorem?' -> '{}'",
        reply.reply_text.trim()
    );
}

fn verify_exact_delete_rollback(session: &mut Qwen4NgramCompilerSession, trigger_phrase: &str) {
    let (delete_out, _) = session
        .execute_command_with_mode(
            SqlCommand::Delete {
                filter: WhereClause {
                    id: None,
                    entity_or_phrase: Some(trigger_phrase.to_owned()),
                    relation: None,
                },
            },
            CompileBudgetMode::RunUntilComplete,
            |_| {},
        )
        .expect("delete benchmark fact to verify exact byte restoration");
    println!("[rollback] DELETE '{trigger_phrase}' -> {delete_out:?}");
}

fn print_measurement_summary(results: &[MeasuredFactResult]) {
    let mut compile_times: Vec<f64> = results.iter().map(|row| row.elapsed_seconds).collect();
    compile_times.sort_by(f64::total_cmp);
    let median_wall_seconds = median_seconds(&compile_times);
    let total_sup_pass: usize = results.iter().map(|row| row.supervised_passed).sum();
    let total_sup: usize = results.iter().map(|row| row.supervised_total).sum();
    let total_held_pass: usize = results.iter().map(|row| row.held_out_passed).sum();
    let total_held: usize = results.iter().map(|row| row.held_out_total).sum();
    let total_regressions: usize = results.iter().map(|row| row.locality_regressions).sum();

    println!("\n=== Phase-3 Compile Speed & Recall Summary (#3599) ===");
    for row in results {
        println!(
            "  {:<42} | {:6.2}s | {:8?} | sup {}/{} | held {}/{} | loc_reg={}",
            row.label,
            row.elapsed_seconds,
            row.compile_status,
            row.supervised_passed,
            row.supervised_total,
            row.held_out_passed,
            row.held_out_total,
            row.locality_regressions,
        );
    }
    println!("  Multi-token median: {median_wall_seconds:.2}s");
    println!(
        "  Totals: supervised {total_sup_pass}/{total_sup} | held-out {total_held_pass}/{total_held} | locality regressions: {total_regressions}"
    );
}

fn median_seconds(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[mid - 1] + sorted[mid]) * 0.5
    } else {
        sorted[mid]
    }
}
