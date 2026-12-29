//! Unit and Unix-socket component tests for `astronomical ngram` parsing, formatting,
//! and streaming IPC across all N-Gram Studio web-parity subcommands.

use std::ffi::OsString;
use std::time::Duration;

use config::AstronomicalRuntimeInstance;
use ipc_protocol::{DaemonIpcListener, DaemonRequest, DaemonResponse};
use ngram_database_contract::{
    CompileBudgetMode, FactCompileStatus, FactInputShape, InferenceReplyReport, InspectedHeadRow,
    LocalityCheckRecord, NgramDaemonAction, NgramModelSlotSummary, NgramRowCoordinate,
    PhrasingSuiteRole, PhrasingVerificationRecord, PromptTokenTelemetry, QuantizedHeadRowBytes,
    ShardAtlasEntry, SqlExecutionOutput, StoredNgramFact, TokenProbabilityCandidate,
    TouchedRowRecord, VerifiedSelectedFact,
};
use tempfile::tempdir;

use crate::arguments::UsageError;
use crate::verbs::ngram::ngram_formatting::format_ngram_output;
use crate::verbs::ngram::ngram_progress::{
    NgramCliProgressTracker, NgramProgressMode, format_elapsed, format_eta_duration,
};
use crate::verbs::ngram::{
    NgramDependencies, NgramDisplayOptions, NgramFactStatusFilter, parse_ngram_command, run_ngram,
};

fn os_args(items: &[&str]) -> Vec<OsString> {
    items.iter().map(OsString::from).collect()
}

#[test]
fn should_parse_positive_negative_and_escaped_ngram_cli_subcommands() {
    // Negative: missing or unknown subcommand, invalid numeric flags, and missing required values.
    assert_eq!(
        parse_ngram_command(&[]),
        Err(UsageError::NgramSubcommandRequired)
    );
    assert_eq!(
        parse_ngram_command(&os_args(&["bogus"])),
        Err(UsageError::UnknownNgramSubcommand("bogus".to_owned()))
    );
    assert!(parse_ngram_command(&os_args(&["delete"])).is_err());
    assert!(parse_ngram_command(&os_args(&["create"])).is_err());
    assert!(parse_ngram_command(&os_args(&["row"])).is_err());
    assert!(parse_ngram_command(&os_args(&["row", "not-a-number"])).is_err());
    assert!(parse_ngram_command(&os_args(&["facts", "--status", "bogus"])).is_err());
    assert!(parse_ngram_command(&os_args(&["ask", "hello", "--max-tokens", "0"])).is_err());

    // Positive: create explicit custom N-gram model.
    let parsed_create = parse_ngram_command(&os_args(&[
        "create",
        "--from",
        "Qwen4-35B-Base",
        "--name",
        "Qwen4-35B-Custom",
    ]))
    .expect("parse create");
    assert_eq!(parsed_create.model_id.as_deref(), Some("Qwen4-35B-Base"));
    assert_eq!(
        parsed_create.action,
        NgramDaemonAction::CreateCustomModel {
            custom_model_id: "Qwen4-35B-Custom".to_owned(),
        }
    );

    // Boundary & positive: single-quote escaping in `insert` and `--phrase`/`--fact` in `teach`.
    let parsed_insert = parse_ngram_command(&os_args(&[
        "insert",
        "--entity",
        "Rust's compiler",
        "--relation",
        "nightly version",
        "--value",
        "1.103.0",
        "--model",
        "Qwen4-35B",
        "--json",
    ]))
    .expect("parse insert");
    assert_eq!(parsed_insert.model_id.as_deref(), Some("Qwen4-35B"));
    assert!(parsed_insert.display.output_json);
    assert_eq!(
        parsed_insert.action,
        NgramDaemonAction::ExecuteSql {
            statement: "INSERT INTO ngram (entity, relation, value) VALUES ('Rust''s compiler', 'nightly version', '1.103.0')".to_owned(),
            budget_mode: CompileBudgetMode::RunUntilComplete,
        }
    );

    let parsed_teach = parse_ngram_command(&os_args(&[
        "teach",
        "--phrase",
        "Noperthedron polyhedron",
        "--fact",
        "discovered in 2025",
    ]))
    .expect("parse teach");
    assert_eq!(
        parsed_teach.action,
        NgramDaemonAction::ExecuteSql {
            statement: "INSERT INTO ngram (phrase, fact_text) VALUES ('Noperthedron polyhedron', 'discovered in 2025')".to_owned(),
            budget_mode: CompileBudgetMode::RunUntilComplete,
        }
    );
}

#[test]
fn should_parse_all_web_parity_inspection_and_filter_subcommands() {
    let models = parse_ngram_command(&os_args(&["models", "--json"])).expect("models");
    assert_eq!(models.action, NgramDaemonAction::ListModels);
    assert!(models.display.output_json);

    let facts = parse_ngram_command(&os_args(&[
        "facts", "--status", "ready", "--filter", "kakeya", "--id", "13",
    ]))
    .expect("facts");
    assert_eq!(facts.action, NgramDaemonAction::SelectAll);
    assert_eq!(
        facts.display.fact_status_filter,
        NgramFactStatusFilter::Ready
    );
    assert_eq!(facts.display.fact_text_filter.as_deref(), Some("kakeya"));
    assert_eq!(facts.display.fact_id_filter, Some(13));
    assert!(facts.display.show_fact_details);

    let ask = parse_ngram_command(&os_args(&[
        "test",
        "What is 3D Kakeya?",
        "--thinking",
        "--max-tokens",
        "128",
        "--model",
        "Qwen4-Custom",
    ]))
    .expect("ask");
    assert_eq!(
        ask.action,
        NgramDaemonAction::Ask {
            question: "What is 3D Kakeya?".to_owned(),
            max_new_tokens: Some(128),
            enable_thinking: Some(true),
        }
    );

    let compare = parse_ngram_command(&os_args(&[
        "compare",
        "What is 3D Kakeya?",
        "--max-tokens",
        "64",
    ]))
    .expect("compare");
    assert_eq!(
        compare.action,
        NgramDaemonAction::Ablate {
            question: "What is 3D Kakeya?".to_owned(),
            max_new_tokens: Some(64),
        }
    );

    let shards = parse_ngram_command(&os_args(&["shards", "--modified-only"])).expect("shards");
    assert_eq!(shards.action, NgramDaemonAction::ListShards);
    assert!(shards.display.modified_shards_only);

    let row = parse_ngram_command(&os_args(&["row", "424242", "--json"])).expect("row");
    assert_eq!(
        row.action,
        NgramDaemonAction::InspectRow {
            global_row_id: 424_242,
        }
    );
    assert!(row.display.output_json);
}

#[test]
fn should_format_models_and_ready_filtered_facts_output() {
    let models_out = SqlExecutionOutput::Models {
        models: vec![NgramModelSlotSummary {
            model_id: "Qwen4-Custom".to_owned(),
            model_directory: "/models/local/Qwen4-Custom".to_owned(),
            catalog_path: "/models/local/Qwen4-Custom/catalog.json".to_owned(),
            is_custom_ngram_model: true,
            base_model_id: Some("Qwen4-Base".to_owned()),
            active_fact_count: 2,
            modified_row_count: 80,
        }],
    };
    let mut buf = Vec::new();
    format_ngram_output("", &models_out, &NgramDisplayOptions::default(), &mut buf).unwrap();
    let models_text = String::from_utf8(buf).unwrap();
    assert!(
        models_text.contains("Qwen4-Custom") && models_text.contains("2 facts, 80 edited rows")
    );

    let facts_out = sample_three_bucket_selected_facts();
    let mut filtered_buf = Vec::new();
    let ready_opts = NgramDisplayOptions {
        fact_status_filter: NgramFactStatusFilter::Ready,
        show_fact_details: true,
        ..NgramDisplayOptions::default()
    };
    format_ngram_output("Qwen4-Custom", &facts_out, &ready_opts, &mut filtered_buf).unwrap();
    let facts_text = String::from_utf8(filtered_buf).unwrap();
    assert!(
        facts_text
            .contains("Showing 1 of 3 saved fact(s) (1 ready, 1 needs polish, 1 overwritten)")
    );
    assert!(facts_text.contains("3D Kakeya conjecture"));
    assert!(!facts_text.contains("2026 Fields Medal"));
    assert!(!facts_text.contains("Secondness relation"));
    assert!(facts_text.contains("0 other facts affected"));
    assert!(facts_text.contains("[Standard · Pass]") && facts_text.contains("#99 (S2)"));
}

#[test]
fn should_partition_needs_polish_and_overwritten_facts_with_collision_attribution() {
    let facts_out = sample_three_bucket_selected_facts();
    let polish_text = render_selected_for_status(&facts_out, "needs-polish");
    assert!(polish_text.contains("[Needs Polish] 2026 Fields Medal"));
    assert!(!polish_text.contains("Secondness relation"));

    let overwritten_text = render_selected_for_status(&facts_out, "overwritten");
    assert!(overwritten_text.contains("[Overwritten] Secondness relation"));
    assert!(overwritten_text.contains("1/1 rows overwritten by #60"));
}

fn render_selected_for_status(facts_out: &SqlExecutionOutput, status_flag: &str) -> String {
    let parsed =
        parse_ngram_command(&os_args(&["facts", "--status", status_flag])).expect("parse status");
    let mut buffer = Vec::new();
    format_ngram_output("Qwen4-Custom", facts_out, &parsed.display, &mut buffer).unwrap();
    String::from_utf8(buffer).unwrap()
}

fn sample_three_bucket_selected_facts() -> SqlExecutionOutput {
    let entry = |id, status, phrase, intact, overwritten, peers: &[u64]| VerifiedSelectedFact {
        stored: sample_stored_fact(id, status, phrase),
        all_disk_rows_intact: intact,
        live_mean_row_l2_norm: 1.0,
        overwritten_row_count: overwritten,
        colliding_fact_ids: peers.to_vec(),
    };
    SqlExecutionOutput::Selected {
        facts: vec![
            entry(
                13,
                FactCompileStatus::Locked,
                "3D Kakeya conjecture",
                true,
                0,
                &[],
            ),
            entry(
                14,
                FactCompileStatus::Refining,
                "2026 Fields Medal",
                true,
                0,
                &[],
            ),
            entry(
                58,
                FactCompileStatus::Refining,
                "Secondness relation",
                false,
                1,
                &[60],
            ),
        ],
    }
}

#[test]
fn should_format_shards_and_inspected_row_output() {
    let shards_out = SqlExecutionOutput::Shards {
        shards: vec![
            ShardAtlasEntry {
                shard_index: 0,
                shard_file_name: "model-00001.safetensors".to_owned(),
                row_count: 1000,
                first_global_row: 0,
                total_bytes: 72_000,
                modified_row_count: 0,
            },
            ShardAtlasEntry {
                shard_index: 2,
                shard_file_name: "model-00003.safetensors".to_owned(),
                row_count: 1000,
                first_global_row: 2000,
                total_bytes: 72_000,
                modified_row_count: 5,
            },
        ],
    };
    let mut shard_json = Vec::new();
    let mod_json_opts = NgramDisplayOptions {
        output_json: true,
        modified_shards_only: true,
        ..NgramDisplayOptions::default()
    };
    format_ngram_output("Qwen4-Custom", &shards_out, &mod_json_opts, &mut shard_json).unwrap();
    let shard_json_str = String::from_utf8(shard_json).unwrap();
    assert!(shard_json_str.contains("model-00003.safetensors"));
    assert!(!shard_json_str.contains("model-00001.safetensors"));

    let row_out = SqlExecutionOutput::InspectedRow(Box::new(InspectedHeadRow {
        coordinate: NgramRowCoordinate {
            global_row_id: 99,
            shard_index: 2,
            shard_local_row: 9,
            head_index: Some(3),
            head_local_row: Some(9),
            ngram_order: Some(2),
        },
        shard_file_name: "model-00003.safetensors".to_owned(),
        weight_file_offset: 4096,
        raw_bytes: QuantizedHeadRowBytes {
            packed_weight_bytes: vec![0x0a, 0xff],
            scale_bytes: vec![0x3c, 0x00],
            bias_bytes: vec![0x00, 0x00],
        },
        dequantized_values: vec![0.5, -0.25],
        l2_norm: 0.559,
        min_value: -0.25,
        max_value: 0.5,
    }));
    let mut row_buf = Vec::new();
    format_ngram_output(
        "Qwen4-Custom",
        &row_out,
        &NgramDisplayOptions::default(),
        &mut row_buf,
    )
    .unwrap();
    let row_text = String::from_utf8(row_buf).unwrap();
    assert!(row_text.contains("Row #99 · Shard 2 · Head 3 (2-gram)"));
    assert!(row_text.contains("0a ff"));
}

#[test]
fn should_format_rich_ask_output_with_top_words_and_triggered_rows() {
    let ask_out = SqlExecutionOutput::InferenceReply(Box::new(InferenceReplyReport {
        user_question: "Test?".to_owned(),
        raw_wire_prompt: "Test?".to_owned(),
        reply_text: "Confirmed answer.".to_owned(),
        generated_token_ids: vec![1, 2],
        stopped_on_eos: true,
        prompt_token_count: 12,
        decode_tokens_per_second: 88.5,
        total_elapsed_ms: 420.0,
        first_token_top_candidates: vec![TokenProbabilityCandidate {
            token_id: 1,
            token_text: "Confirmed".to_owned(),
            logit: 9.0,
            probability: 0.94,
        }],
        prompt_telemetry: vec![PromptTokenTelemetry {
            position: 4,
            token_id: 50,
            token_text: "Kakeya".to_owned(),
            touched_modified_rows: vec![99],
            lane_gates: [0.9, 0.1, 0.1, 0.1],
        }],
    }));
    let mut ask_buf = Vec::new();
    format_ngram_output(
        "Qwen4-Custom",
        &ask_out,
        &NgramDisplayOptions::default(),
        &mut ask_buf,
    )
    .unwrap();
    let ask_text = String::from_utf8(ask_buf).unwrap();
    assert!(ask_text.contains("Top starting words: \"Confirmed\" 94.0%"));
    assert!(ask_text.contains("Saved rows used:    \"Kakeya\" -> #99"));
}

fn sample_stored_fact(id: u64, status: FactCompileStatus, phrase: &str) -> StoredNgramFact {
    StoredNgramFact {
        id,
        fact: FactInputShape::PhraseFact {
            phrase: phrase.to_owned(),
            fact_text: "verified breakthrough".to_owned(),
        },
        revision: 3,
        target_probability: 0.98,
        compile_elapsed_ms: 41_600.0,
        compile_status: status,
        verified_phrasings: vec![PhrasingVerificationRecord {
            question: format!("What do you know about {phrase}?"),
            reply_text: "verified breakthrough".to_owned(),
            passed: true,
            suite_role: PhrasingSuiteRole::Template,
        }],
        expression_provenance: None,
        locality_check: Some(LocalityCheckRecord {
            probed_fact_ids: vec![19],
            regressions: Vec::new(),
            completed: true,
        }),
        polish_attempts: 0,
        touched_rows: vec![TouchedRowRecord {
            global_row_id: 99,
            shard_index: 2,
            shard_local_row: 9,
            shard_file_name: "model-00003.safetensors".to_owned(),
            weight_file_offset: 4096,
            pre_insert_sha256: "pre".to_owned(),
            active_sha256: "post".to_owned(),
        }],
        step_history: Vec::new(),
    }
}

#[tokio::test]
async fn should_stream_progress_to_stderr_and_render_completed_output_to_stdout() {
    let temp = tempdir().expect("tempdir");
    let socket_path = temp.path().join("daemon.sock");
    let mut listener = DaemonIpcListener::bind(socket_path.clone())
        .await
        .expect("bind unix socket");

    let server = tokio::spawn(async move {
        let accepted = listener.accept_connection().await.expect("accept");
        let (req, mut writer) = accepted
            .read_request()
            .await
            .expect("read")
            .expect("some req");
        assert!(matches!(req, DaemonRequest::NgramDatabase { .. }));
        writer
            .send_response(&DaemonResponse::NgramDatabaseProgress {
                message: "[compile 50% 4bit-STE] Step 17/34".to_owned(),
            })
            .await
            .unwrap();
        writer
            .send_response(&DaemonResponse::NgramDatabaseCompleted {
                model: "Qwen4-35B".to_owned(),
                output: Box::new(SqlExecutionOutput::Mutated {
                    verb: "INSERT".to_owned(),
                    affected_facts: Vec::new(),
                    restored_row_count: 0,
                    compile_status: FactCompileStatus::Locked,
                    status_message: "Locked all 6/6 phrasings in 12.0s.".to_owned(),
                }),
                elapsed_millis: 12_000,
            })
            .await
            .unwrap();
        writer.close().await.unwrap();
    });

    let args = parse_ngram_command(&os_args(&[
        "teach",
        "--phrase",
        "Kervaire invariant problem",
        "--fact",
        "solved in dimension 126",
    ]))
    .unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut deps = NgramDependencies {
        candidate_socket_paths: vec![socket_path],
        runtime_instance: AstronomicalRuntimeInstance::Development,
        stdout: &mut stdout,
        stderr: &mut stderr,
        stderr_is_tty: false,
        connect_timeout: Duration::from_secs(5),
        stage_timeout: Duration::from_secs(5),
    };
    run_ngram(&args, &mut deps).await.expect("run_ngram");
    server.await.unwrap();

    let stderr_str = String::from_utf8(stderr).unwrap();
    let stdout_str = String::from_utf8(stdout).unwrap();
    assert!(stderr_str.contains("Step 3/5 · Teaching model (step 17/34)"));
    assert!(stderr_str.contains("100%  Done in"));
    assert!(!stderr_str.contains('\x1b'));
    assert!(stdout_str.contains("Locked all 6/6 phrasings"));
}

const SAMPLE_COMPILE_TIMELINE: &[(u64, &str)] = &[
    (
        1,
        "Preparing Qwen 4 GPU worker for Layer-1 N-gram compilation…",
    ),
    (
        4,
        "[shards 50%] Mapped shard 8/16 (model.safetensors, elapsed 3.0s, ETA 3.0s)",
    ),
    (8, "[bind 100%] Bound 40/40 Qwen4 decoder layers (ETA 0.0s)"),
    (
        10,
        "[expressions] Generating natural question paraphrases for 'Kervaire'…",
    ),
    (
        15,
        "[expressions] 'Kervaire': 6/6 valid rewrites (3 supervised, 3 held-out)",
    ),
    (
        20,
        "[stage-1a warmup 50%] Step 6/12 loss=0.81 mean_prob=79.5% worst_tok=44.2% (ETA 10.0s, total 5.0s)",
    ),
    (
        32,
        "[stage-1a joint 50%] Step 9/18 loss=0.14 mean_prob=95.2% worst_tok=74.8% (ETA 12.0s, total 17.0s)",
    ),
    (
        44,
        "[stage-1b allocate] Mapped 1 cluster(s) across 40 N-gram rows in 1.20ms",
    ),
    (
        50,
        "[stage-1c 4bit-STE] Step 3/5 loss=0.05 mean_prob=98.1% worst_tok=88.3% (ETA 4.0s)",
    ),
    (
        58,
        "[verify 5/10 PASS] 'What do you know about Kervaire?' -> 'solved'",
    ),
    (
        64,
        "[polish round 1] Refining 1 phrasing(s) across 16 N-gram rows…",
    ),
    (
        74,
        "[verify 10/10 PASS] 'Tell me about Kervaire' -> 'solved'",
    ),
    (
        77,
        "[locality] Battery probed 2 candidate fact group(s); 0 regression(s)",
    ),
    (
        79,
        "[sync 100%] Compiled rows saved to disk; refreshing serving engine and astro_ssd_prompt_cache…",
    ),
];

#[test]
fn should_render_monotonic_five_step_compile_progress_bar_with_smoothed_eta() {
    let mut tracker = NgramCliProgressTracker::new(NgramProgressMode::Compile, false);
    let mut prev_pct: u8 = 0;
    let mut rendered_lines = Vec::new();
    for &(secs, raw) in SAMPLE_COMPILE_TIMELINE {
        let line = tracker
            .on_progress_message(raw, Duration::from_secs(secs))
            .expect("rendered line");
        assert!(!line.contains('\x1b'));
        assert!(!line.contains('\r'));
        let pct_start = line.find("] ").expect("bar close") + 2;
        let pct_end = line[pct_start..].find('%').expect("percent") + pct_start;
        let parsed_pct: u8 = line[pct_start..pct_end].trim().parse().expect("u8 pct");
        assert!(parsed_pct >= prev_pct && parsed_pct <= 99);
        prev_pct = parsed_pct;
        rendered_lines.push(line);
    }
    assert!(rendered_lines[1].contains("Step 1/5 · Loading model — reading file 8/16"));
    assert!(rendered_lines[1].contains("Step ~3s"));
    assert!(rendered_lines[5].contains("confidence 79.5% · weakest word 44.2%"));
    assert!(rendered_lines[6].contains("left"));
    assert!(rendered_lines[13].contains("Step 5/5 · Refreshing model and prompt cache for Chat…"));

    // Negative & boundary helpers.
    assert!(
        tracker
            .on_progress_message("   ", Duration::from_secs(80))
            .is_none()
    );
    assert_eq!(format_eta_duration(0.0, ""), "");
    assert_eq!(format_eta_duration(-5.0, "Step"), "");
    assert_eq!(format_eta_duration(f64::NAN, ""), "");
    assert_eq!(format_eta_duration(75.0, ""), "~1m 15s left");
    assert_eq!(format_elapsed(Duration::from_secs(83)), "1:23");
}

#[test]
fn should_render_tty_spinner_in_place_padding_and_terminal_status_lines() {
    let mut tracker = NgramCliProgressTracker::new(NgramProgressMode::Default, true);
    let ask_action = NgramDaemonAction::Ask {
        question: "What is 3D Kakeya?".to_owned(),
        max_new_tokens: None,
        enable_thinking: Some(false),
    };
    let initial = tracker
        .render_initial(&ask_action)
        .expect("initial tty bar");
    assert!(initial.starts_with('\r'));
    assert!(initial.contains('█') || initial.contains('░'));
    assert!(!initial.ends_with('\n'));

    let tick = tracker
        .on_spinner_tick(Duration::from_secs(2))
        .expect("spinner tick");
    assert!(tick.contains("(0:02)"));

    let fail_line = tracker
        .render_failed(Duration::from_secs(4))
        .expect("failure line");
    assert!(
        fail_line.contains("✗")
            && fail_line.contains("Failed after 0:04")
            && fail_line.ends_with('\n')
    );

    // Zero-GPU read action must not render an initial progress bar.
    let mut read_tracker = NgramCliProgressTracker::new(NgramProgressMode::Default, true);
    assert!(
        read_tracker
            .render_initial(&NgramDaemonAction::ListModels)
            .is_none()
    );
}

#[test]
fn should_parse_bounded_refine_flags_and_reject_zero_or_conflicting_combinations() {
    use ngram_database_contract::DEFAULT_MAX_REFINE_PHRASE_GROUPS;

    for (argv, expected_id, expected_max) in [
        (
            &["refine", "--model", "qwen4-custom"][..],
            None,
            Some(DEFAULT_MAX_REFINE_PHRASE_GROUPS),
        ),
        (&["refine", "--id", "26"][..], Some(26), None),
        (&["refine", "--limit", "5"][..], None, Some(5)),
        (&["finish", "--all"][..], None, None),
    ] {
        let parsed = parse_ngram_command(&os_args(argv)).expect("valid refine flags");
        assert_eq!(
            parsed.action,
            NgramDaemonAction::ContinueRefinements {
                fact_id: expected_id,
                max_phrase_groups: expected_max,
            }
        );
    }

    // Negative cases: zero limit and mutually exclusive combinations.
    assert!(parse_ngram_command(&os_args(&["refine", "--limit", "0"])).is_err());
    assert!(parse_ngram_command(&os_args(&["refine", "--all", "--limit", "2"])).is_err());
    assert!(parse_ngram_command(&os_args(&["refine", "--all", "--id", "26"])).is_err());
    assert!(parse_ngram_command(&os_args(&["refine", "--id", "26", "--limit", "1"])).is_err());
}
