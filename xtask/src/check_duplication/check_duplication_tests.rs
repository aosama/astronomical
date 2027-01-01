use std::collections::HashMap;
use std::time::Duration;

use crate::check_duplication::DuplicationInvocation;
use crate::check_duplication::duplication_baseline::{
    CommittedBaselineCounts, CorpusComparison, RepeatedLineCounts, has_grown_corpus,
    is_absent_at_ref_message, judge_against_baseline, judge_committed_baseline, parse_baseline,
    render_baseline,
};
use crate::check_duplication::progress::{is_progress_report_due, progress_line};
use crate::check_duplication::repeated_blocks::{
    NormalizedSourceFile, REPEATED_BLOCK_MINIMUM_LINES, RepeatedLinePair, larger_direction_pairs,
    measure_repeated_blocks, substantial_block_starts,
};
use crate::check_duplication::report::{measurement_lines, verdict_line};
use crate::check_duplication::source_classification::{
    SourceLanguage, area_of, is_production_source, source_language_of,
};
use crate::check_duplication::source_normalization::{
    is_substantial_code_line, mask_family_names, normalize_code_lines,
};
use crate::workspace_source_walk::{is_duplication_measured_file_name, is_skipped_directory_name};

/// Six distinct substantial lines: one repeated block when two files hold
/// them in this order.
const SHARED_BLOCK_TEXT: &str = "let first_reading = runtime.read_first_tensor()?;
let second_reading = runtime.read_second_tensor()?;
let third_reading = runtime.read_third_tensor()?;
let fourth_reading = runtime.read_fourth_tensor()?;
let fifth_reading = runtime.read_fifth_tensor()?;
let sixth_reading = runtime.read_sixth_tensor()?;
";

fn source_file(relative_path: &str, source_text: &str) -> NormalizedSourceFile {
    NormalizedSourceFile::from_source_text(
        relative_path.to_owned(),
        area_of(relative_path),
        source_text,
    )
}

fn arguments(argument_texts: &[&str]) -> Vec<String> {
    argument_texts
        .iter()
        .map(|argument_text| (*argument_text).to_owned())
        .collect()
}

fn counts(production_repeated_lines: usize, test_repeated_lines: usize) -> RepeatedLineCounts {
    RepeatedLineCounts {
        production_repeated_lines,
        test_repeated_lines,
        swift_production_repeated_lines: 0,
        swift_test_repeated_lines: 0,
        typescript_production_repeated_lines: 0,
        typescript_test_repeated_lines: 0,
    }
}

#[test]
fn should_normalize_code_lines_mask_family_names_and_detect_substantial_lines() {
    let normalized_lines = normalize_code_lines(
        "//! module doc\n\n    let counted = 1;   \n  // a comment\n/// item doc\n\tfn kept() {}\n",
    );
    assert_eq!(normalized_lines, ["let counted = 1;", "fn kept() {}"]);
    assert!(normalize_code_lines("").is_empty());
    assert!(normalize_code_lines("// only\n   \n//! comments\n").is_empty());

    assert_eq!(
        mask_family_names("let model: Qwen3_5TextModel = qwen3_5_text::load();"),
        "let model: FAMILYModel = FAMILY::load();"
    );
    assert_eq!(
        mask_family_names("KokoroEngine phonon_voice ClefScorer kev_head laya_trunk"),
        "FAMILYEngine FAMILY_voice FAMILYScorer FAMILY_head FAMILY_trunk"
    );
    assert_eq!(
        mask_family_names("Flux2KleinError qwen_image_21::run PrismHadamardQwen35Engine"),
        "FAMILYError FAMILY::run FAMILYEngine"
    );
    assert_eq!(mask_family_names("Qwen3_5Text"), "FAMILY");
    assert_eq!(mask_family_names("prism_hadamard_qwen35"), "FAMILY");

    let unchanged_unicode_line = "let résumé = \"Qwen 3\"; // naïve";
    assert_eq!(
        mask_family_names(unchanged_unicode_line),
        unchanged_unicode_line
    );
    assert_eq!(mask_family_names(""), "");

    assert!(is_substantial_code_line("let reading = runtime.read()?;"));
    assert!(is_substantial_code_line("abcdefghijklm"));
    assert!(!is_substantial_code_line("abcdefghijkl"));
    assert!(!is_substantial_code_line("Ok(())"));
    assert!(!is_substantial_code_line("}); }); }); })"));
    assert!(!is_substantial_code_line(""));
}

#[test]
fn should_mask_decoupled_qwen_family_spellings_without_masking_non_family_identifiers() {
    assert_eq!(mask_family_names("Qwen35DenseEngine"), "FAMILYEngine");
    assert_eq!(
        mask_family_names(
            "qwen35_dense PrismTernary prism_ternary Qwen35Moe qwen35_moe Qwen4Hybrid qwen4_hybrid"
        ),
        "FAMILY FAMILY FAMILY FAMILY FAMILY FAMILY FAMILY"
    );
    assert_eq!(mask_family_names("Qwen3_5Text"), "FAMILY");
    assert_eq!(
        mask_family_names("QuantumRouter PrismScale QwenFormat qwen_format"),
        "QuantumRouter PrismScale QwenFormat qwen_format"
    );
}

#[test]
fn should_classify_production_and_test_sources_and_languages() {
    for production_path in [
        "crates/foundation/config/src/model_family.rs",
        "xtask/src/tests_inventory/selection.rs",
        "apps/thin-talk/Sources/ThinTalkCanvas/SessionBridgeOperation.swift",
        "apps/thin-talk/web/src/ui/PaneResizer.ts",
    ] {
        assert!(is_production_source(production_path), "{production_path}");
    }
    for test_or_support_path in [
        "crates/foundation/config/src/model_family_tests.rs",
        "crates/foundation/config/src/frozen_fixture_support.rs",
        "crates/foundation/config/tests/integration/model.rs",
        "apps/thin-talk/Tests/ThinTalkContractTests/SessionBridgeOperationContractTests.swift",
        "apps/astronomical-menu/Tests/AstronomicalMenuContractTests/Support/MenuTestDoubles.swift",
        "apps/thin-talk/web/test/support/fakeHost.ts",
        "apps/thin-talk/web/test/chatController.test.ts",
    ] {
        assert!(!is_production_source(test_or_support_path));
    }

    for (file_path, expected_language) in [
        (
            "crates/foundation/config/src/lib.rs",
            Some(SourceLanguage::Rust),
        ),
        (
            "apps/thin-talk/Sources/ThinTalkCore/ChatTurn.swift",
            Some(SourceLanguage::Swift),
        ),
        (
            "apps/thin-talk/web/src/ChatController.ts",
            Some(SourceLanguage::TypeScript),
        ),
        (
            "apps/thin-talk/web/src/Widget.tsx",
            Some(SourceLanguage::TypeScript),
        ),
        ("apps/thin-talk/web/src/vendor-globals.d.ts", None),
    ] {
        assert_eq!(source_language_of(file_path), expected_language);
    }
    assert!(!is_duplication_measured_file_name("vendor-globals.d.ts"));
    assert!(is_duplication_measured_file_name("ChatController.ts"));
    assert!(is_duplication_measured_file_name("ChatTurn.swift"));
}

#[test]
fn should_classify_skipped_directories_and_workspace_areas() {
    for skipped_directory in [
        "target",
        "third-party",
        "node_modules",
        ".build",
        "vendor",
        "dist",
    ] {
        assert!(is_skipped_directory_name(skipped_directory));
    }
    for measured_directory in ["disposable_target", "src", "Sources"] {
        assert!(!is_skipped_directory_name(measured_directory));
    }

    for (source_path, expected_area) in [
        (
            "crates/foundation/config/src/model_discovery/kev.rs",
            "crates/foundation/config",
        ),
        ("apps/daemon/src/worker/decisions_request.rs", "apps/daemon"),
        ("xtask/src/check_duplication.rs", "xtask"),
        (
            "crates/families/text/qwen35-dense/src/model/mod.rs",
            "crates/families/text/qwen35-dense",
        ),
        (
            "crates/families/image/image-generation/src/flux2_klein/engine.rs",
            "crates/families/image/image-generation/flux2_klein",
        ),
        (
            "crates/families/image/image-generation/src/flux2_klein.rs",
            "crates/families/image/image-generation/flux2_klein",
        ),
        (
            "crates/families/speech/speech/src/speech_models/kokoro/engine.rs",
            "crates/families/speech/speech/kokoro",
        ),
        (
            "crates/families/speech/speech/src/speech_engine.rs",
            "crates/families/speech/speech",
        ),
        ("Cargo.toml", "Cargo.toml"),
    ] {
        assert_eq!(area_of(source_path), expected_area);
    }
}

#[test]
fn should_measure_repeated_blocks_across_files_and_family_masked_copies() {
    assert!(substantial_block_starts(&[]).is_empty());
    assert!(substantial_block_starts(&[true; REPEATED_BLOCK_MINIMUM_LINES - 1]).is_empty());
    assert_eq!(substantial_block_starts(&[true; 7]), [0, 1]);
    // Four substantial lines of six is the least a block may hold.
    assert_eq!(
        substantial_block_starts(&[true, true, false, true, true, false, false]),
        [0]
    );
    assert!(substantial_block_starts(&[true, false, false, true, true, false]).is_empty());

    let pair_measurement = measure_repeated_blocks(&[
        source_file("crates/tooling/alpha/src/one.rs", SHARED_BLOCK_TEXT),
        source_file("crates/tooling/beta/src/two.rs", SHARED_BLOCK_TEXT),
    ]);
    assert_eq!(pair_measurement.file_count, 2);
    assert_eq!(pair_measurement.code_line_count, 12);
    assert_eq!(pair_measurement.repeated_line_count, 12);
    assert_eq!(pair_measurement.area_pairs[0].repeated_line_count, 6);
    assert_eq!(pair_measurement.file_pairs[0].repeated_line_count, 6);

    let kev_copy = SHARED_BLOCK_TEXT.replace("runtime", "kev_runtime");
    let clef_copy = SHARED_BLOCK_TEXT.replace("runtime", "clef_runtime");
    let family_measurement = measure_repeated_blocks(&[
        source_file("crates/families/decision/kev/src/load.rs", &kev_copy),
        source_file("crates/families/decision/clef/src/load.rs", &clef_copy),
    ]);
    assert_eq!(family_measurement.repeated_line_count, 12);

    let triple_measurement = measure_repeated_blocks(&[
        source_file("crates/tooling/alpha/src/one.rs", SHARED_BLOCK_TEXT),
        source_file("crates/tooling/beta/src/two.rs", SHARED_BLOCK_TEXT),
        source_file("crates/tooling/beta/src/three.rs", SHARED_BLOCK_TEXT),
    ]);
    assert_eq!(triple_measurement.repeated_line_count, 18);
    assert_eq!(
        triple_measurement.area_pairs[0],
        RepeatedLinePair {
            first_place: "crates/tooling/beta".to_owned(),
            second_place: "crates/tooling/alpha".to_owned(),
            repeated_line_count: 12,
        }
    );

    let place_names = ["first.rs", "second.rs", "third.rs"];
    let directional_counts = HashMap::from([((0, 1), 4), ((1, 0), 9), ((2, 2), 20)]);
    let ordered_pairs = larger_direction_pairs(&directional_counts, &place_names);
    assert_eq!(ordered_pairs.len(), 2);
    assert_eq!(ordered_pairs[0].repeated_line_count, 20);
    assert_eq!(ordered_pairs[1].first_place, "second.rs");
    assert_eq!(ordered_pairs[1].repeated_line_count, 9);
}

#[test]
fn should_ignore_intra_file_short_bracket_only_and_empty_corpora() {
    let twice_in_one_file = format!("{SHARED_BLOCK_TEXT}fn separator() {{}}\n{SHARED_BLOCK_TEXT}");
    let five_lines: String = SHARED_BLOCK_TEXT
        .lines()
        .take(5)
        .collect::<Vec<_>>()
        .join("\n");
    let uncounted_measurement = measure_repeated_blocks(&[
        source_file("crates/tooling/alpha/src/one.rs", &twice_in_one_file),
        source_file("crates/tooling/beta/src/two.rs", &five_lines),
    ]);
    assert_eq!(uncounted_measurement.repeated_line_count, 0);
    assert!(uncounted_measurement.area_pairs.is_empty());
    assert!(uncounted_measurement.file_pairs.is_empty());

    let closing_brackets = "}\n});\n}\n)\n]\n};\n}\n";
    let bracket_measurement = measure_repeated_blocks(&[
        source_file("crates/tooling/alpha/src/one.rs", closing_brackets),
        source_file("crates/tooling/beta/src/two.rs", closing_brackets),
    ]);
    assert_eq!(bracket_measurement.repeated_line_count, 0);

    let empty_measurement = measure_repeated_blocks(&[]);
    assert_eq!(empty_measurement.code_line_count, 0);
    assert!(empty_measurement.repeated_percentage().abs() < f64::EPSILON);
}

#[test]
fn should_parse_render_and_judge_full_and_legacy_duplication_baselines() {
    let full_counts = RepeatedLineCounts {
        production_repeated_lines: 5_102,
        test_repeated_lines: 10_718,
        swift_production_repeated_lines: 180,
        swift_test_repeated_lines: 420,
        typescript_production_repeated_lines: 96,
        typescript_test_repeated_lines: 310,
    };
    let baseline_text = render_baseline(full_counts);
    assert!(baseline_text.ends_with("}\n"));
    assert_eq!(
        parse_baseline(&baseline_text),
        Ok(CommittedBaselineCounts::from(full_counts))
    );

    let parsed_legacy =
        parse_baseline("{\"production_repeated_lines\": 5102, \"test_repeated_lines\": 10718}")
            .expect("legacy two-field baseline parses");
    assert_eq!(parsed_legacy.swift_production_repeated_lines, None);
    let legacy_verdicts = judge_against_baseline(parsed_legacy, full_counts);
    assert_eq!(legacy_verdicts.len(), 2);
    assert!(!has_grown_corpus(&legacy_verdicts));

    for invalid_baseline in [
        "{\"production_repeated_lines\": 5}",
        "{\"production_repeated_lines\": -1, \"test_repeated_lines\": 0}",
        "{\"production_repeated_lines\": 5, \"test_repeated_lines\": 5, \"swift_production_repeated_lines\": -1}",
        "{\"production_repeated_lines\": 5, \"test_repeated_lines\": 5, \"typescript_test_repeated_lines\": \"zero\"}",
        "[]",
        "not json",
    ] {
        assert!(parse_baseline(invalid_baseline).is_err());
    }

    let held_and_lowered = judge_against_baseline(counts(100, 50).into(), counts(100, 49));
    assert_eq!(held_and_lowered[0].comparison, CorpusComparison::Held);
    assert_eq!(held_and_lowered[1].comparison, CorpusComparison::Lowered);
    assert!(!has_grown_corpus(&held_and_lowered));
    assert!(has_grown_corpus(&judge_against_baseline(
        counts(100, 50).into(),
        counts(101, 0)
    )));
    let swift_grown = judge_against_baseline(
        RepeatedLineCounts {
            swift_production_repeated_lines: 40,
            ..counts(100, 50)
        }
        .into(),
        RepeatedLineCounts {
            swift_production_repeated_lines: 46,
            ..counts(100, 50)
        },
    );
    assert!(has_grown_corpus(&swift_grown));

    assert_eq!(judge_committed_baseline(None, counts(1, 1)), Ok(None));
    assert!(judge_committed_baseline(Some("{}"), counts(1, 1)).is_err());
    let committed_verdicts =
        judge_committed_baseline(Some(&render_baseline(counts(2, 2))), counts(3, 2))
            .expect("committed baseline parses")
            .expect("committed baseline exists");
    assert!(has_grown_corpus(&committed_verdicts));
    assert!(is_absent_at_ref_message(
        "fatal: path 'duplication-baseline.json' does not exist in 'HEAD'"
    ));
    assert!(is_absent_at_ref_message(
        "fatal: path 'duplication-baseline.json' exists on disk, but not in 'origin/main'"
    ));
    assert!(!is_absent_at_ref_message(
        "fatal: invalid object name 'no-such-ref'."
    ));
}

#[test]
fn should_parse_cli_invocations_and_reject_malformed_flags() {
    assert_eq!(
        DuplicationInvocation::parse(&[]),
        Ok(DuplicationInvocation::default())
    );
    let parsed_invocation = DuplicationInvocation::parse(&arguments(&[
        "--write",
        "--against",
        "origin/main",
        "--top",
        "3",
    ]))
    .expect("valid CLI flags parse");
    assert!(parsed_invocation.should_write_baseline);
    assert_eq!(parsed_invocation.baseline_ref, "origin/main");
    assert_eq!(parsed_invocation.top_pair_count, 3);

    for malformed_arguments in [
        &["--fast"][..],
        &["--against"],
        &["--against", "--write"],
        &["--top", "many"],
    ] {
        assert!(DuplicationInvocation::parse(&arguments(malformed_arguments)).is_err());
    }
}

#[test]
fn should_format_measurement_reports_verdict_hints_and_progress_lines() {
    let measurement = measure_repeated_blocks(&[
        source_file("crates/tooling/alpha/src/one.rs", SHARED_BLOCK_TEXT),
        source_file("crates/tooling/beta/src/two.rs", SHARED_BLOCK_TEXT),
        source_file("crates/tooling/beta/src/three.rs", SHARED_BLOCK_TEXT),
    ]);
    let report_lines = measurement_lines("production", &measurement, 1);
    assert_eq!(
        report_lines[0],
        "[check-duplication] corpus=production files=3 code_lines=18 repeated_lines=18 repeated_percentage=100.0"
    );
    assert_eq!(report_lines.len(), 5);
    assert!(report_lines[2].contains("crates/tooling/beta  <->  crates/tooling/alpha"));
    assert_eq!(measurement_lines("production", &measurement, 0).len(), 1);

    let grown_and_lowered = judge_against_baseline(counts(10, 10).into(), counts(11, 9));
    let grown_line = verdict_line(&grown_and_lowered[0], "HEAD");
    assert!(grown_line.starts_with("[check-duplication] verdict=grown corpus=production"));
    assert!(grown_line.contains("hint="));
    assert!(verdict_line(&grown_and_lowered[1], "HEAD").contains("--write"));
    let held_verdicts = judge_against_baseline(counts(10, 10).into(), counts(10, 10));
    assert!(!verdict_line(&held_verdicts[0], "HEAD").contains("hint="));

    assert_eq!(
        progress_line(250, 1000, Duration::from_secs(5)),
        "[check-duplication] status=progress step=read-sources files=250/1000 percentage=25.0 elapsed_seconds=5.0 ETA_seconds=15.0"
    );
    assert!(progress_line(0, 10, Duration::from_secs(1)).ends_with("ETA_seconds=0.0"));
    assert!(progress_line(0, 0, Duration::ZERO).contains("percentage=100.0"));
    assert!(!is_progress_report_due(Duration::from_millis(4_999)));
    assert!(is_progress_report_due(Duration::from_secs(5)));
}
