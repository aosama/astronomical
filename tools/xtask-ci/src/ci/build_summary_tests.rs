use std::path::Path;

use super::build_summary::{
    ArchiveSizeEntry, CrateCompileTiming, parse_cargo_timing_html, parse_options,
    read_archive_sizes, render_build_summary,
};

#[test]
fn should_parse_slowest_units_from_cargo_timing_html_in_descending_order() {
    let sample_html = r#"
<script>
const UNIT_DATA = [
  {"name": "qwen-core", "target": " lib", "duration": 2.4},
  {"name": "qwen-model-core", "target": " lib", "duration": 9.75},
  {"name": "memory-policy", "target": " test", "duration": 0.8},
  {"name": "bad-negative", "target": " lib", "duration": -1.0}
];
</script>
"#;

    let parsed_units = parse_cargo_timing_html(sample_html, 2);

    assert_eq!(
        parsed_units,
        vec![
            CrateCompileTiming {
                crate_name: "qwen-model-core".to_owned(),
                target_label: "lib".to_owned(),
                duration_seconds: 9.75,
            },
            CrateCompileTiming {
                crate_name: "qwen-core".to_owned(),
                target_label: "lib".to_owned(),
                duration_seconds: 2.4,
            },
        ]
    );
}

#[test]
fn should_return_empty_timings_for_missing_or_malformed_html() {
    assert!(parse_cargo_timing_html("<html>no unit data</html>", 5).is_empty());
    assert!(parse_cargo_timing_html("const UNIT_DATA = not-json;\n", 5).is_empty());
}

#[test]
fn should_read_only_tar_zst_archives_in_sorted_order_and_render_binary_gb() {
    let temporary_directory = tempfile::tempdir().expect("temp directory should exist");
    std::fs::write(
        temporary_directory.path().join("unit-lib.tar.zst"),
        vec![0_u8; 1_048_576],
    )
    .expect("unit archive written");
    std::fs::write(
        temporary_directory.path().join("integration.tar.zst"),
        vec![0_u8; 2_097_152],
    )
    .expect("integration archive written");
    std::fs::write(temporary_directory.path().join("README.txt"), b"ignored")
        .expect("non-archive file written");

    let archive_entries = read_archive_sizes(temporary_directory.path());

    assert_eq!(
        archive_entries,
        vec![
            ArchiveSizeEntry {
                file_name: "integration.tar.zst".to_owned(),
                size_bytes: 2_097_152,
            },
            ArchiveSizeEntry {
                file_name: "unit-lib.tar.zst".to_owned(),
                size_bytes: 1_048_576,
            },
        ]
    );
    let rendered = render_build_summary(&[], &archive_entries);
    assert!(rendered.contains("| `unit-lib.tar.zst` | 1.00 MiB | 0.001 GB |"));
    assert!(rendered.contains("| **Total** | **3.00 MiB** | **0.003 GB** |"));
}

#[test]
fn should_reject_unknown_or_incomplete_build_summary_arguments() {
    let root = Path::new("/workspace");
    assert!(parse_options(root, &["--timings-dir".to_owned()]).is_err());
    assert!(parse_options(root, &["--archives-dir".to_owned()]).is_err());
    assert!(parse_options(root, &["--bogus".to_owned()]).is_err());
}

#[test]
fn should_handle_empty_inputs_zero_limit_and_missing_archive_directory() {
    let missing_directory = std::env::temp_dir().join("astronomical-nonexistent-archives-dir");
    assert!(read_archive_sizes(&missing_directory).is_empty());
    assert!(
        parse_cargo_timing_html(
            "const UNIT_DATA = [{\"name\": \"a\", \"target\": \"lib\", \"duration\": 1.0}];\n",
            0
        )
        .is_empty()
    );
    let empty_report = render_build_summary(&[], &[]);
    assert!(empty_report.contains("No timing reports or nextest archives found."));
}
