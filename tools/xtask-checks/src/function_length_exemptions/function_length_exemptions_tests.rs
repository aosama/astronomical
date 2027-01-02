use std::fs;
use std::path::Path;

use crate::function_length_exemptions::{
    ExemptionKind, FunctionLengthExemption, exemption_line_numbers, exemption_report_lines,
    find_function_length_exemptions,
};

fn repository_with_budgeted_clippy_configuration() -> tempfile::TempDir {
    let repository_directory = tempfile::tempdir().expect("a temporary repository");
    write_file(
        &repository_directory.path().join("clippy.toml"),
        "too-many-lines-threshold = 80\n",
    );
    repository_directory
}

fn write_file(file_path: &Path, file_text: &str) {
    let parent_directory = file_path.parent().expect("every written file has a folder");
    fs::create_dir_all(parent_directory).expect("the file's folder");
    fs::write(file_path, file_text).expect("the file");
}

fn attribute_exemption(relative_path: &str) -> FunctionLengthExemption {
    FunctionLengthExemption {
        relative_path: relative_path.to_owned(),
        line_number: 1,
        kind: ExemptionKind::LintAttribute,
    }
}

#[test]
fn should_detect_function_and_module_length_exemptions_across_attribute_forms() {
    // Built with concat! where needed so no line of this file starts with an
    // exemption attribute that the repository-wide scanner would report.
    for (source_text, expected_lines) in [
        (
            "fn short() {}\n\n#[expect(clippy::too_many_lines)]\nfn long() {}\n",
            &[3][..],
        ),
        (
            concat!(
                "#![allow(clippy::too_many_lines)]\n",
                "#[cfg_attr(feature = \"direct-mlx\", allow(clippy::too_many_lines))]\n",
                "fn long() {}\n",
            ),
            &[1, 2],
        ),
        (
            concat!("#![allow(clippy::pedantic)]\n", "fn long() {}\n"),
            &[1],
        ),
        (
            "#[expect(\n    clippy::too_many_lines,\n    reason = \"table\"\n)]\nfn long() {}\n",
            &[1],
        ),
        (
            "fn production() {}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    #[expect(clippy::too_many_lines)]\n    fn long_test() {}\n}\n",
            &[6],
        ),
        (
            "#[cfg(test)]\n#[path = \"thing_tests.rs\"]\nmod tests;\n\n#[expect(clippy::too_many_lines)]\nfn long() {}\n",
            &[5],
        ),
        (
            concat!(
                "#[error(\"range [{start}, {end})\")]\n",
                "struct RangeError;\n",
                "#[expect(clippy::too_many_lines)]\n",
                "fn long() {}\n",
            ),
            &[3],
        ),
        (
            concat!(
                "#[test] // see [the issue\n",
                "fn short() {}\n",
                "#[allow(clippy::too_many_lines)]\n",
                "fn long() {}\n",
            ),
            &[3],
        ),
    ] {
        assert_eq!(exemption_line_numbers(source_text), expected_lines);
    }
}

#[test]
fn should_ignore_enforcing_attributes_comments_strings_and_empty_sources_and_format_reports() {
    assert!(exemption_line_numbers("").is_empty());
    assert!(
        exemption_line_numbers(
            "#[deny(clippy::too_many_lines)]\nfn a() {}\n#[warn(clippy::too_many_lines)]\nfn b() {}\n"
        )
        .is_empty()
    );
    assert!(
        exemption_line_numbers(
            "// #[expect(clippy::too_many_lines)] was removed\n\
             const LINT: &str = \"#[allow(clippy::too_many_lines)]\";\n"
        )
        .is_empty()
    );

    let report_lines = exemption_report_lines(&[FunctionLengthExemption {
        relative_path: "crates/engine/engine-core/src/thing.rs".to_owned(),
        line_number: 42,
        kind: ExemptionKind::LintAttribute,
    }]);
    assert_eq!(report_lines.len(), 1);
    assert!(report_lines[0].contains("reason=lint-exemption"));
    assert!(report_lines[0].contains("location=crates/engine/engine-core/src/thing.rs:42"));
    assert!(report_lines[0].contains("hint=split the function into named steps of at most 80"));
}

#[test]
fn should_scan_production_test_and_manifest_exemptions_while_skipping_third_party() {
    let exempted_function = concat!("#[expect(clippy::too_many_lines)]\n", "fn long() {}\n");

    let third_party_repo = repository_with_budgeted_clippy_configuration();
    write_file(
        &third_party_repo
            .path()
            .join("crates/engine/thing/third-party/pinned.rs"),
        exempted_function,
    );
    let (third_party_exemptions, scanned_file_count) =
        find_function_length_exemptions(third_party_repo.path()).expect("third-party scan reads");
    assert!(third_party_exemptions.is_empty());
    assert_eq!(scanned_file_count, 1);

    let source_repo = repository_with_budgeted_clippy_configuration();
    let crate_directory = source_repo.path().join("crates/engine/thing");
    write_file(&crate_directory.join("src/lib.rs"), exempted_function);
    write_file(&crate_directory.join("src/short.rs"), "fn short() {}\n");
    write_file(&crate_directory.join("tests/journey.rs"), exempted_function);
    let (source_exemptions, _) =
        find_function_length_exemptions(source_repo.path()).expect("source scan reads");
    assert_eq!(
        source_exemptions,
        [
            attribute_exemption("crates/engine/thing/src/lib.rs"),
            attribute_exemption("crates/engine/thing/tests/journey.rs"),
        ]
    );

    let config_repo = repository_with_budgeted_clippy_configuration();
    let config_crate = config_repo.path().join("crates/engine/thing");
    write_file(
        &config_crate.join("Cargo.toml"),
        "[package]\nname = \"thing\"\n\n[lints.clippy]\ntoo_many_lines = \"allow\"\n",
    );
    write_file(
        &config_crate.join("clippy.toml"),
        "too-many-lines-threshold = 200\n",
    );
    let (config_exemptions, _) =
        find_function_length_exemptions(config_repo.path()).expect("config scan reads");
    let exemption_kinds: Vec<ExemptionKind> = config_exemptions
        .iter()
        .map(|exemption| exemption.kind)
        .collect();
    assert_eq!(
        exemption_kinds,
        [
            ExemptionKind::ManifestLintLevel,
            ExemptionKind::ManifestWithoutDeny,
            ExemptionKind::NestedClippyConfiguration,
        ]
    );
}

#[cfg(unix)]
#[test]
fn should_fail_naming_a_source_that_cannot_be_read() {
    use std::os::unix::fs::PermissionsExt;

    let repository_directory = repository_with_budgeted_clippy_configuration();
    let unreadable_source = repository_directory
        .path()
        .join("crates/engine/thing/src/lib.rs");
    write_file(&unreadable_source, "fn short() {}\n");
    fs::set_permissions(&unreadable_source, fs::Permissions::from_mode(0o000))
        .expect("the source should accept new permissions");

    let scan_error = find_function_length_exemptions(repository_directory.path())
        .expect_err("an unreadable source should fail the scan");

    fs::set_permissions(&unreadable_source, fs::Permissions::from_mode(0o644))
        .expect("the source should accept its permissions back so the folder can be removed");
    assert!(scan_error.contains("could not read crates/engine/thing/src/lib.rs"));
}
