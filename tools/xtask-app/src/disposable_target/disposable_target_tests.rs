//! Unit tests for the pure logic of `cargo xtask disposable-target`, the
//! typed port of the retired `scripts/run-in-disposable-cargo-target.sh`.

use crate::disposable_target::{
    UsageError, allocated_bytes_from_du_output, disposable_target_entropy,
    disposable_target_suffix, exit_code_from_status, is_valid_lane_name,
    lane_root_string_is_acceptable, marker_identity, parse_arguments, select_rustc_wrapper,
};

fn lane_arguments(lane_name: &str, command: &[&str]) -> Vec<String> {
    let mut arguments = vec!["--lane".to_owned(), lane_name.to_owned(), "--".to_owned()];
    arguments.extend(
        command
            .iter()
            .map(|command_part| (*command_part).to_owned()),
    );
    arguments
}

fn run_shell_exit_status(exit_code: i32) -> std::process::ExitStatus {
    std::process::Command::new("sh")
        .arg("-c")
        .arg(format!("exit {exit_code}"))
        .status()
        .expect("the exit-status fixture should run")
}

fn first_suffix(epoch_nanos: u128, process_id: u32) -> String {
    let entropy = disposable_target_entropy(epoch_nanos, process_id)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    disposable_target_suffix(entropy)
}

#[test]
fn should_validate_lane_names_and_parse_cli_arguments() {
    for valid_lane_name in ["abc", "a-b-c", "lane123", "a1-b2", "direct-mlx", "x"] {
        assert!(
            is_valid_lane_name(valid_lane_name),
            "{valid_lane_name} should be a valid lane name"
        );
    }
    for invalid_lane_name in [
        "",
        "Direct-Mlx",
        "direct_mlx",
        "direct mlx",
        "-escape",
        "escape-",
        "../escape",
        "a/../b",
    ] {
        assert!(
            !is_valid_lane_name(invalid_lane_name),
            "{invalid_lane_name} should be rejected"
        );
    }

    let parsed_journey = parse_arguments(&lane_arguments(
        "app-release",
        &["scripts/internal/x.sh", "--flag"],
    ))
    .expect("a well-formed invocation should parse");
    assert_eq!(parsed_journey.lane_name, "app-release");
    assert_eq!(parsed_journey.command, ["scripts/internal/x.sh", "--flag"]);

    assert!(matches!(
        parse_arguments(&lane_arguments("../escape", &["cmd"])),
        Err(UsageError::LaneName(lane_name)) if lane_name == "../escape"
    ));
    for malformed_invocation in [
        vec![
            "build".to_owned(),
            "--".to_owned(),
            "cargo".to_owned(),
            "build".to_owned(),
        ],
        lane_arguments("lane", &[]),
        vec![
            "--lane".to_owned(),
            "lane".to_owned(),
            "cmd".to_owned(),
            "arg".to_owned(),
        ],
    ] {
        assert!(matches!(
            parse_arguments(&malformed_invocation),
            Err(UsageError::PrintUsage)
        ));
    }
}

#[test]
fn should_format_marker_identity_and_validate_lane_root_directories() {
    assert_eq!(
        marker_identity("app-release"),
        "astronomical-disposable-cargo-target-v1:app-release"
    );

    assert!(lane_root_string_is_acceptable("/private/tmp"));
    assert!(lane_root_string_is_acceptable("/var/folders/lane-root"));
    for unacceptable_root in ["", ".", "..", "/", "tmp/cargo-lanes"] {
        assert!(!lane_root_string_is_acceptable(unacceptable_root));
    }
}

#[test]
fn should_parse_allocated_bytes_from_du_output_and_reject_malformed_or_overflowing_counts() {
    assert_eq!(
        allocated_bytes_from_du_output("4\t/private/tmp/astronomical-cargo-lane.abc123\n"),
        Ok(4 * 1024)
    );
    assert_eq!(
        allocated_bytes_from_du_output("2048 /private/tmp/target\n"),
        Ok(2048 * 1024)
    );

    assert_eq!(allocated_bytes_from_du_output("n/a\t/path\n"), Err(()));
    assert_eq!(allocated_bytes_from_du_output(""), Err(()));
    assert_eq!(
        allocated_bytes_from_du_output(&format!("{}\t/path\n", u64::MAX)),
        Err(())
    );
}

#[test]
fn should_select_rustc_wrapper_and_extract_process_exit_codes() {
    assert_eq!(
        select_rustc_wrapper(Some("sccache"), true),
        Some("sccache".to_owned())
    );
    assert_eq!(
        select_rustc_wrapper(Some("custom-wrapper"), false),
        Some("custom-wrapper".to_owned())
    );
    assert_eq!(
        select_rustc_wrapper(Some(""), true),
        Some("sccache".to_owned())
    );
    assert_eq!(select_rustc_wrapper(Some(""), false), None);
    assert_eq!(select_rustc_wrapper(None, true), Some("sccache".to_owned()));
    assert_eq!(select_rustc_wrapper(None, false), None);

    assert_eq!(exit_code_from_status(&run_shell_exit_status(0)), 0);
    assert_eq!(exit_code_from_status(&run_shell_exit_status(23)), 23);
}

#[test]
fn should_generate_collision_resistant_six_character_disposable_target_suffixes() {
    // The old seed let ids 1 and 65 collide within one second.
    assert_ne!(
        first_suffix(1_700_000_000_000_000_000, 1),
        first_suffix(1_700_000_000_000_000_000, 65)
    );
    assert_ne!(
        first_suffix(1_700_000_000_000_000_000, 4242),
        first_suffix(1_700_000_000_000_000_001, 4242)
    );

    for entropy_seed in [0, u64::MAX, 0x9E37_79B9_7F4A_7C15] {
        let suffix = disposable_target_suffix(entropy_seed);
        assert_eq!(suffix.len(), 6);
        assert!(
            suffix
                .chars()
                .all(|suffix_character| suffix_character.is_ascii_lowercase()
                    || suffix_character.is_ascii_digit())
        );
    }
}
