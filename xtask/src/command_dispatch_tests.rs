use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::command_dispatch::{all_help_sections, dispatch_xtask_command, usage_text};

#[test]
fn should_advertise_unique_commands_across_all_help_sections() {
    let mut seen = BTreeSet::new();
    for section in all_help_sections() {
        assert!(!section.title.is_empty());
        assert!(!section.entries.is_empty());
        for (command_name, summary) in section.entries {
            assert!(!summary.is_empty(), "{command_name} needs a summary");
            assert!(
                seen.insert(*command_name),
                "duplicate help entry for {command_name}"
            );
        }
    }
    assert!(seen.contains("classify-scope"));
    assert!(seen.contains("check-architecture"));
    assert!(seen.contains("app"));
    assert!(seen.contains("measure-speed"));
    assert!(seen.contains("site-layout"));
    assert!(seen.contains("convert-kev"));
    assert!(seen.contains("hook"));
}

#[test]
fn should_return_exit_2_for_missing_or_unknown_command_and_0_for_help() {
    assert_eq!(
        dispatch_xtask_command(Vec::new(), || PathBuf::from(".")),
        ExitCode::from(2)
    );
    assert_eq!(
        dispatch_xtask_command(vec!["no-such-command".to_owned()], || PathBuf::from(".")),
        ExitCode::from(2)
    );
    assert_eq!(
        dispatch_xtask_command(vec!["--help".to_owned()], || PathBuf::from(".")),
        ExitCode::SUCCESS
    );
    assert!(usage_text().contains("Usage: cargo xtask"));
}
