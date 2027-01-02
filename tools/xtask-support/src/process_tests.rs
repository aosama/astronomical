use std::process::Command;

use super::{non_empty_trimmed_lines, run_command_stdout};

#[test]
fn should_return_stdout_for_succeeding_command_and_error_for_failure() {
    let mut ok_command = Command::new("sh");
    ok_command.args(["-c", "printf 'hello\\n'"]);
    assert_eq!(
        run_command_stdout(&mut ok_command, "sh").unwrap(),
        "hello\n"
    );

    let mut failing_command = Command::new("sh");
    failing_command.args(["-c", "printf 'boom\\n' >&2; exit 3"]);
    let failure_message = run_command_stdout(&mut failing_command, "sh").unwrap_err();
    assert!(failure_message.contains("sh failed"));
    assert!(failure_message.contains("boom"));
}

#[test]
fn should_split_non_empty_trimmed_lines() {
    assert_eq!(
        non_empty_trimmed_lines(b"  alpha \n\n  \n beta\r\n"),
        vec!["alpha".to_owned(), "beta".to_owned()]
    );
    assert!(non_empty_trimmed_lines(b"   \n\t\n").is_empty());
}
