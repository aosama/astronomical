//! Runner for `astronomical ngram` inside the `astronomical` binary.

use std::io::{self, IsTerminal};
use std::process::ExitCode;
use std::time::Duration;

use super::{
    DAEMON_VERB_STAGE_TIMEOUT, own_runtime_instance_and_ipc_socket_paths,
    report_daemon_verb_outcome, run_with_current_thread_runtime,
};

/// Each compilation progress heartbeat arrives roughly every 5 seconds; 5 minutes
/// bounds silence between two heartbeats without cutting off multi-phrasing compiles.
const NGRAM_HEARTBEAT_STAGE_TIMEOUT: Duration = Duration::from_secs(300);

pub(super) fn run_ngram_verb(ngram_arguments: astronomical_cli::NgramArguments) -> ExitCode {
    run_with_current_thread_runtime(|ngram_runtime| {
        let mut stdout = io::stdout();
        let mut stderr = io::stderr();
        let stderr_is_tty = stderr.is_terminal();
        let (runtime_instance, candidate_socket_paths) =
            own_runtime_instance_and_ipc_socket_paths();
        let mut dependencies = astronomical_cli::NgramDependencies {
            candidate_socket_paths,
            runtime_instance,
            stdout: &mut stdout,
            stderr: &mut stderr,
            stderr_is_tty,
            connect_timeout: DAEMON_VERB_STAGE_TIMEOUT,
            stage_timeout: NGRAM_HEARTBEAT_STAGE_TIMEOUT,
        };
        let outcome = ngram_runtime.block_on(astronomical_cli::run_ngram(
            &ngram_arguments,
            &mut dependencies,
        ));
        report_daemon_verb_outcome(outcome, |_| false, &mut stderr)
    })
}
