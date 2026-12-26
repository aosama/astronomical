//! Executes `xcrun coreai-build` commands with 5-second progress heartbeats for
//! long ahead-of-time Neural Engine specializations (issue #3544).

use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use neural_engine::core_ai::{device_architecture_name, is_core_ai_available};

use super::arguments::CoreAiAneCommand;

const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(5);

/// Abstraction over `xcrun coreai-build` process invocation so unit tests can
/// verify exact argument forwarding and failure reporting without requiring
/// Xcode 27's Metal/CoreAI toolchain on Linux CI runners.
pub trait CoreAiBuildExecutor {
    fn is_tool_available(&self) -> bool;
    fn run_xcrun(&self, xcrun_arguments: &[String]) -> Result<(), String>;
}

/// Real macOS `xcrun coreai-build` executor with a 5-second progress heartbeat.
pub struct SystemXcrunCoreAiExecutor;

impl CoreAiBuildExecutor for SystemXcrunCoreAiExecutor {
    fn is_tool_available(&self) -> bool {
        Command::new("xcrun")
            .args(["--find", "coreai-build"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }

    fn run_xcrun(&self, xcrun_arguments: &[String]) -> Result<(), String> {
        let started_at = Instant::now();
        let mut child = Command::new("xcrun")
            .args(xcrun_arguments)
            .spawn()
            .map_err(|error| format!("failed to launch `xcrun coreai-build`: {error}"))?;
        let verb = xcrun_arguments.get(1).map_or("run", |text| text.as_str());

        let mut next_heartbeat = HEARTBEAT_INTERVAL;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    if status.success() {
                        eprintln!(
                            "[coreai-ane] verb={verb} status=done elapsed_seconds={:.1}",
                            started_at.elapsed().as_secs_f64()
                        );
                        return Ok(());
                    }
                    return Err(format!(
                        "`xcrun coreai-build {verb}` failed with exit status {status}"
                    ));
                }
                Ok(None) => {
                    if started_at.elapsed() >= next_heartbeat {
                        eprintln!(
                            "[coreai-ane] verb={verb} status=running elapsed_seconds={:.1} eta=waiting_on_coreai_build",
                            started_at.elapsed().as_secs_f64()
                        );
                        next_heartbeat += HEARTBEAT_INTERVAL;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
                Err(wait_error) => {
                    return Err(format!(
                        "failed while waiting on `xcrun coreai-build`: {wait_error}"
                    ));
                }
            }
        }
    }
}

/// Entry point invoked by `cargo xtask coreai-ane`.
pub fn run(arguments: &[String]) -> Result<(), String> {
    run_with_executor(arguments, &SystemXcrunCoreAiExecutor)
}

pub fn run_with_executor(
    arguments: &[String],
    executor: &dyn CoreAiBuildExecutor,
) -> Result<(), String> {
    let mut command = CoreAiAneCommand::parse(arguments)?;
    if let CoreAiAneCommand::Compile { architectures, .. } = &mut command
        && architectures.is_empty()
        && is_core_ai_available()
        && let Some(host_arch) = device_architecture_name()
    {
        // Default single-host `compile` without `--architecture` to the active
        // Apple Silicon Neural Engine architecture (such as `h17s`) so local
        // specialization finishes in one pass instead of compiling every SoC.
        architectures.push(host_arch.to_owned());
    }
    if !executor.is_tool_available() {
        return Err(
            "`xcrun coreai-build` is unavailable on this host (requires Xcode 27 / macOS 27 Metal & CoreAI toolchain)".to_owned(),
        );
    }
    let xcrun_arguments = command.to_xcrun_arguments();
    executor.run_xcrun(&xcrun_arguments)
}

#[cfg(test)]
#[path = "coreai_ane_tests.rs"]
mod tests;
