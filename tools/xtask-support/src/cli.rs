//! Lightweight CLI argument helpers and grouped multi-line help formatting.

use std::path::Path;
use std::process::ExitCode;

use crate::repository_root::{resolve_repository_root, take_repository_root_override};

/// Parses the common zero-argument or `--check`-only CLI contract.
pub fn is_check_only(arguments: &[String], usage: &str) -> Result<bool, String> {
    match arguments {
        [] => Ok(false),
        [check_flag] if check_flag == "--check" => Ok(true),
        _ => Err(usage.to_owned()),
    }
}

/// Converts `Result<(), String>` into a process [`ExitCode`], printing errors
/// to standard error.
pub fn exit_code_from_result(command_result: Result<(), String>) -> ExitCode {
    if let Err(failure_message) = command_result {
        eprintln!("{failure_message}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// Uniform handler signature for table-driven subcommand dispatch (keeps
/// cyclomatic complexity constant regardless of subcommand count).
#[derive(Clone, Copy)]
pub enum CommandHandler {
    RootedResult(fn(&Path, &[String]) -> Result<(), String>),
    RootedExit(fn(&Path, &[String]) -> ExitCode),
    StandaloneResult(fn(&[String]) -> Result<(), String>),
}

/// One table entry mapping a subcommand name to its handler.
#[derive(Clone, Copy)]
pub struct CommandSpec {
    pub name: &'static str,
    pub handler: CommandHandler,
}

impl CommandSpec {
    pub const fn rooted(
        name: &'static str,
        run_fn: fn(&Path, &[String]) -> Result<(), String>,
    ) -> Self {
        Self {
            name,
            handler: CommandHandler::RootedResult(run_fn),
        }
    }

    pub const fn rooted_exit(name: &'static str, run_fn: fn(&Path, &[String]) -> ExitCode) -> Self {
        Self {
            name,
            handler: CommandHandler::RootedExit(run_fn),
        }
    }

    pub const fn standalone(
        name: &'static str,
        run_fn: fn(&[String]) -> Result<(), String>,
    ) -> Self {
        Self {
            name,
            handler: CommandHandler::StandaloneResult(run_fn),
        }
    }
}

/// Self-describing group of commands owned by one `tools/xtask-*` crate.
#[derive(Clone, Copy)]
pub struct CommandGroup {
    pub binary_label: &'static str,
    pub help_sections: &'static [HelpSection],
    pub commands: &'static [CommandSpec],
}

impl CommandGroup {
    /// Dispatches `command_name` if it belongs to this group.
    pub fn dispatch(
        &self,
        command_name: &str,
        repository_root: &Path,
        arguments: &[String],
    ) -> Option<ExitCode> {
        dispatch_table(self.commands, command_name, repository_root, arguments)
    }

    /// Runs this group as a standalone CLI binary (`xtask-ci`, `xtask-checks`,
    /// `xtask-app`).
    pub fn run_as_binary(&self) -> ExitCode {
        let mut arguments: Vec<String> = std::env::args().skip(1).collect();
        let repository_root_override = take_repository_root_override(&mut arguments);
        let Some(command_name) = arguments.first().map(String::as_str) else {
            eprint!(
                "{}",
                format_grouped_help(self.binary_label, self.help_sections)
            );
            return ExitCode::from(2);
        };
        if matches!(command_name, "--help" | "-h") {
            eprint!(
                "{}",
                format_grouped_help(self.binary_label, self.help_sections)
            );
            return ExitCode::SUCCESS;
        }
        let repository_root = repository_root_override.unwrap_or_else(resolve_repository_root);
        match self.dispatch(command_name, &repository_root, &arguments[1..]) {
            Some(exit_code) => exit_code,
            None => {
                eprintln!("unknown {} command: {command_name}", self.binary_label);
                eprint!(
                    "{}",
                    format_grouped_help(self.binary_label, self.help_sections)
                );
                ExitCode::from(2)
            }
        }
    }
}

/// Dispatches `command_name` against a static [`CommandSpec`] table.
pub fn dispatch_table(
    commands: &[CommandSpec],
    command_name: &str,
    repository_root: &Path,
    arguments: &[String],
) -> Option<ExitCode> {
    let spec = commands.iter().find(|entry| entry.name == command_name)?;
    let exit_code = match spec.handler {
        CommandHandler::RootedResult(run_fn) => {
            exit_code_from_result(run_fn(repository_root, arguments))
        }
        CommandHandler::RootedExit(run_fn) => run_fn(repository_root, arguments),
        CommandHandler::StandaloneResult(run_fn) => exit_code_from_result(run_fn(arguments)),
    };
    Some(exit_code)
}

/// One help section grouping related commands for readable `--help` output.
#[derive(Clone, Copy)]
pub struct HelpSection {
    pub title: &'static str,
    pub entries: &'static [(&'static str, &'static str)],
}

/// Renders categorized, aligned multi-line usage output instead of an unwrapped
/// single-line synopsis wall.
pub fn format_grouped_help(binary_label: &str, sections: &[HelpSection]) -> String {
    let mut output =
        format!("Usage: {binary_label} [--repository-root PATH] <command> [args...]\n");
    for section in sections {
        output.push('\n');
        output.push_str(section.title);
        output.push_str(":\n");
        for (command_name, summary) in section.entries {
            output.push_str(&format!("  {command_name:<34} {summary}\n"));
        }
    }
    output
}

#[cfg(test)]
#[path = "cli_tests.rs"]
mod tests;
