//! Decides the compiler launcher the native CMake build hands to every C,
//! C++ and CUDA compile: sccache when sccache is how the developer or CI
//! wraps Rust compiles, and nothing otherwise.
//!
//! Cargo tells a build script its wrapper through `RUSTC_WRAPPER`, but
//! `cargo xtask prewarm-native-build` and the test runner's native build run
//! outside a build script, where a wrapper set the usual Cargo way
//! (`build.rustc-wrapper` in a configuration file) is invisible in the
//! environment. On a Linux machine with an NVIDIA GPU that made a two-file
//! MLX patch rebuild in about 520 s instead of 66 s, silently (issue #2714).
//! So the wrapper is resolved the way Cargo resolves it: `RUSTC_WRAPPER`,
//! then `CARGO_BUILD_RUSTC_WRAPPER`, then the configuration files from the
//! working directory upward, then Cargo's home.
//!
//! The launcher stays out of the native build identity: it changes how fast
//! the build runs, never the bytes it produces.

use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
};

/// Cargo's own wrapper variable. An empty value switches the wrapper off,
/// overriding any configuration file, exactly as Cargo treats it.
pub const RUSTC_WRAPPER_VARIABLE: &str = "RUSTC_WRAPPER";
/// Cargo's environment form of `build.rustc-wrapper`, below `RUSTC_WRAPPER`
/// and above every configuration file.
const CARGO_BUILD_RUSTC_WRAPPER_VARIABLE: &str = "CARGO_BUILD_RUSTC_WRAPPER";
const SCCACHE_EXECUTABLE_NAME: &str = "sccache";

/// Where the wrapper setting that chose the launcher came from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum WrapperSetting {
    Environment(OsString),
    CargoConfiguration {
        wrapper_program: PathBuf,
        configuration_file: PathBuf,
    },
}

/// Why a build runs without a launcher; printed so the slow path is visible.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum MissingLauncherReason {
    NoWrapperConfigured,
    WrapperSwitchedOff,
    /// Only sccache is forwarded: it never changes the compiled bytes. Any
    /// other wrapper could rewrite compilations in ways the fingerprinted
    /// toolchain never promised, so it is left to Cargo alone.
    WrapperIsNotSccache(PathBuf),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum CompilerLauncherDecision {
    Sccache {
        launcher_path: PathBuf,
        wrapper_setting: WrapperSetting,
    },
    NoLauncher(MissingLauncherReason),
}

impl CompilerLauncherDecision {
    pub(crate) fn launcher_path(&self) -> Option<&Path> {
        match self {
            Self::Sccache { launcher_path, .. } => Some(launcher_path),
            Self::NoLauncher(_) => None,
        }
    }

    /// The one line a native build prints about its launcher.
    pub(crate) fn log_line(&self) -> String {
        match self {
            Self::Sccache {
                launcher_path,
                wrapper_setting: WrapperSetting::Environment(_),
            } => format!(
                "[native-build] compiler-launcher={} source=environment",
                launcher_path.display()
            ),
            Self::Sccache {
                launcher_path,
                wrapper_setting:
                    WrapperSetting::CargoConfiguration {
                        configuration_file, ..
                    },
            } => format!(
                "[native-build] compiler-launcher={} source=cargo-configuration file={}",
                launcher_path.display(),
                configuration_file.display()
            ),
            Self::NoLauncher(reason) => {
                format!(
                    "[native-build] compiler-launcher=none reason={}",
                    reason.describe()
                )
            }
        }
    }
}

impl MissingLauncherReason {
    fn describe(&self) -> String {
        match self {
            Self::NoWrapperConfigured => "no-rustc-wrapper-configured".to_owned(),
            Self::WrapperSwitchedOff => "rustc-wrapper-set-empty".to_owned(),
            Self::WrapperIsNotSccache(wrapper_program) => format!(
                "rustc-wrapper-is-not-sccache wrapper={}",
                wrapper_program.display()
            ),
        }
    }
}

/// Resolves the launcher from this process's environment and the Cargo
/// configuration files Cargo itself would read from the working directory.
pub(crate) fn resolve_compiler_launcher() -> CompilerLauncherDecision {
    let working_directory = env::current_dir().ok();
    decide_compiler_launcher(wrapper_setting_in_cargo_order(
        env::var_os(RUSTC_WRAPPER_VARIABLE),
        env::var_os(CARGO_BUILD_RUSTC_WRAPPER_VARIABLE),
        working_directory.as_deref(),
        cargo_home_directory().as_deref(),
    ))
}

/// The wrapper setting Cargo would use, in Cargo's order: `RUSTC_WRAPPER`,
/// then `CARGO_BUILD_RUSTC_WRAPPER`, then the configuration files. A variable
/// set to an empty value still wins, because Cargo reads that as "no wrapper".
pub(crate) fn wrapper_setting_in_cargo_order(
    rustc_wrapper: Option<OsString>,
    cargo_build_rustc_wrapper: Option<OsString>,
    working_directory: Option<&Path>,
    cargo_home: Option<&Path>,
) -> Option<WrapperSetting> {
    if let Some(environment_wrapper) = rustc_wrapper.or(cargo_build_rustc_wrapper) {
        return Some(WrapperSetting::Environment(environment_wrapper));
    }
    configured_rustc_wrapper(working_directory?, cargo_home)
}

/// The pure decision: sccache becomes the launcher, anything else does not.
pub(crate) fn decide_compiler_launcher(
    wrapper_setting: Option<WrapperSetting>,
) -> CompilerLauncherDecision {
    let Some(wrapper_setting) = wrapper_setting else {
        return CompilerLauncherDecision::NoLauncher(MissingLauncherReason::NoWrapperConfigured);
    };
    let wrapper_program = match &wrapper_setting {
        WrapperSetting::Environment(rustc_wrapper) => PathBuf::from(rustc_wrapper),
        WrapperSetting::CargoConfiguration {
            wrapper_program, ..
        } => wrapper_program.clone(),
    };
    if wrapper_program.as_os_str().is_empty() {
        return CompilerLauncherDecision::NoLauncher(MissingLauncherReason::WrapperSwitchedOff);
    }
    let is_sccache = wrapper_program.file_name() == Some(SCCACHE_EXECUTABLE_NAME.as_ref());
    if !is_sccache {
        return CompilerLauncherDecision::NoLauncher(MissingLauncherReason::WrapperIsNotSccache(
            wrapper_program,
        ));
    }
    CompilerLauncherDecision::Sccache {
        launcher_path: wrapper_program,
        wrapper_setting,
    }
}

/// Cargo's home: `CARGO_HOME`, else `.cargo` in the home directory.
fn cargo_home_directory() -> Option<PathBuf> {
    if let Some(cargo_home) = env::var_os("CARGO_HOME") {
        return Some(PathBuf::from(cargo_home));
    }
    Some(PathBuf::from(env::var_os("HOME")?).join(".cargo"))
}

/// The `build.rustc-wrapper` Cargo would use, searching the configuration
/// files in Cargo's order: the working directory and each ancestor, nearest
/// first, then Cargo's home when the walk did not already pass it.
pub(crate) fn configured_rustc_wrapper(
    working_directory: &Path,
    cargo_home: Option<&Path>,
) -> Option<WrapperSetting> {
    for configuration_file in cargo_configuration_files(working_directory, cargo_home) {
        let Ok(configuration_text) = fs::read_to_string(&configuration_file) else {
            continue;
        };
        if let Some(wrapper_value) = rustc_wrapper_in_configuration(&configuration_text) {
            let wrapper_program = program_path(&wrapper_value, &configuration_file);
            return Some(WrapperSetting::CargoConfiguration {
                wrapper_program,
                configuration_file,
            });
        }
    }
    None
}

fn cargo_configuration_files(working_directory: &Path, cargo_home: Option<&Path>) -> Vec<PathBuf> {
    let mut configuration_directories = Vec::new();
    for ancestor in working_directory.ancestors() {
        configuration_directories.push(ancestor.join(".cargo"));
    }
    if let Some(cargo_home) = cargo_home
        && !configuration_directories.contains(&cargo_home.to_path_buf())
    {
        configuration_directories.push(cargo_home.to_path_buf());
    }
    let mut configuration_files = Vec::new();
    for configuration_directory in configuration_directories {
        // Cargo reads the extensionless legacy name when both exist.
        for file_name in ["config", "config.toml"] {
            let configuration_file = configuration_directory.join(file_name);
            if configuration_file.is_file() {
                configuration_files.push(configuration_file);
            }
        }
    }
    configuration_files
}

/// A configured program path, as Cargo resolves one: a bare name is looked
/// up on `PATH` when run, and a relative path with a slash is relative to
/// the directory holding `.cargo`.
fn program_path(wrapper_value: &str, configuration_file: &Path) -> PathBuf {
    let wrapper_path = PathBuf::from(wrapper_value);
    let is_bare_program_name = !wrapper_value.contains('/');
    if is_bare_program_name || wrapper_path.is_absolute() {
        return wrapper_path;
    }
    match configuration_file.parent().and_then(Path::parent) {
        Some(project_directory) => project_directory.join(wrapper_path),
        None => wrapper_path,
    }
}

/// Reads `rustc-wrapper` from a `[build]` table, or the dotted
/// `build.rustc-wrapper` key at the top level.
///
/// Only this one key is read, so a full TOML parser is not added: none is in
/// the lockfile, and this crate is a build dependency every cold build
/// compiles first. A form this reader does not know (an inline `build`
/// table) yields no wrapper, which prints the `none` line rather than
/// failing the build.
pub(crate) fn rustc_wrapper_in_configuration(configuration_text: &str) -> Option<String> {
    let mut current_table = String::new();
    for configuration_line in configuration_text.lines() {
        let trimmed_line = configuration_line.trim();
        if let Some(table_header) = trimmed_line
            .strip_prefix('[')
            .and_then(|rest| rest.split(']').next())
        {
            current_table = table_header.trim().to_owned();
            continue;
        }
        let Some((key, raw_value)) = trimmed_line.split_once('=') else {
            continue;
        };
        let full_key = match (current_table.as_str(), key.trim()) {
            ("", top_level_key) => top_level_key.to_owned(),
            (table, table_key) => format!("{table}.{table_key}"),
        };
        if full_key == "build.rustc-wrapper" {
            return toml_string_value(raw_value.trim());
        }
    }
    None
}

/// The contents of a basic (`"…"`) or literal (`'…'`) TOML string, without
/// escape processing: a wrapper path holds no escapes on macOS or Linux.
fn toml_string_value(raw_value: &str) -> Option<String> {
    let quote_character = raw_value.chars().next()?;
    if quote_character != '"' && quote_character != '\'' {
        return None;
    }
    let string_body = &raw_value[1..];
    let closing_quote_index = string_body.find(quote_character)?;
    Some(string_body[..closing_quote_index].to_owned())
}

#[cfg(test)]
#[path = "compiler_launcher_tests.rs"]
mod compiler_launcher_tests;
