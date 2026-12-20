//! Resolves the host macOS build version (`kern.osversion`) used to key
//! Apple Neural Engine pre-specialization stamps.
//!
//! Core ML's `coreml_model_cache` (`com.apple.e5rt.e5bundlecache/<OSBuild>/`)
//! and `aned` invalidate compiled `.hwx` artifacts whenever macOS updates to a
//! new build, so keying stamps by OS build automatically triggers one
//! background re-specialization after every macOS update.

#[cfg(target_os = "macos")]
use std::process::Command;

/// Reads the current macOS build version (for example `"26B131"`), or returns
/// `None` on non-macOS hosts or when the build string cannot be determined.
#[must_use]
pub(super) fn current_macos_build_version() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        read_command_output("sysctl", &["-n", "kern.osversion"])
            .or_else(|| read_command_output("sw_vers", &["-buildVersion"]))
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

#[cfg(target_os = "macos")]
fn read_command_output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let raw_text = String::from_utf8(output.stdout).ok()?;
    parse_os_build_version(&raw_text)
}

/// Validates and normalizes a single-line OS build version string.
pub(super) fn parse_os_build_version(raw_output: &str) -> Option<String> {
    let trimmed = raw_output.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return None;
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return None;
    }
    Some(trimmed.to_owned())
}

#[cfg(test)]
#[path = "os_build_tests.rs"]
mod tests;
