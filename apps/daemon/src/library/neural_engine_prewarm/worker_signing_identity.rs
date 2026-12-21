//! Resolves the macOS code-signing identity (`Identifier` and `TeamIdentifier`)
//! of the inference worker executable for Neural Engine pre-specialization stamps.
//!
//! macOS's `aned` daemon and Core ML's `coreml_model_cache` partition compiled
//! Apple Neural Engine artifacts by the calling binary's signing identity.
//! Recording that identity alongside `worker_executable_path` ensures a signing
//! change at the same bundle path (for example switching from an ephemeral
//! ad-hoc UUID signature to a stable channel-scoped identifier, or between
//! ad-hoc and Developer ID builds) automatically triggers background
//! pre-specialization instead of leaving live requests to compile cold.

use std::path::Path;
#[cfg(target_os = "macos")]
use std::process::Command;

const MAX_SIGNING_FIELD_LENGTH: usize = 256;
const AD_HOC_TEAM_LABEL: &str = "not set";

/// Reads the worker binary's macOS code-signing identity (`"<id>|<team>"`), or
/// returns `None` on non-macOS hosts or when `codesign` metadata is unavailable.
#[must_use]
pub(super) fn resolve_worker_signing_identity(worker_executable_path: &Path) -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let codesign_output = Command::new("codesign")
            .args(["-dv"])
            .arg(worker_executable_path)
            .output()
            .ok()?;
        if !codesign_output.status.success() {
            return None;
        }
        let stderr_text = String::from_utf8_lossy(&codesign_output.stderr);
        if !stderr_text.trim().is_empty() {
            return parse_worker_signing_identity(&stderr_text);
        }
        let stdout_text = String::from_utf8_lossy(&codesign_output.stdout);
        parse_worker_signing_identity(&stdout_text)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = worker_executable_path;
        None
    }
}

/// Parses `Identifier=` and `TeamIdentifier=` from `codesign -dv` output into a
/// single normalized stamp key (`"<identifier>|<team_identifier>"`).
pub(super) fn parse_worker_signing_identity(codesign_output: &str) -> Option<String> {
    let mut signing_identifier: Option<&str> = None;
    let mut team_identifier: Option<&str> = None;
    for output_line in codesign_output.lines() {
        if let Some(raw_identifier) = output_line.strip_prefix("Identifier=") {
            signing_identifier = Some(sanitize_signing_field(raw_identifier)?);
        } else if let Some(raw_team) = output_line.strip_prefix("TeamIdentifier=") {
            team_identifier = Some(sanitize_signing_field(raw_team)?);
        }
    }
    let identifier = signing_identifier?;
    let team = team_identifier.unwrap_or(AD_HOC_TEAM_LABEL);
    Some(format!("{identifier}|{team}"))
}

fn sanitize_signing_field(raw_field: &str) -> Option<&str> {
    let trimmed_field = raw_field.trim();
    if trimmed_field.is_empty() || trimmed_field.len() > MAX_SIGNING_FIELD_LENGTH {
        return None;
    }
    if trimmed_field
        .chars()
        .any(|character| character.is_control() || character == '|')
    {
        return None;
    }
    Some(trimmed_field)
}

#[cfg(test)]
#[path = "worker_signing_identity_tests.rs"]
mod tests;
