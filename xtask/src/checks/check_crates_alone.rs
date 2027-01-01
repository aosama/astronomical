//! `cargo xtask check-crates-alone` — checks every crate under `crates/` on
//! its own, with its default features and again with `direct-mlx` where the
//! crate declares it (issue #2536).
//!
//! Every CI lane builds several packages in one Cargo invocation, and Cargo
//! switches a shared dependency's feature on when any package in that build
//! asks for it. A crate that forgets to gate code behind its own `direct-mlx`
//! feature therefore still builds in CI, while `cargo test -p <crate>` breaks
//! for whoever works on that crate alone. That happened three times while the
//! crates were split (#2535, #2552). The check runs in the nightly standalone
//! build rather than on pull requests: the break never reaches a shipped
//! binary, so a night's delay costs less than about 80 extra cargo runs on
//! every pull request.
//!
//! Every check runs before the command fails, so one night reports every
//! broken crate, each with its first error.

use std::path::Path;
use std::process::{Command, Output};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::host_platforms::{
    buildable_crates_under_crates_folder, packages_unbuildable_on_host, read_workspace_metadata,
};
use crate::step_log::log_line;

/// The feature that switches a crate's direct MLX engine code on.
pub(crate) const DIRECT_MLX_FEATURE: &str = "direct-mlx";

/// The serving crate whose `family-*` features are checked in isolation so
/// cross-family coupling or missing `#[cfg]` gates cannot hide behind the
/// default all-families build.
const MODEL_SERVING_PACKAGE: &str = "model-serving";

/// Prefix marking optional per-family feature flags on `model-serving`.
const FAMILY_FEATURE_PREFIX: &str = "family-";

/// How many of cargo's last lines the first failure prints. A failing build
/// script (a native library that is not provisioned, say) puts its cause
/// after the error line, which alone says only that the script failed.
pub(crate) const FAILURE_OUTPUT_TAIL_LINES: usize = 40;

/// How often a long-running check says it is still running.
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

/// One `cargo check` of one crate on its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CrateCheck {
    pub(crate) package_name: String,
    pub(crate) uses_default_features: bool,
    /// `None` checks with no explicit `--features` argument.
    pub(crate) features: Option<String>,
}

impl CrateCheck {
    pub(crate) fn feature_set_label(&self) -> String {
        match (self.uses_default_features, &self.features) {
            (true, None) => "default".to_owned(),
            (true, Some(features)) => features.clone(),
            (false, None) => "no-default".to_owned(),
            (false, Some(features)) => format!("no-default:{features}"),
        }
    }
}

/// A check that failed, with the line a reader needs first and the end of
/// cargo's output, where a failing build script explains itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FailedCrateCheck {
    pub(crate) crate_check: CrateCheck,
    pub(crate) first_error_line: String,
    pub(crate) cargo_output_tail: String,
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    if !arguments.is_empty() {
        return Err("check-crates-alone does not accept arguments".to_owned());
    }
    let workspace_metadata = read_workspace_metadata(repository_root)?;
    let packages_left_out =
        packages_unbuildable_on_host(&workspace_metadata, std::env::consts::OS)?;
    let crate_checks = crate_checks_to_run(&workspace_metadata, &packages_left_out)?;
    let failed_checks = run_every_check(repository_root, &crate_checks)?;
    report_failures(crate_checks.len(), &failed_checks)
}

/// Every crate under the workspace's `crates/` folder that this host can
/// build, in metadata order: its default features, then `direct-mlx` when
/// the crate declares that feature, followed by isolated per-family checks of
/// `model-serving` for every `family-*` feature it declares.
pub(crate) fn crate_checks_to_run(
    workspace_metadata: &Value,
    packages_left_out: &[String],
) -> Result<Vec<CrateCheck>, String> {
    let mut crate_checks = Vec::new();
    for (package_name, workspace_package) in
        buildable_crates_under_crates_folder(workspace_metadata, packages_left_out)?
    {
        crate_checks.push(CrateCheck {
            package_name: package_name.to_owned(),
            uses_default_features: true,
            features: None,
        });
        if workspace_package["features"][DIRECT_MLX_FEATURE].is_array() {
            crate_checks.push(CrateCheck {
                package_name: package_name.to_owned(),
                uses_default_features: true,
                features: Some(DIRECT_MLX_FEATURE.to_owned()),
            });
        }
    }
    crate_checks.extend(model_serving_family_checks_to_run(
        workspace_metadata,
        packages_left_out,
    ));
    Ok(crate_checks)
}

/// Checks every `family-*` feature declared by `model-serving` with
/// `--no-default-features`, plus `direct-mlx,<family>` when `direct-mlx` is
/// declared, in sorted order so CI logs remain deterministic.
fn model_serving_family_checks_to_run(
    workspace_metadata: &Value,
    packages_left_out: &[String],
) -> Vec<CrateCheck> {
    let is_left_out = packages_left_out
        .iter()
        .any(|left_out| left_out == MODEL_SERVING_PACKAGE);
    if is_left_out {
        return Vec::new();
    }
    let Some(model_serving_package) =
        workspace_metadata["packages"]
            .as_array()
            .and_then(|packages| {
                packages
                    .iter()
                    .find(|package| package["name"].as_str() == Some(MODEL_SERVING_PACKAGE))
            })
    else {
        return Vec::new();
    };
    let Some(feature_map) = model_serving_package["features"].as_object() else {
        return Vec::new();
    };
    let has_direct_mlx = feature_map.contains_key(DIRECT_MLX_FEATURE);
    let mut family_features: Vec<&str> = feature_map
        .keys()
        .map(String::as_str)
        .filter(|feature_name| feature_name.starts_with(FAMILY_FEATURE_PREFIX))
        .collect();
    family_features.sort_unstable();

    let mut family_checks = Vec::new();
    for family_feature in family_features {
        family_checks.push(CrateCheck {
            package_name: MODEL_SERVING_PACKAGE.to_owned(),
            uses_default_features: false,
            features: Some(family_feature.to_owned()),
        });
        if has_direct_mlx {
            family_checks.push(CrateCheck {
                package_name: MODEL_SERVING_PACKAGE.to_owned(),
                uses_default_features: false,
                features: Some(format!("{DIRECT_MLX_FEATURE},{family_feature}")),
            });
        }
    }
    family_checks
}

/// `--locked` as the daemon build beside it: a night must fail on a lock file
/// that has drifted, not rewrite it.
pub(crate) fn crate_check_command(repository_root: &Path, crate_check: &CrateCheck) -> Command {
    let mut check_command = Command::new("cargo");
    check_command.current_dir(repository_root).args([
        "check",
        "--locked",
        "-p",
        &crate_check.package_name,
        "--all-targets",
        "--message-format",
        "short",
    ]);
    if !crate_check.uses_default_features {
        check_command.arg("--no-default-features");
    }
    if let Some(features) = &crate_check.features {
        check_command.args(["--features", features]);
    }
    check_command
}

fn run_every_check(
    repository_root: &Path,
    crate_checks: &[CrateCheck],
) -> Result<Vec<FailedCrateCheck>, String> {
    let sweep_started_at = Instant::now();
    let mut failed_checks = Vec::new();
    for (check_index, crate_check) in crate_checks.iter().enumerate() {
        let check_output = run_one_check(repository_root, crate_check)?;
        let check_status = if check_output.status.success() {
            "passed"
        } else {
            let cargo_stderr = String::from_utf8_lossy(&check_output.stderr);
            failed_checks.push(FailedCrateCheck {
                crate_check: crate_check.clone(),
                first_error_line: first_error_line(&cargo_stderr),
                cargo_output_tail: last_lines(&cargo_stderr, FAILURE_OUTPUT_TAIL_LINES),
            });
            "failed"
        };
        let finished_checks = check_index + 1;
        let elapsed_seconds = sweep_started_at.elapsed().as_secs();
        log_line(&format!(
            "check-crates-alone run={finished_checks}/{} percent={} package={} features={} status={check_status} elapsed_seconds={elapsed_seconds} eta_seconds={}",
            crate_checks.len(),
            finished_checks * 100 / crate_checks.len(),
            crate_check.package_name,
            crate_check.feature_set_label(),
            remaining_seconds_estimate(elapsed_seconds, finished_checks, crate_checks.len()),
        ));
    }
    Ok(failed_checks)
}

/// Runs one check on its own thread, so a long one (the first check builds
/// the shared dependencies) says every few seconds that it is still running.
fn run_one_check(repository_root: &Path, crate_check: &CrateCheck) -> Result<Output, String> {
    let mut check_command = crate_check_command(repository_root, crate_check);
    let (output_sender, output_receiver) = mpsc::channel();
    // A closure is the only way to hand the command to the thread.
    std::thread::spawn(move || output_sender.send(check_command.output()));
    let check_started_at = Instant::now();
    loop {
        match output_receiver.recv_timeout(PROGRESS_INTERVAL) {
            Ok(Ok(check_output)) => return Ok(check_output),
            Ok(Err(spawn_error)) => return Err(format!("cargo could not start: {spawn_error}")),
            Err(mpsc::RecvTimeoutError::Timeout) => log_line(&format!(
                "check-crates-alone package={} features={} status=running elapsed_seconds={}",
                crate_check.package_name,
                crate_check.feature_set_label(),
                check_started_at.elapsed().as_secs()
            )),
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("the cargo check thread ended without an answer".to_owned());
            }
        }
    }
}

/// The time the checks not yet run will take at the pace of those that ran;
/// zero before the first one finishes, when there is no pace to go by.
pub(crate) fn remaining_seconds_estimate(
    elapsed_seconds: u64,
    finished_checks: usize,
    total_checks: usize,
) -> u64 {
    if finished_checks == 0 {
        return 0;
    }
    let remaining_checks = total_checks.saturating_sub(finished_checks) as u64;
    elapsed_seconds * remaining_checks / finished_checks as u64
}

/// The first compiler error in cargo's short output, which names the file
/// and line; cargo's last line when no line is an error, so a failure that
/// is not a compile error (a missing dependency, a bad manifest) still says
/// something.
pub(crate) fn first_error_line(cargo_stderr: &str) -> String {
    let mut last_written_line = "";
    for cargo_line in cargo_stderr.lines() {
        let trimmed_line = cargo_line.trim();
        if trimmed_line.starts_with("error") || trimmed_line.contains(": error") {
            return trimmed_line.to_owned();
        }
        if !trimmed_line.is_empty() {
            last_written_line = trimmed_line;
        }
    }
    last_written_line.to_owned()
}

/// The last `line_count` lines of `cargo_stderr`, or all of it when shorter.
pub(crate) fn last_lines(cargo_stderr: &str, line_count: usize) -> String {
    let cargo_lines: Vec<&str> = cargo_stderr.lines().collect();
    let first_kept_line = cargo_lines.len().saturating_sub(line_count);
    cargo_lines[first_kept_line..].join("\n")
}

/// Names every failing check, then prints the end of the first one's cargo
/// output: one night's failures usually share a cause, and the whole output
/// of every failure would bury it.
pub(crate) fn report_failures(
    total_checks: usize,
    failed_checks: &[FailedCrateCheck],
) -> Result<(), String> {
    if failed_checks.is_empty() {
        log_line(&format!(
            "check-crates-alone status=passed checks={total_checks}"
        ));
        return Ok(());
    }
    for failed_check in failed_checks {
        log_line(&format!(
            "check-crates-alone status=failed package={} features={} first_error={}",
            failed_check.crate_check.package_name,
            failed_check.crate_check.feature_set_label(),
            failed_check.first_error_line
        ));
    }
    let first_failure = &failed_checks[0];
    log_line(&format!(
        "check-crates-alone end of cargo's output for package={} features={}:",
        first_failure.crate_check.package_name,
        first_failure.crate_check.feature_set_label()
    ));
    println!("{}", first_failure.cargo_output_tail);
    Err(format!(
        "{} of {total_checks} crate checks failed; run `cargo check -p <crate> --all-targets` with the features named above to see every error",
        failed_checks.len()
    ))
}
