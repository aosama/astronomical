//! Single-process parallel pre-commit hook runner.

use std::path::Path;
use std::process::Command;
use std::time::Instant;

use crate::{check_duplication, check_metal_kernels, checks, crap_baseline};
use xtask_ci::ci::staged_package_scope::staged_paths;

/// Which pre-commit gates apply to a commit's staged files.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct PreCommitPlan {
    pub(crate) check_mod_wiring: bool,
    pub(crate) check_shared_palette: bool,
    pub(crate) check_crap_baseline: bool,
    pub(crate) check_duplication: bool,
    pub(crate) check_metal_kernels: bool,
    pub(crate) check_function_length: bool,
    pub(crate) check_default_features: bool,
    pub(crate) check_acceptance_features: bool,
    pub(crate) check_coverage_floor: bool,
}

const PALETTE_INPUT_PATHS: [&str; 3] = [
    "apps/shared-palette.yaml",
    "apps/thin-talk/web/src/tokens.css",
    "apps/daemon-observatory/console/console.css",
];

const CRAP_INPUT_PATHS: [&str; 3] = [
    "crap-baseline.json",
    "crap-admissions.json",
    ".cargo-crap.toml",
];

/// Computes the exact set of pre-commit gates triggered by `staged_files`.
pub(crate) fn plan_for_staged_paths(staged_files: &[String]) -> PreCommitPlan {
    let mut plan = PreCommitPlan::default();
    for path in staged_files {
        apply_file_checks_for_path(&mut plan, path);
        apply_cargo_checks_for_path(&mut plan, path);
    }
    plan
}

fn apply_file_checks_for_path(plan: &mut PreCommitPlan, path: &str) {
    let is_rust = path.ends_with(".rs");
    plan.check_mod_wiring |= path == "mod.rs" || path.ends_with("/mod.rs");
    plan.check_shared_palette |= PALETTE_INPUT_PATHS.contains(&path);
    plan.check_crap_baseline |= is_rust || CRAP_INPUT_PATHS.contains(&path);
    plan.check_duplication |= is_duplication_input_path(path);
    plan.check_metal_kernels |= is_rust || path.ends_with(".metal") || path.ends_with(".h");
}

fn apply_cargo_checks_for_path(plan: &mut PreCommitPlan, path: &str) {
    let is_rust = path.ends_with(".rs");
    let is_workspace_cfg = is_workspace_config_path(path);
    plan.check_function_length |= is_rust;
    plan.check_default_features |= is_workspace_cfg
        || (path.starts_with("crates/") && (is_rust || path.ends_with("/Cargo.toml")));
    plan.check_acceptance_features |= is_rust
        || is_workspace_cfg
        || path.ends_with("Cargo.toml")
        || path.starts_with("verification/acceptance/");
    plan.check_coverage_floor |= path.starts_with("crates/foundation/memory-policy/");
}

fn is_duplication_input_path(path: &str) -> bool {
    path == "duplication-baseline.json"
        || matches!(path.rsplit('.').next(), Some("rs" | "swift" | "ts" | "tsx"))
}

fn is_workspace_config_path(path: &str) -> bool {
    matches!(
        path,
        "Cargo.toml" | "Cargo.lock" | "clippy.toml" | "rust-toolchain" | "rust-toolchain.toml"
    ) || path.starts_with(".cargo/")
}

pub(super) fn run(repository_root: &Path) -> Result<(), String> {
    run_timed_check("commit-identity", repository_root, || {
        checks::commit_identity::run(&["--staged".to_owned()])
    })?;
    run_timed_check("staged-source-size", repository_root, || {
        checks::source_size::run(repository_root, &["--staged".to_owned()])
    })?;

    let staged_files = staged_paths(repository_root)?;
    let plan = plan_for_staged_paths(&staged_files);

    run_parallel_file_checks(repository_root, &plan)?;
    run_sequential_cargo_checks(repository_root, &plan)
}

fn run_parallel_file_checks(repository_root: &Path, plan: &PreCommitPlan) -> Result<(), String> {
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        if plan.check_mod_wiring {
            handles.push(scope.spawn(|| {
                run_timed_check("mod-wiring", repository_root, || {
                    checks::check_mod_wiring::run(repository_root, &[])
                })
            }));
        }
        if plan.check_shared_palette {
            handles.push(scope.spawn(|| {
                run_timed_check("shared-palette", repository_root, || {
                    run_node_shared_palette_check(repository_root)
                })
            }));
        }
        if plan.check_crap_baseline {
            handles.push(scope.spawn(|| {
                run_timed_check("crap-complexity-ratchet", repository_root, || {
                    crap_baseline::run(repository_root, &[])
                })
            }));
        }
        if plan.check_duplication {
            handles.push(scope.spawn(|| {
                run_timed_check("duplication-ratchet", repository_root, || {
                    check_duplication::run(repository_root, &["--top".to_owned(), "5".to_owned()])
                })
            }));
        }
        if plan.check_metal_kernels {
            handles.push(scope.spawn(|| {
                run_timed_check("metal-kernels", repository_root, || {
                    let arguments = if cfg!(target_os = "macos") {
                        Vec::new()
                    } else {
                        vec!["--skip-compile".to_owned()]
                    };
                    check_metal_kernels::run(repository_root, &arguments)
                })
            }));
        }
        let mut first_error = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error_message)) => {
                    if first_error.is_none() {
                        first_error = Some(error_message);
                    }
                }
                Err(_) => {
                    if first_error.is_none() {
                        first_error =
                            Some("a parallel pre-commit check thread panicked".to_owned());
                    }
                }
            }
        }
        match first_error {
            Some(error_message) => Err(error_message),
            None => Ok(()),
        }
    })
}

fn run_sequential_cargo_checks(repository_root: &Path, plan: &PreCommitPlan) -> Result<(), String> {
    if plan.check_function_length {
        run_timed_check("function-length-budget", repository_root, || {
            checks::function_length_budget::run(repository_root, &[])
        })?;
    }
    if plan.check_default_features {
        run_timed_check("model-serving-default-features", repository_root, || {
            checks::model_serving_default_features::run(repository_root, &["--staged".to_owned()])
        })?;
    }
    if plan.check_acceptance_features {
        run_timed_check("acceptance-all-features", repository_root, || {
            checks::acceptance_feature_lint::run_where_buildable(
                repository_root,
                &["--staged".to_owned()],
            )
        })?;
    }
    if plan.check_coverage_floor {
        run_timed_check("memory-policy-coverage-floor", repository_root, || {
            checks::coverage_floor::run(repository_root, &[])
        })?;
    }
    Ok(())
}

fn run_node_shared_palette_check(repository_root: &Path) -> Result<(), String> {
    let status = Command::new("node")
        .arg(repository_root.join("scripts/site/cli.mjs"))
        .arg("--repository-root")
        .arg(repository_root)
        .args(["shared-palette", "--check"])
        .status()
        .map_err(|error| format!("node could not start for shared-palette check: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err("shared-palette check failed; run `cargo xtask shared-palette` and stage the stylesheets".to_owned())
    }
}

fn run_timed_check<F>(check_name: &str, repository_root: &Path, action: F) -> Result<(), String>
where
    F: FnOnce() -> Result<(), String>,
{
    println!(
        "[pre-commit] status=start check={check_name} root={}",
        repository_root.display()
    );
    let started_at = Instant::now();
    match action() {
        Ok(()) => {
            println!(
                "[pre-commit] status=success check={check_name} elapsed_seconds={}",
                started_at.elapsed().as_secs()
            );
            Ok(())
        }
        Err(error_message) => {
            eprintln!(
                "[pre-commit] status=failed check={check_name} elapsed_seconds={}",
                started_at.elapsed().as_secs()
            );
            Err(error_message)
        }
    }
}
