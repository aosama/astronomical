//! Single-process parallel pre-push hook runner.

use std::io::Read;
use std::path::Path;
use std::time::Instant;

use crate::checks::pre_push_plan::{
    PrePushPathsOutcome, PrePushPlan, plan_for_changed_paths, pre_push_paths_ahead_of_origin_main,
};
use crate::checks::verify_pushed::run_with_stdin;
use crate::{check_duplication, checks, crap_baseline};
use xtask_support::process::run_git_succeeds;

pub(super) fn run(repository_root: &Path) -> Result<(), String> {
    let mut pre_push_stdin = String::new();
    std::io::stdin()
        .read_to_string(&mut pre_push_stdin)
        .map_err(|error| format!("[pre-push] status=failed reason=stdin-read error={error}"))?;

    println!(
        "[pre-push] status=start check=commit-identity root={}",
        repository_root.display()
    );
    checks::commit_identity::run_pre_push_with_stdin(&pre_push_stdin)?;
    println!("[pre-push] status=success check=commit-identity");

    let paths_outcome = pre_push_paths_ahead_of_origin_main(repository_root, &pre_push_stdin);
    let plan = match &paths_outcome {
        PrePushPathsOutcome::Unknown => PrePushPlan::run_all(),
        PrePushPathsOutcome::NoCommitsAhead => {
            PrePushPlan::skip_all("no-commits-ahead-of-origin-main")
        }
        PrePushPathsOutcome::Ahead(changed_paths) => plan_for_changed_paths(changed_paths),
    };

    run_code_shape_ratchets(repository_root, plan)?;

    if !plan.run_cargo_verify {
        println!(
            "[pre-push] status=skipped check=cargo-verify reason={}",
            plan.skip_reason
        );
        return Ok(());
    }
    if std::env::var("ASTRONOMICAL_SKIP_PRE_PUSH").as_deref() == Ok("1") {
        println!("[pre-push] status=skipped reason=ASTRONOMICAL_SKIP_PRE_PUSH=1");
        return Ok(());
    }
    println!(
        "[pre-push] status=start check=cargo-verify root={}",
        repository_root.display()
    );
    let started_at = Instant::now();
    match run_with_stdin(repository_root, &pre_push_stdin) {
        Ok(()) => {
            println!(
                "[pre-push] status=success check=cargo-verify elapsed_seconds={}",
                started_at.elapsed().as_secs()
            );
            Ok(())
        }
        Err(error_message) => {
            eprintln!(
                "[pre-push] status=failed check=cargo-verify elapsed_seconds={}",
                started_at.elapsed().as_secs()
            );
            Err(error_message)
        }
    }
}

fn run_code_shape_ratchets(repository_root: &Path, plan: PrePushPlan) -> Result<(), String> {
    if !plan.run_code_shape {
        println!(
            "[pre-push] status=skipped check=code-shape-ratchets reason={}",
            plan.skip_reason
        );
        return Ok(());
    }
    if !run_git_succeeds(
        repository_root,
        &["rev-parse", "--verify", "--quiet", "origin/main"],
    ) {
        println!(
            "[pre-push] status=skipped check=crap-complexity-against-main reason=no-origin-main"
        );
        println!("[pre-push] status=skipped check=duplication-against-main reason=no-origin-main");
        return Ok(());
    }
    std::thread::scope(|scope| {
        let crap_handle = scope.spawn(|| {
            println!("[pre-push] status=start check=crap-complexity-against-main");
            let outcome = crap_baseline::run(
                repository_root,
                &["--against".to_owned(), "origin/main".to_owned()],
            );
            if outcome.is_ok() {
                println!("[pre-push] status=success check=crap-complexity-against-main");
            }
            outcome
        });
        let dup_handle = scope.spawn(|| {
            println!("[pre-push] status=start check=duplication-against-main");
            let outcome = check_duplication::run(
                repository_root,
                &[
                    "--against".to_owned(),
                    "origin/main".to_owned(),
                    "--top".to_owned(),
                    "5".to_owned(),
                ],
            );
            if outcome.is_ok() {
                println!("[pre-push] status=success check=duplication-against-main");
            }
            outcome
        });
        let crap_result = crap_handle
            .join()
            .unwrap_or_else(|_| Err("crap-baseline thread panicked".to_owned()));
        let dup_result = dup_handle
            .join()
            .unwrap_or_else(|_| Err("check-duplication thread panicked".to_owned()));
        crap_result?;
        dup_result
    })
}
