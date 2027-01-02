//! Typed port of `scripts/ci/generate-rust-dependency-notices.sh`: regenerate
//! or check `third-party/RUST_DEPENDENCY_NOTICES` with the pinned cargo-about,
//! keeping the committed digest file byte-compatible so CI gates survive the
//! move unchanged.
//!
//! Contract: the generated notices text is the artifact that must stay
//! current. The digest file's `input_sha256` is only a fast-path memo of
//! which manifest bytes last produced that text; manifest edits that cannot
//! alter license output (workspace version bumps, tooling metadata blocks,
//! comments) legitimately leave the memo behind, so a check that regenerates
//! and finds the text unchanged passes regardless of memo freshness.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::tool_pins::{TOOL_PINS_MANIFEST_RELATIVE_PATH, read_tool_pin};

const NOTICES_RELATIVE_PATH: &str = "third-party/RUST_DEPENDENCY_NOTICES";
const DIGEST_RELATIVE_PATH: &str = "third-party/RUST_DEPENDENCY_NOTICES.digest";

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    lowercase_hex::encode_lowercase_hex(&hasher.finalize())
}

fn read_pinned_cargo_about_version(repository_root: &Path) -> Result<String, String> {
    match read_tool_pin(repository_root, "cargo-about") {
        Ok(pinned_version) => Ok(pinned_version),
        Err(pin_error) => Err(format!("[rust-dependency-notices] {pin_error}")),
    }
}

fn require_pinned_cargo_about(required_version: &str) -> Result<(), String> {
    let installed_version = Command::new("cargo-about")
        .arg("--version")
        .output()
        .map_err(|_| {
            format!(
                "[rust-dependency-notices] cargo-about {required_version} is required; install that exact version"
            )
        })?;
    let installed_version_text = String::from_utf8_lossy(&installed_version.stdout)
        .trim()
        .to_owned();
    if installed_version_text != format!("cargo-about {required_version}") {
        return Err(format!(
            "[rust-dependency-notices] notices generation requires cargo-about {required_version}; found {installed_version_text}"
        ));
    }
    Ok(())
}

fn is_notices_input_path(relative_path: &str) -> bool {
    const TOP_LEVEL_INPUTS: [&str; 5] = [
        "Cargo.lock",
        "Cargo.toml",
        "third-party/about.toml",
        "third-party/rust-dependency-notices.hbs",
        TOOL_PINS_MANIFEST_RELATIVE_PATH,
    ];
    if TOP_LEVEL_INPUTS.contains(&relative_path) {
        return true;
    }
    const PACKAGE_TREES: [&str; 3] = ["apps/", "crates/", "experimental/"];
    if !PACKAGE_TREES
        .iter()
        .any(|tree| relative_path.starts_with(tree))
    {
        return false;
    }
    relative_path.ends_with("/Cargo.toml")
        || ["LICENSE", "LICENSE.md", "COPYING"]
            .iter()
            .any(|license_name| relative_path.ends_with(&format!("/{license_name}")))
}

fn list_notices_input_paths(repository_root: &Path) -> Result<Vec<String>, String> {
    let listed = Command::new("git")
        .args([
            "ls-files",
            "--",
            "Cargo.lock",
            "Cargo.toml",
            "third-party/about.toml",
            "third-party/rust-dependency-notices.hbs",
            TOOL_PINS_MANIFEST_RELATIVE_PATH,
            "apps",
            "crates",
            "experimental",
        ])
        .current_dir(repository_root)
        .output()
        .map_err(|error| format!("[rust-dependency-notices] git is required to digest tracked notices inputs: {error}"))?;
    if !listed.status.success() {
        return Err("[rust-dependency-notices] git ls-files failed for notices inputs".to_owned());
    }
    Ok(String::from_utf8_lossy(&listed.stdout)
        .lines()
        .filter(|path_text| is_notices_input_path(path_text))
        .map(str::to_owned)
        .collect())
}

fn compute_notices_input_digest(repository_root: &Path) -> Result<String, String> {
    let mut digest_material = String::new();
    let mut input_paths = list_notices_input_paths(repository_root)?;
    input_paths.sort();
    input_paths.dedup();
    for relative_path in input_paths {
        let input_path = repository_root.join(&relative_path);
        let Ok(input_bytes) = fs::read(&input_path) else {
            continue;
        };
        digest_material.push_str(&format!("{}  {relative_path}\n", sha256_hex(&input_bytes)));
    }
    Ok(sha256_hex(digest_material.as_bytes()))
}

fn read_digest_field(digest_text: &str, field_name: &str) -> Option<String> {
    digest_text.lines().find_map(|line| {
        line.strip_prefix(&format!("{field_name}="))
            .map(str::to_owned)
    })
}

fn notices_digest_is_current(
    repository_root: &Path,
    expected_input_digest: &str,
) -> Result<bool, String> {
    let Some(digest_text) = fs::read_to_string(repository_root.join(DIGEST_RELATIVE_PATH)).ok()
    else {
        return Ok(false);
    };
    let Ok(notices_bytes) = fs::read(repository_root.join(NOTICES_RELATIVE_PATH)) else {
        return Ok(false);
    };
    let Some(recorded_input_digest) = read_digest_field(&digest_text, "input_sha256") else {
        return Ok(false);
    };
    let Some(recorded_notices_digest) = read_digest_field(&digest_text, "notices_sha256") else {
        return Ok(false);
    };
    Ok(recorded_input_digest == expected_input_digest
        && recorded_notices_digest == sha256_hex(&notices_bytes))
}

/// Outcome of the harvest comparison: freshly regenerated notices against the
/// committed file, plus the fast-path memo state when the text matches. The
/// text is the contract; a behind memo only means the next check pays the
/// harvest again instead of skipping it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum HarvestVerdict {
    NoticesTextStale,
    Current { memo_matches_inputs: bool },
}

pub(crate) fn harvest_verdict(
    regenerated_bytes: &[u8],
    committed_bytes: &[u8],
    memo_matches_inputs: bool,
) -> HarvestVerdict {
    if regenerated_bytes != committed_bytes {
        return HarvestVerdict::NoticesTextStale;
    }
    HarvestVerdict::Current {
        memo_matches_inputs,
    }
}

/// The stale failure: the fix to run, then the lines that moved, so a log
/// says what changed instead of only that something did.
fn stale_notices_report(regenerated_bytes: &[u8], committed_bytes: &[u8]) -> String {
    let mut stale_report = String::from(
        "[rust-dependency-notices] third-party/RUST_DEPENDENCY_NOTICES is stale; run `cargo xtask notices` and commit both regenerated files",
    );
    for line_difference in stale_notices_line_differences(
        &String::from_utf8_lossy(regenerated_bytes),
        &String::from_utf8_lossy(committed_bytes),
        MAXIMUM_REPORTED_STALE_LINES,
    ) {
        stale_report.push_str("\n[rust-dependency-notices] ");
        stale_report.push_str(&line_difference);
    }
    stale_report
}

/// Lines reported per side when the notices are stale: enough to name the
/// crates that moved, short enough that a lockfile churn stays readable.
const MAXIMUM_REPORTED_STALE_LINES: usize = 20;

/// The lines only the fresh harvest has (`+`) and only the committed file
/// has (`-`), each side capped at `maximum_lines_per_side`. "Stale" alone
/// cannot tell a real dependency change from a harvest that differs by host,
/// so the failure names what changed.
pub(crate) fn stale_notices_line_differences(
    regenerated_text: &str,
    committed_text: &str,
    maximum_lines_per_side: usize,
) -> Vec<String> {
    let mut line_differences = Vec::new();
    for regenerated_line in
        lines_missing_from(regenerated_text, committed_text, maximum_lines_per_side)
    {
        line_differences.push(format!("+ {regenerated_line}"));
    }
    for committed_line in
        lines_missing_from(committed_text, regenerated_text, maximum_lines_per_side)
    {
        line_differences.push(format!("- {committed_line}"));
    }
    line_differences
}

/// Lines of `source_text` that `other_text` lacks, in source order, counting
/// repeats so a duplicated line is reported when only one copy moved.
fn lines_missing_from<'text>(
    source_text: &'text str,
    other_text: &str,
    maximum_lines: usize,
) -> Vec<&'text str> {
    let mut remaining_other_lines: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::new();
    for other_line in other_text.lines() {
        *remaining_other_lines.entry(other_line).or_insert(0) += 1;
    }
    let mut missing_lines = Vec::new();
    for source_line in source_text.lines() {
        match remaining_other_lines.get_mut(source_line) {
            Some(remaining_count) if *remaining_count > 0 => *remaining_count -= 1,
            _ if missing_lines.len() < maximum_lines => missing_lines.push(source_line),
            _ => {}
        }
    }
    missing_lines
}

/// Reads the digest file's recorded `input_sha256` and compares it with the
/// digest of the manifests currently on disk. A missing or malformed digest
/// file also reports `false`: the harvest comparison has already proven the
/// notices text current, so the memo state only picks the log wording.
fn recorded_input_digest_matches(repository_root: &Path, expected_input_digest: &str) -> bool {
    let Some(digest_text) = fs::read_to_string(repository_root.join(DIGEST_RELATIVE_PATH)).ok()
    else {
        return false;
    };
    read_digest_field(&digest_text, "input_sha256")
        .is_some_and(|recorded_input_digest| recorded_input_digest == expected_input_digest)
}

fn write_notices_digest(
    digest_path: &Path,
    input_digest: &str,
    notices_digest: &str,
) -> Result<(), String> {
    fs::write(
        digest_path,
        format!("input_sha256={input_digest}\nnotices_sha256={notices_digest}\n"),
    )
    .map_err(|error| format!("[rust-dependency-notices] digest write failed: {error}"))
}

/// The perl one-liner from the shell script: normalize line endings, strip
/// trailing horizontal whitespace before each newline, and collapse any run
/// of trailing newlines to exactly one (absent trailing newline: unchanged).
/// Applied without changing license wording.
fn normalize_generated_notices(notices_text: &str) -> String {
    let normalized_newlines = notices_text.replace("\r\n", "\n");
    let mut without_trailing_whitespace = String::with_capacity(normalized_newlines.len());
    for line in normalized_newlines.split_inclusive('\n') {
        match line.strip_suffix('\n') {
            // The perl lookahead strips horizontal whitespace only before a
            // newline; a final line without a trailing newline is untouched.
            Some(line_body) => {
                without_trailing_whitespace.push_str(line_body.trim_end_matches([' ', '\t']));
                without_trailing_whitespace.push('\n');
            }
            None => without_trailing_whitespace.push_str(line),
        }
    }
    let body_without_trailing_newlines = without_trailing_whitespace.trim_end_matches('\n');
    let mut normalized = String::from(body_without_trailing_newlines);
    if without_trailing_whitespace.ends_with('\n') {
        normalized.push('\n');
    }
    normalized
}

/// Lists a crate once under a license when the graph holds two versions of
/// it. The template names crates without versions, so that a version bump,
/// which changes no license obligation, leaves the notices untouched and a
/// dependency pull request passes the freshness lane without a regeneration
/// commit: 24 of the 43 commits that had changed the notices by 2026-11-30
/// changed version numbers only. Without versions two versions of one crate
/// print as the same line twice, and whether the graph holds one or two would
/// again depend on bumps. Only lines of a `Used by:` list are touched, never
/// license wording.
pub(crate) fn collapse_repeated_crate_entries(notices_text: &str) -> String {
    let mut collapsed = String::with_capacity(notices_text.len());
    let mut is_inside_used_by_list = false;
    let mut previous_crate_entry: Option<&str> = None;
    for line in notices_text.split_inclusive('\n') {
        let line_body = line.trim_end_matches('\n');
        if line_body == "Used by:" {
            is_inside_used_by_list = true;
            previous_crate_entry = None;
        } else if is_inside_used_by_list && line_body.starts_with("- ") {
            if previous_crate_entry == Some(line_body) {
                continue;
            }
            previous_crate_entry = Some(line_body);
        } else {
            is_inside_used_by_list = false;
        }
        collapsed.push_str(line);
    }
    collapsed
}

fn generate_notices_file(
    repository_root: &Path,
    destination_path: &Path,
    pinned_version: &str,
) -> Result<(), String> {
    println!(
        "[rust-dependency-notices] status=generating destination={} cargo_about={pinned_version}",
        destination_path.display()
    );
    let generated = Command::new("cargo-about")
        .args([
            "generate",
            "--workspace",
            "--all-features",
            "--locked",
            "--fail",
            "--config",
        ])
        .arg(repository_root.join("third-party/about.toml"))
        .arg("--output-file")
        .arg(destination_path)
        .arg(repository_root.join("third-party/rust-dependency-notices.hbs"))
        .output()
        .map_err(|error| {
            format!("[rust-dependency-notices] cargo-about generate failed to start: {error}")
        })?;
    if !generated.status.success() {
        return Err(format!(
            "[rust-dependency-notices] cargo-about generate failed: {}",
            String::from_utf8_lossy(&generated.stderr)
        ));
    }
    let notices_text = fs::read_to_string(destination_path).map_err(|error| {
        format!("[rust-dependency-notices] generated notices unreadable: {error}")
    })?;
    let published_notices =
        collapse_repeated_crate_entries(&normalize_generated_notices(&notices_text));
    fs::write(destination_path, published_notices).map_err(|error| {
        format!("[rust-dependency-notices] generated notices unwritable: {error}")
    })?;
    Ok(())
}

pub fn run(repository_root: &Path, check_only: bool) -> Result<(), String> {
    let started_at = Instant::now();
    let pinned_version = read_pinned_cargo_about_version(repository_root)?;
    require_pinned_cargo_about(&pinned_version)?;
    let generated_notices_path = repository_root.join(NOTICES_RELATIVE_PATH);
    let digest_path = repository_root.join(DIGEST_RELATIVE_PATH);
    let input_digest = compute_notices_input_digest(repository_root)?;

    if check_only && notices_digest_is_current(repository_root, &input_digest)? {
        println!(
            "[rust-dependency-notices] status=current reason=input-digest elapsed_seconds={} cargo_about={pinned_version}",
            started_at.elapsed().as_secs()
        );
        return Ok(());
    }

    let regenerated_bytes = harvest_notices_bytes(
        repository_root,
        &generated_notices_path,
        &pinned_version,
        check_only,
    )?;

    if check_only {
        return verify_harvested_notices(
            repository_root,
            &generated_notices_path,
            &regenerated_bytes,
            &input_digest,
            &pinned_version,
            started_at,
        );
    }

    let notices_digest = sha256_hex(&regenerated_bytes);
    write_notices_digest(&digest_path, &input_digest, &notices_digest)?;
    println!(
        "[rust-dependency-notices] status=updated elapsed_seconds={} cargo_about={pinned_version}",
        started_at.elapsed().as_secs()
    );
    Ok(())
}

fn harvest_notices_bytes(
    repository_root: &Path,
    generated_notices_path: &Path,
    pinned_version: &str,
    check_only: bool,
) -> Result<Vec<u8>, String> {
    let generation_destination_path: PathBuf = if check_only {
        std::env::temp_dir().join(format!("astronomical-rust-notices-{}", std::process::id()))
    } else {
        generated_notices_path.to_path_buf()
    };
    let generation_result = generate_notices_file(
        repository_root,
        &generation_destination_path,
        pinned_version,
    );
    let regenerated_bytes = generation_result.and_then(|()| {
        fs::read(&generation_destination_path).map_err(|error| {
            format!("[rust-dependency-notices] regenerated notices unreadable: {error}")
        })
    });
    if check_only {
        let _ = fs::remove_file(&generation_destination_path);
    }
    regenerated_bytes
}

fn verify_harvested_notices(
    repository_root: &Path,
    generated_notices_path: &Path,
    regenerated_bytes: &[u8],
    input_digest: &str,
    pinned_version: &str,
    started_at: Instant,
) -> Result<(), String> {
    let committed_bytes = fs::read(generated_notices_path).map_err(|error| {
        format!("[rust-dependency-notices] committed notices unreadable: {error}")
    })?;
    let verdict = harvest_verdict(
        regenerated_bytes,
        &committed_bytes,
        recorded_input_digest_matches(repository_root, input_digest),
    );
    match verdict {
        HarvestVerdict::NoticesTextStale => {
            Err(stale_notices_report(regenerated_bytes, &committed_bytes))
        }
        HarvestVerdict::Current {
            memo_matches_inputs,
        } => {
            let digest_memo_state = if memo_matches_inputs {
                "current"
            } else {
                "behind"
            };
            println!(
                "[rust-dependency-notices] status=current reason=harvest digest_memo={digest_memo_state} elapsed_seconds={} cargo_about={pinned_version}",
                started_at.elapsed().as_secs()
            );
            Ok(())
        }
    }
}
