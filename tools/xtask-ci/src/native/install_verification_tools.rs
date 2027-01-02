//! `cargo xtask install-verification-tools` — installs the pinned cargo-about
//! and sccache prebuilt archives from GitHub Releases. Hosted CI once spent
//! minutes compiling cargo-about from crates.io and brewing sccache; both
//! publishers already ship SHA-256-verified binaries. The versions come from
//! the tool-pin manifest through `tool_pins`. The pure policy (host mapping,
//! archive naming, sidecar digest parsing, download retry arguments) is
//! unit-tested beside this source; `curl` and the platform `tar` stay thin
//! edges (issue #1250).

use std::path::{Path, PathBuf};
use std::process::Command;

use native_build::identity::digest_bytes;

use crate::tool_pins::read_tool_pin;

const CARGO_ABOUT_RELEASE_URL_ROOT: &str =
    "https://github.com/EmbarkStudios/cargo-about/releases/download";
const SCCACHE_RELEASE_URL_ROOT: &str = "https://github.com/mozilla/sccache/releases/download";

/// The drift-failure contract: the installed binary must report the pinned
/// version, and this message names the requirement (pinned by the dependency
/// notices contract).
const DRIFT_ERROR_TEMPLATE: &str = "installed {tool} is {installed}; Astronomical requires cargo-about and sccache at the pinned versions ({expected})";

/// Maps the running kernel and machine onto the prebuilt archive target
/// triple. No mapping means no prebuilt archive exists and the caller must
/// fail loudly instead of compiling or brewing.
pub fn host_rust_target(kernel: &str, machine: &str) -> Result<&'static str, String> {
    match (kernel, machine) {
        ("Darwin", "arm64") => Ok("aarch64-apple-darwin"),
        ("Darwin", "x86_64") => Ok("x86_64-apple-darwin"),
        ("Linux", "aarch64" | "arm64") => Ok("aarch64-unknown-linux-musl"),
        ("Linux", "x86_64") => Ok("x86_64-unknown-linux-musl"),
        (kernel, machine) => Err(format!(
            "no prebuilt verification-tool archive mapping for {kernel} {machine}"
        )),
    }
}

pub fn cargo_about_archive_name(version: &str, target: &str) -> String {
    format!("cargo-about-{version}-{target}.tar.gz")
}

pub fn sccache_archive_name(version: &str, target: &str) -> String {
    format!("sccache-v{version}-{target}.tar.gz")
}

pub fn cargo_about_release_url(version: &str, archive_name: &str) -> String {
    format!("{CARGO_ABOUT_RELEASE_URL_ROOT}/{version}/{archive_name}")
}

pub fn sccache_release_url(version: &str, archive_name: &str) -> String {
    format!("{SCCACHE_RELEASE_URL_ROOT}/v{version}/{archive_name}")
}

pub fn expected_version_line(tool_name: &str, version: &str) -> String {
    format!("{tool_name} {version}")
}

/// The published sidecar carries `<64-hex digest>  <file name>`; any digest
/// hex token wins because publishers disagree about trailing fields.
pub fn published_digest_from_sidecar(sidecar_text: &str) -> Result<String, String> {
    for token in sidecar_text.split_whitespace() {
        let is_sixty_four_hex =
            token.len() == 64 && token.bytes().all(|byte: u8| byte.is_ascii_hexdigit());
        if is_sixty_four_hex {
            return Ok(token.to_lowercase());
        }
    }
    Err("published SHA-256 sidecar is missing a digest".to_owned())
}

fn actual_archive_digest(archive_path: &Path) -> Result<String, String> {
    let archive_bytes =
        std::fs::read(archive_path).map_err(|error| format!("archive is unreadable: {error}"))?;
    Ok(digest_bytes(&archive_bytes))
}

struct ToolPlan {
    tool_name: &'static str,
    version: String,
    archive_name: String,
    archive_url: String,
    digest_url: String,
}

fn uname_value(uname_argument: &str) -> Result<String, String> {
    Command::new("uname")
        .arg(uname_argument)
        .output()
        .map(|uname_output| {
            String::from_utf8_lossy(&uname_output.stdout)
                .trim()
                .to_owned()
        })
        .map_err(|error| format!("uname failed: {error}"))
}

fn tool_plans(repository_root: &Path) -> Result<[ToolPlan; 2], String> {
    let cargo_about_version = read_tool_pin(repository_root, "cargo-about")?;
    let sccache_version = read_tool_pin(repository_root, "sccache")?;
    let kernel = uname_value("-s")?;
    let machine = uname_value("-m")?;
    let target = host_rust_target(&kernel, &machine)?;
    let cargo_about_archive = cargo_about_archive_name(&cargo_about_version, target);
    let sccache_archive = sccache_archive_name(&sccache_version, target);
    Ok([
        ToolPlan {
            tool_name: "cargo-about",
            version: cargo_about_version.clone(),
            archive_name: cargo_about_archive.clone(),
            archive_url: cargo_about_release_url(&cargo_about_version, &cargo_about_archive),
            digest_url: format!(
                "{}.sha256",
                cargo_about_release_url(&cargo_about_version, &cargo_about_archive)
            ),
        },
        ToolPlan {
            tool_name: "sccache",
            version: sccache_version.clone(),
            archive_name: sccache_archive.clone(),
            archive_url: sccache_release_url(&sccache_version, &sccache_archive),
            digest_url: format!(
                "{}.sha256",
                sccache_release_url(&sccache_version, &sccache_archive)
            ),
        },
    ])
}

fn tool_reports_expected_version(executable_path: &Path, expected_line: &str) -> bool {
    let version_output = Command::new(executable_path)
        .arg("--version")
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned());
    version_output
        .map(|version_line| version_line == expected_line)
        .unwrap_or(false)
}

/// The download retry window must outlast a GitHub release-edge outage: a
/// fixed one-second delay with three retries gave up after about three
/// seconds and failed whole CI runs on a 504 (issue #1986). Leaving out
/// `--retry-delay` gives curl's exponential backoff (1, 2, 4, 8, 16, 32 s,
/// 63 s across six retries); `--retry-all-errors` also retries a 504 that
/// arrives as a receive error (curl exit 56), which plain `--retry` does
/// not. The cost is that a truly missing archive (404) is retried too:
/// `--retry-max-time` stops starting new attempts after 120 s, and the
/// per-attempt `--connect-timeout`/`--max-time` keep one stalled transfer
/// from outliving that window, so even the worst case fails in about four
/// minutes, inside the CI step timeout.
pub fn curl_download_arguments() -> [&'static str; 14] {
    [
        "--fail",
        "--location",
        "--proto",
        "=https",
        "--tlsv1.2",
        "--retry",
        "6",
        "--retry-all-errors",
        "--retry-max-time",
        "120",
        "--connect-timeout",
        "15",
        "--max-time",
        "120",
    ]
}

fn download_with_curl(download_destination: &Path, download_url: &str) -> Result<(), String> {
    let curl_status = Command::new("curl")
        .args(curl_download_arguments())
        .arg("--output")
        .arg(download_destination)
        .arg(download_url)
        .status()
        .map_err(|error| format!("curl failed to start: {error}"))?;
    if curl_status.success() {
        Ok(())
    } else {
        Err(format!("failed to download {download_url}"))
    }
}

/// Extracts the single named binary from a one-directory tarball
/// (`tool-dir/tool` or a bare `tool` at the root).
fn extract_named_binary(
    archive_path: &Path,
    binary_name: &str,
    destination_path: &Path,
    scratch_directory: &Path,
) -> Result<(), String> {
    let extraction_directory = scratch_directory.join(format!("extract-{binary_name}"));
    let _ = std::fs::remove_dir_all(&extraction_directory);
    std::fs::create_dir_all(&extraction_directory)
        .map_err(|error| format!("extraction directory failed: {error}"))?;
    // The platform tar by absolute path: this runs on the macOS and ubuntu
    // hosted runners and developer machines, where /usr/bin/tar exists on
    // both; keeping tar external avoids two new crate dependencies.
    let tar_status = Command::new("/usr/bin/tar")
        .args(["-xzf"])
        .arg(archive_path)
        .arg("-C")
        .arg(&extraction_directory)
        .status()
        .map_err(|error| format!("tar failed to start: {error}"))?;
    if !tar_status.success() {
        return Err(format!("tar extraction failed for {binary_name}"));
    }
    let mut matching_binaries: Vec<PathBuf> = ["", "*/"]
        .iter()
        .filter_map(|layout_prefix| {
            let candidate_pattern = format!("{layout_prefix}{binary_name}");
            let candidate_path = extraction_directory.join(&candidate_pattern);
            candidate_path.is_file().then_some(candidate_path)
        })
        .collect();
    if let Ok(read_matches) = std::fs::read_dir(&extraction_directory) {
        for entry in read_matches.flatten() {
            let candidate_path = entry.path().join(binary_name);
            if candidate_path.is_file() {
                matching_binaries.push(candidate_path);
            }
        }
    }
    matching_binaries.dedup();
    if matching_binaries.len() != 1 {
        return Err(format!(
            "archive for {binary_name} did not contain exactly one {binary_name} binary"
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(
            &matching_binaries[0],
            std::fs::Permissions::from_mode(0o755),
        )
        .map_err(|error| format!("chmod failed: {error}"))?;
    }
    move_into_place(&matching_binaries[0], destination_path)
}

/// Moves the extracted binary into the prefix. A rename is atomic, but the
/// scratch directory lives under the system temporary folder, which on many
/// Linux systems is a separate filesystem (tmpfs) from the prefix, where a
/// rename fails with "Invalid cross-device link". The binary is then copied
/// into the prefix's own folder and renamed over the destination from there.
pub(crate) fn move_into_place(source_path: &Path, destination_path: &Path) -> Result<(), String> {
    match std::fs::rename(source_path, destination_path) {
        Ok(()) => Ok(()),
        Err(rename_error) if rename_crosses_filesystems(&rename_error) => {
            copy_beside_then_rename(source_path, destination_path)
        }
        Err(rename_error) => Err(format!("move into place failed: {rename_error}")),
    }
}

/// Whether a failed rename failed only because source and destination are on
/// different filesystems, which a copy can still bridge.
pub(crate) fn rename_crosses_filesystems(rename_error: &std::io::Error) -> bool {
    rename_error.kind() == std::io::ErrorKind::CrossesDevices
}

/// Copies to a staging name in the destination's folder, then renames it over
/// the destination. That last rename stays on one filesystem, so it is atomic:
/// a running copy of the old binary keeps working, and an interrupted copy
/// never leaves a truncated binary at the install path.
pub(crate) fn copy_beside_then_rename(
    source_path: &Path,
    destination_path: &Path,
) -> Result<(), String> {
    let mut staged_file_name = destination_path
        .file_name()
        .ok_or_else(|| {
            format!(
                "move into place failed: {} has no file name",
                destination_path.display()
            )
        })?
        .to_os_string();
    staged_file_name.push(".staged");
    let staged_path = destination_path.with_file_name(staged_file_name);
    std::fs::copy(source_path, &staged_path)
        .map_err(|error| format!("move into place failed: {error}"))?;
    if let Err(rename_error) = std::fs::rename(&staged_path, destination_path) {
        let _ = std::fs::remove_file(&staged_path);
        return Err(format!("move into place failed: {rename_error}"));
    }
    std::fs::remove_file(source_path)
        .map_err(|error| format!("removing the extracted copy failed: {error}"))
}

fn install_pinned_binary(
    plan: &ToolPlan,
    install_prefix: &Path,
    scratch_directory: &Path,
) -> Result<(), String> {
    let expected_line = expected_version_line(plan.tool_name, &plan.version);
    let installed_binary_path = install_prefix.join(plan.tool_name);
    if tool_reports_expected_version(&installed_binary_path, &expected_line) {
        eprintln!(
            "[verification-tools] status=already-installed tool={}",
            plan.tool_name
        );
        return Ok(());
    }
    eprintln!(
        "[verification-tools] status=start tool={} phase=download",
        plan.tool_name
    );
    let archive_path = scratch_directory.join(&plan.archive_name);
    let sidecar_path = scratch_directory.join(format!("{}.sha256", plan.archive_name));
    download_with_curl(&archive_path, &plan.archive_url)?;
    download_with_curl(&sidecar_path, &plan.digest_url)?;
    eprintln!(
        "[verification-tools] status=success tool={} phase=download",
        plan.tool_name
    );
    eprintln!(
        "[verification-tools] status=start tool={} phase=verify-digest",
        plan.tool_name
    );
    let published_digest = published_digest_from_sidecar(
        &std::fs::read_to_string(&sidecar_path)
            .map_err(|error| format!("sidecar unreadable: {error}"))?,
    )?;
    let actual_digest = actual_archive_digest(&archive_path)?;
    if actual_digest != published_digest {
        return Err(format!("SHA-256 mismatch for {}", plan.tool_name));
    }
    eprintln!(
        "[verification-tools] status=success tool={} phase=verify-digest",
        plan.tool_name
    );
    eprintln!(
        "[verification-tools] status=start tool={} phase=install",
        plan.tool_name
    );
    extract_named_binary(
        &archive_path,
        plan.tool_name,
        &installed_binary_path,
        scratch_directory,
    )?;
    if !tool_reports_expected_version(&installed_binary_path, &expected_line) {
        let installed_line = Command::new(&installed_binary_path)
            .arg("--version")
            .output()
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
            .unwrap_or_else(|_| "unreadable".to_owned());
        return Err(DRIFT_ERROR_TEMPLATE
            .replace("{tool}", plan.tool_name)
            .replace("{installed}", &installed_line)
            .replace("{expected}", &expected_line));
    }
    eprintln!(
        "[verification-tools] status=success tool={} phase=install",
        plan.tool_name
    );
    Ok(())
}

enum InstallerArguments {
    Help,
    Install { explicit_prefix: Option<PathBuf> },
}

fn parse_installer_arguments(arguments: &[String]) -> Result<InstallerArguments, String> {
    let mut argument_iterator = arguments.iter();
    let mut explicit_prefix: Option<PathBuf> = None;
    while let Some(argument) = argument_iterator.next() {
        match argument.as_str() {
            "--prefix" => {
                let prefix_value = argument_iterator
                    .next()
                    .ok_or_else(|| "--prefix requires a directory".to_owned())?;
                explicit_prefix = Some(PathBuf::from(prefix_value));
            }
            "--help" | "-h" => return Ok(InstallerArguments::Help),
            unrecognized_argument => {
                return Err(format!("unrecognized argument: {unrecognized_argument}"));
            }
        }
    }
    Ok(InstallerArguments::Install { explicit_prefix })
}

fn resolve_install_prefix(explicit_prefix: Option<PathBuf>) -> PathBuf {
    if let Some(prefix_directory) = explicit_prefix {
        return prefix_directory;
    }
    if let Some(cargo_home) = std::env::var_os("CARGO_HOME") {
        return PathBuf::from(cargo_home).join("bin");
    }
    let home_directory = std::env::var_os("HOME").expect("HOME selects the cargo bin directory");
    PathBuf::from(home_directory).join(".cargo/bin")
}

fn append_prefix_to_github_path(install_prefix: &Path) {
    if let Ok(github_path) = std::env::var("GITHUB_PATH") {
        use std::io::Write;
        if let Ok(mut github_path_file) =
            std::fs::OpenOptions::new().append(true).open(&github_path)
        {
            let _ = writeln!(github_path_file, "{}", install_prefix.display());
        }
    }
}

pub fn run(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let started_at = std::time::Instant::now();
    let explicit_prefix = match parse_installer_arguments(arguments)? {
        InstallerArguments::Help => {
            eprintln!("usage: cargo xtask install-verification-tools [--prefix DIR]");
            return Ok(());
        }
        InstallerArguments::Install { explicit_prefix } => explicit_prefix,
    };
    eprintln!("[verification-tools] status=start");
    let install_prefix = resolve_install_prefix(explicit_prefix);
    std::fs::create_dir_all(&install_prefix)
        .map_err(|create_error| format!("install prefix failed: {create_error}"))?;
    let scratch_directory = tempfile_directory()?;
    for tool_plan in tool_plans(repository_root)? {
        install_pinned_binary(&tool_plan, &install_prefix, &scratch_directory)?;
    }
    append_prefix_to_github_path(&install_prefix);
    let _ = std::fs::remove_dir_all(&scratch_directory);
    eprintln!(
        "[verification-tools] status=success elapsed_seconds={} prefix={}",
        started_at.elapsed().as_secs(),
        install_prefix.display()
    );
    Ok(())
}

fn tempfile_directory() -> Result<PathBuf, String> {
    let base_directory = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    for attempt in 0..1000 {
        let candidate = base_directory.join(format!(
            "astronomical-verification-tools-{}-{attempt}",
            std::process::id()
        ));
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("scratch directory failed: {error}")),
        }
    }
    Err("scratch directory failed: exhausted attempts".to_owned())
}
