//! Lays out an `.app` bundle from already-built inputs.
//!
//! Assembly knows nothing about channels: the profile decides which inputs
//! exist (Sparkle or not), and this only places them. That split is what
//! lets a future `package` command reuse the exact layout the Development
//! app is tested with.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::channel_profile::{
    AGENT_EXECUTABLE_NAME, APPLICATION_EXECUTABLE_NAME, ChannelProfile, SandboxPolicy,
};
use super::tool_command::run_quiet_tool;

/// Everything copied into the bundle, resolved before anything is written so
/// a missing input fails before the old bundle is touched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BundleInputs {
    pub(crate) application_executable: PathBuf,
    pub(crate) agent_executable: PathBuf,
    pub(crate) thin_talk_resource_bundle: PathBuf,
    pub(crate) rust_executables: Vec<(&'static str, PathBuf)>,
    pub(crate) metallib: PathBuf,
    pub(crate) icon: PathBuf,
    /// Destination file name in `Contents/Resources`, then source path.
    pub(crate) notice_files: Vec<(&'static str, PathBuf)>,
    pub(crate) sparkle_framework: Option<PathBuf>,
    /// The privacy manifest both applications of a sandboxed channel carry.
    pub(crate) privacy_manifest: Option<PathBuf>,
}

/// The checked-in privacy manifest: no tracking, no collected data, and the
/// reasons for the system calls Apple asks apps to explain.
pub(crate) const PRIVACY_MANIFEST_PATH: &str = "scripts/internal/privacy/PrivacyInfo.xcprivacy";
/// The name Apple's tooling looks for in a bundle's `Contents/Resources`.
pub(crate) const PRIVACY_MANIFEST_FILE_NAME: &str = "PrivacyInfo.xcprivacy";

impl BundleInputs {
    pub(crate) fn for_repository(
        repository_root: &Path,
        channel_profile: &ChannelProfile,
        rust_executable_directory: &Path,
        metallib: PathBuf,
        icon: PathBuf,
    ) -> Self {
        let swift_build_directory = repository_root.join("apps/astronomical-menu/.build");
        let mut rust_executables = Vec::new();
        for executable_name in channel_profile.bundled_rust_executable_names() {
            rust_executables.push((
                executable_name,
                rust_executable_directory.join(executable_name),
            ));
        }
        let mut notice_files = vec![
            ("LICENSE", repository_root.join("LICENSE")),
            (
                "THIRD_PARTY_NOTICES",
                repository_root.join("third-party/THIRD_PARTY_NOTICES"),
            ),
            (
                "RUST_DEPENDENCY_NOTICES",
                repository_root.join("third-party/RUST_DEPENDENCY_NOTICES"),
            ),
        ];
        let mut sparkle_framework = None;
        if channel_profile.ships_sparkle {
            notice_files.push((
                "SPARKLE_LICENSE",
                swift_build_directory.join("checkouts/Sparkle/LICENSE"),
            ));
            sparkle_framework = Some(swift_build_directory.join("release/Sparkle.framework"));
        }
        Self {
            privacy_manifest: privacy_manifest_for(repository_root, channel_profile),
            application_executable: swift_build_directory
                .join("release")
                .join(channel_profile.application_swift_product),
            agent_executable: swift_build_directory
                .join("release")
                .join(AGENT_EXECUTABLE_NAME),
            // `.build/release` is the one path both SwiftPM build systems
            // provide: a real directory under the native system, a link to
            // `out/Products/Release` under swiftbuild. Reading the swiftbuild
            // path directly worked only where Swift defaulted to swiftbuild,
            // and failed on a runner whose Swift builds natively.
            thin_talk_resource_bundle: swift_build_directory
                .join("release/ThinTalk_ThinTalkCanvas.bundle"),
            rust_executables,
            metallib,
            icon,
            notice_files,
            sparkle_framework,
        }
    }

    /// Every input path, so one check can name all missing inputs at once.
    pub(crate) fn every_source_path(&self) -> Vec<&Path> {
        let mut source_paths: Vec<&Path> = vec![
            &self.application_executable,
            &self.agent_executable,
            &self.thin_talk_resource_bundle,
            &self.metallib,
            &self.icon,
        ];
        for (_, executable_path) in &self.rust_executables {
            source_paths.push(executable_path);
        }
        for (_, notice_path) in &self.notice_files {
            source_paths.push(notice_path);
        }
        if let Some(sparkle_framework) = &self.sparkle_framework {
            source_paths.push(sparkle_framework);
        }
        source_paths.extend(self.privacy_manifest.as_deref());
        source_paths
    }
}

/// Only a sandboxed channel's bundle carries the privacy manifest: it is part
/// of what App Store Connect reviews, and a direct build is not reviewed.
fn privacy_manifest_for(
    repository_root: &Path,
    channel_profile: &ChannelProfile,
) -> Option<PathBuf> {
    match channel_profile.sandbox_policy {
        SandboxPolicy::AppStoreSandbox => Some(repository_root.join(PRIVACY_MANIFEST_PATH)),
        SandboxPolicy::Unsandboxed => None,
    }
}

pub(crate) fn missing_inputs(bundle_inputs: &BundleInputs) -> Vec<PathBuf> {
    let mut missing_paths = Vec::new();
    for source_path in bundle_inputs.every_source_path() {
        if !source_path.exists() {
            missing_paths.push(source_path.to_path_buf());
        }
    }
    missing_paths
}

/// The two plists and the agent's place inside the bundle. The agent's path
/// comes from the channel profile, so assembly itself stays channel-blind.
pub(crate) struct BundlePlists<'plists> {
    pub(crate) application_info_plist_text: &'plists str,
    pub(crate) agent_info_plist_text: &'plists str,
    pub(crate) agent_bundle_relative_path: &'plists str,
}

pub(crate) fn assemble_bundle(
    bundle_path: &Path,
    bundle_inputs: &BundleInputs,
    bundle_plists: &BundlePlists<'_>,
) -> Result<(), String> {
    let contents_path = bundle_path.join("Contents");
    for bundle_subdirectory in ["MacOS", "Frameworks", "Resources/share/mlx"] {
        create_directory(&contents_path.join(bundle_subdirectory))?;
    }
    write_file(
        &contents_path.join("Info.plist"),
        bundle_plists.application_info_plist_text,
    )?;
    copy_file(
        &bundle_inputs.application_executable,
        &contents_path
            .join("MacOS")
            .join(APPLICATION_EXECUTABLE_NAME),
    )?;
    assemble_agent_bundle(bundle_path, bundle_inputs, bundle_plists)?;
    for (executable_name, executable_path) in &bundle_inputs.rust_executables {
        copy_file(
            executable_path,
            &contents_path.join("MacOS").join(executable_name),
        )?;
    }
    for (notice_name, notice_path) in &bundle_inputs.notice_files {
        copy_file(
            notice_path,
            &contents_path.join("Resources").join(notice_name),
        )?;
    }
    copy_file(
        &bundle_inputs.metallib,
        &contents_path.join("Resources/share/mlx/mlx.metallib"),
    )?;
    copy_file(
        &bundle_inputs.icon,
        &contents_path.join("Resources/Astronomical.icns"),
    )?;
    if let Some(privacy_manifest) = &bundle_inputs.privacy_manifest {
        copy_file(
            privacy_manifest,
            &contents_path
                .join("Resources")
                .join(PRIVACY_MANIFEST_FILE_NAME),
        )?;
    }
    copy_tree(
        &bundle_inputs.thin_talk_resource_bundle,
        &contents_path.join("Resources/ThinTalk_ThinTalkCanvas.bundle"),
    )?;
    embed_sparkle_framework(&contents_path, bundle_inputs.sparkle_framework.as_deref())
}

/// Copies Sparkle into `Contents/Frameworks` for a channel that ships it, and
/// does nothing for one that does not.
fn embed_sparkle_framework(
    contents_path: &Path,
    sparkle_framework: Option<&Path>,
) -> Result<(), String> {
    let Some(sparkle_framework) = sparkle_framework else {
        return Ok(());
    };
    copy_tree(
        sparkle_framework,
        &contents_path.join("Frameworks/Sparkle.framework"),
    )?;
    // SwiftPM links Sparkle through @loader_path; a bundle keeps
    // frameworks in Contents/Frameworks, so the standard rpath is added
    // before signing seals the executable.
    run_quiet_tool(
        Command::new("install_name_tool")
            .args(["-add_rpath", "@executable_path/../Frameworks"])
            .arg(
                contents_path
                    .join("MacOS")
                    .join(APPLICATION_EXECUTABLE_NAME),
            ),
    )
    .map(drop)
}

/// The agent is a bundle of its own so macOS can treat it as an accessory
/// application and start it at login. It carries only its executable, its
/// plist and the icon its notifications show; the engine it runs stays in the
/// main bundle's `Contents/MacOS`.
fn assemble_agent_bundle(
    bundle_path: &Path,
    bundle_inputs: &BundleInputs,
    bundle_plists: &BundlePlists<'_>,
) -> Result<(), String> {
    let agent_contents_path = bundle_path
        .join(bundle_plists.agent_bundle_relative_path)
        .join("Contents");
    for agent_subdirectory in ["MacOS", "Resources"] {
        create_directory(&agent_contents_path.join(agent_subdirectory))?;
    }
    write_file(
        &agent_contents_path.join("Info.plist"),
        bundle_plists.agent_info_plist_text,
    )?;
    copy_file(
        &bundle_inputs.agent_executable,
        &agent_contents_path
            .join("MacOS")
            .join(AGENT_EXECUTABLE_NAME),
    )?;
    copy_file(
        &bundle_inputs.icon,
        &agent_contents_path.join("Resources/Astronomical.icns"),
    )?;
    // The agent is an application of its own, so it states its own privacy
    // practices; they are the same as the main app's.
    if let Some(privacy_manifest) = &bundle_inputs.privacy_manifest {
        copy_file(
            privacy_manifest,
            &agent_contents_path
                .join("Resources")
                .join(PRIVACY_MANIFEST_FILE_NAME),
        )?;
    }
    Ok(())
}

pub(crate) use crate::filesystem_helpers::{create_directory, write_text_file as write_file};

/// Returns an error listing every missing bundle input path, or `Ok(())` when
/// every required executable, metallib, and icon is present on disk.
pub(super) fn ensure_bundle_inputs_present(bundle_inputs: &BundleInputs) -> Result<(), String> {
    let missing_paths = missing_inputs(bundle_inputs);
    if !missing_paths.is_empty() {
        let mut missing_lines = String::new();
        for missing_path in missing_paths {
            missing_lines.push_str(&format!("\n  {}", missing_path.display()));
        }
        return Err(format!("bundle inputs are missing:{missing_lines}"));
    }
    Ok(())
}

/// `fs::copy` keeps the executable permission bits, so no `chmod` follows.
pub(crate) fn copy_file(source_path: &Path, destination_path: &Path) -> Result<(), String> {
    match std::fs::copy(source_path, destination_path) {
        Ok(_) => Ok(()),
        Err(copy_error) => Err(format!(
            "could not copy {} to {}: {copy_error}",
            source_path.display(),
            destination_path.display()
        )),
    }
}

/// `ditto` keeps the symlinks a framework's `Versions/Current` layout relies
/// on; a plain recursive copy would duplicate them and break the signature.
pub(crate) fn copy_tree(source_path: &Path, destination_path: &Path) -> Result<(), String> {
    run_quiet_tool(Command::new("ditto").arg(source_path).arg(destination_path)).map(drop)
}
