//! macOS application bundling, local development instance management,
//! Sparkle/App Store release pipelines, Thin Talk web asset vendoring,
//! disposable Cargo targets, and Fresh Mac VM automation (`xtask-app`).

pub mod app_bundle;
pub mod disposable_target;
#[cfg(test)]
#[path = "disposable_target/disposable_target_tests.rs"]
mod disposable_target_tests;
pub mod fresh_mac;
#[path = "disposable_target/signal_edge.rs"]
pub mod process_signals;
pub mod release;
pub mod thin_talk_assets;
#[cfg(test)]
#[path = "thin_talk_assets/thin_talk_assets_tests.rs"]
mod thin_talk_assets_tests;

// Re-exports preserving concise internal module paths.
pub(crate) use xtask_ci::native::{
    bootstrap_native_dependencies, native_store_paths, prewarm_native_build,
};
pub(crate) use xtask_support::{filesystem_helpers, step_log};

#[cfg(test)]
pub(crate) use xtask_support::repository_root::resolve_repository_root as workspace_root_from_manifest_directory;

use xtask_support::cli::{CommandGroup, CommandSpec, HelpSection};

const APP_HELP_SECTIONS: &[HelpSection] = &[HelpSection {
    title: "macOS App, Release & VM Tooling (xtask-app)",
    entries: &[
        (
            "app",
            "Build, run, package, smoke-test, or inspect macOS app bundles",
        ),
        (
            "release",
            "Prepare, sign, notarize, validate, and publish releases",
        ),
        (
            "disposable-target",
            "Run Cargo inside a marker-owned disposable target",
        ),
        (
            "vendor-thin-talk-assets",
            "Vendor or verify pinned Thin Talk web assets",
        ),
        (
            "fresh-mac",
            "Drive a throwaway macOS VM for first-install QA journeys",
        ),
    ],
}];

const APP_COMMANDS: &[CommandSpec] = &[
    CommandSpec::rooted("app", app_bundle::run),
    CommandSpec::rooted("release", release::run),
    CommandSpec::rooted_exit("disposable-target", disposable_target::run),
    CommandSpec::rooted("vendor-thin-talk-assets", thin_talk_assets::run),
    CommandSpec::rooted("fresh-mac", fresh_mac::run),
];

pub const COMMAND_GROUP: CommandGroup = CommandGroup {
    binary_label: "xtask-app",
    help_sections: APP_HELP_SECTIONS,
    commands: APP_COMMANDS,
};
