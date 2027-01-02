//! Thin command router delegating `cargo xtask <command>` to the modular
//! `tools/xtask-*` crates, `offline-model-tools`, and `scripts/site/cli.mjs`.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use xtask_ci::native::offline_model_tools;
use xtask_support::cli::{CommandGroup, HelpSection, format_grouped_help};
use xtask_support::repository_root::take_repository_root_override;

const DOMAIN_GROUPS: [&CommandGroup; 4] = [
    &xtask_ci::COMMAND_GROUP,
    &xtask_checks::COMMAND_GROUP,
    &xtask_app::COMMAND_GROUP,
    &xtask_bench::COMMAND_GROUP,
];

const OFFLINE_MODEL_TOOLS_COMMANDS: [&str; 11] = [
    "catalog-numbers",
    "convert-kev",
    "convert-laya",
    "coreai-ane",
    "draft-vocabulary",
    "package-bonsai-ane",
    "package-inkling-ane-vision",
    "package-qwen-ane-drafter",
    "package-qwen-ane-prefill",
    "package-qwen-ane-vision",
    "replay-expert-misses",
];

const NODE_SITE_COMMANDS: [&str; 5] = [
    "site-layout",
    "shared-palette",
    "check-site-links",
    "skill-site",
    "opencode-plugin-release-check",
];

const FORWARDED_HELP_SECTIONS: &[HelpSection] = &[
    HelpSection {
        title: "Website, Palette, Skill & Plugin Checks (scripts/site/cli.mjs)",
        entries: &[
            (
                "site-layout",
                "Sync or --check shared site header and footer",
            ),
            (
                "shared-palette",
                "Sync or --check shared CSS palette tokens",
            ),
            (
                "check-site-links",
                "Verify relative links and assets under site/",
            ),
            (
                "skill-site",
                "Publish or --check skill/astronomical under site/skill/",
            ),
            (
                "opencode-plugin-release-check",
                "Validate OpenCode plugin tag, package.json & changelog",
            ),
        ],
    },
    HelpSection {
        title: "Offline Model & ANE Packaging Tools (crates/tooling/offline-model-tools)",
        entries: &[
            (
                "catalog-numbers",
                "Compute download catalog file count and byte totals",
            ),
            (
                "convert-kev",
                "Merge Kev LoRA adapter and pointer head into servable folder",
            ),
            (
                "convert-laya",
                "Quantize PyTorch Laya checkpoint into MLX format",
            ),
            (
                "coreai-ane",
                "Compile, package, or inspect Core ML ANE artifacts",
            ),
            ("draft-vocabulary", "Rank draft vocabulary rows from corpus"),
            ("package-bonsai-ane", "Package Bonsai ANE bundle"),
            (
                "package-qwen-ane-drafter",
                "Package Qwen ANE speculative drafter",
            ),
            (
                "package-qwen-ane-prefill",
                "Package Qwen ANE prefill sidecar",
            ),
            (
                "package-inkling-ane-vision",
                "Package Inkling-2 ANE vision encoder",
            ),
            ("package-qwen-ane-vision", "Package Qwen ANE vision encoder"),
            (
                "replay-expert-misses",
                "Replay recorded decode traces against expert cache",
            ),
        ],
    },
];

/// Composes the facade's `--help` sections from each domain crate's canonical
/// `COMMAND_GROUP` plus forwarded Node.js and offline-model-tools sections so
/// help text has a single source of truth.
pub(crate) fn all_help_sections() -> Vec<HelpSection> {
    let mut sections = Vec::new();
    for group in DOMAIN_GROUPS {
        sections.extend_from_slice(group.help_sections);
    }
    sections.extend_from_slice(FORWARDED_HELP_SECTIONS);
    sections
}

pub(crate) fn usage_text() -> String {
    format_grouped_help("cargo xtask", &all_help_sections())
}

pub(crate) fn dispatch_xtask_command<F>(
    mut arguments: Vec<String>,
    fallback_repository_root: F,
) -> ExitCode
where
    F: FnOnce() -> PathBuf,
{
    let repository_root_override = take_repository_root_override(&mut arguments);
    let Some(command_name) = arguments.first().map(String::as_str) else {
        eprint!("{}", usage_text());
        return ExitCode::from(2);
    };
    if matches!(command_name, "--help" | "-h") {
        eprint!("{}", usage_text());
        return ExitCode::SUCCESS;
    }
    let command_arguments = &arguments[1..];
    let repository_root = repository_root_override.unwrap_or_else(fallback_repository_root);

    for group in DOMAIN_GROUPS {
        if let Some(exit_code) = group.dispatch(command_name, &repository_root, command_arguments) {
            return exit_code;
        }
    }
    if OFFLINE_MODEL_TOOLS_COMMANDS.contains(&command_name) {
        return offline_model_tools::run(&repository_root, command_name, command_arguments);
    }
    if NODE_SITE_COMMANDS.contains(&command_name) {
        return run_node_site_command(&repository_root, command_name, command_arguments);
    }

    eprintln!("unknown xtask command: {command_name}");
    eprint!("{}", usage_text());
    ExitCode::from(2)
}

fn run_node_site_command(
    repository_root: &Path,
    command_name: &str,
    command_arguments: &[String],
) -> ExitCode {
    let script_path = repository_root.join("scripts/site/cli.mjs");
    match Command::new("node")
        .arg(&script_path)
        .arg("--repository-root")
        .arg(repository_root)
        .arg(command_name)
        .args(command_arguments)
        .status()
    {
        Ok(status) => match status.code() {
            Some(code) => u8::try_from(code).map_or(ExitCode::FAILURE, ExitCode::from),
            None => ExitCode::FAILURE,
        },
        Err(spawn_error) => {
            eprintln!(
                "[{command_name}] failed to start node for {}: {spawn_error}",
                script_path.display()
            );
            ExitCode::FAILURE
        }
    }
}
