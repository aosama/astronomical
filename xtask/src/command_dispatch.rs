//! Table-driven command registry and repository-root override routing for `cargo xtask`.
//!
//! Replacing chained match trampolines with a static command table keeps
//! dispatch cyclomatic complexity constant as subcommands are added and ensures
//! every repository-rooted subcommand uniformly honors `--repository-root PATH`
//! and `DISPOSABLE_REPOSITORY_ROOT_ENV`, while standalone commands never
//! require a workspace checkout.

#[cfg(test)]
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::{
    acceptance_feature_lint, app_bundle, app_store_packaging_changed, audit_test_declarations,
    bindgen_headers, bootstrap_native_dependencies, build_summary, cargo_citations,
    check_architecture, check_crates_alone, check_duplication, check_metal_kernels,
    check_mod_wiring, classify_scope, commit_identity, contract_catalog, convert_kev, convert_laya,
    coverage_floor, crap_baseline, disposable_target, fresh_mac, function_length_budget,
    github_actions_cache_prune, install_verification_tools, measure_catalog, measure_speed,
    menu_contracts, model_loading_changed, model_serving_default_features, native_fingerprint,
    notices, offline_model_tools, opencode_plugin_release, pre_push_plan, prewarm_native_build,
    release, release_speed, retired_native_scan, rust_test_selection, sccache_save, shared_palette,
    site_layout, site_link_check, skill_site, small_mac_matrix, source_size,
    test_channel_isolation, test_lanes, test_run, thin_talk_assets, tier_pyramid, usage_report,
    verify_pushed,
};

#[cfg(test)]
pub(crate) const USAGE_LEAD: &str = "usage: cargo xtask [--repository-root PATH] ";

pub(crate) const USAGE: &str = "usage: cargo xtask [--repository-root PATH] app dev | app instance status|start|stop|restart | app package --channel stable|app-store [--signing-identity NAME] | app smoke-test --app-bundle PATH [--real-model MODEL_ID] | app info-plist --channel development|stable|app-store | prewarm-native-build --profile core|core+memory-contract [--profile ...] | release <step> (see scripts/release/README.md) | provision-bindgen-headers [--verify-headers | --print-patch-list] [--cache-dir PATH] [--native-build-store-dir PATH] [--manifest FILE] [--patch-list FILE] [--profile NAME] [--target TRIPLE] | test-run --package NAME (--test TARGET | --lib | --tests) [--features FEATURES] [--release | --profile NAME] [--configuration PATH] [--filter NAME] [--exact] [--ignored] | mlx-c-coverage-inventory | disposable-target --lane NAME -- COMMAND [ARGUMENT ...] | scan-retired-native-output [--target-directory PATH] [--fail-on-found] [EXTRA_SCAN_ROOT ...] | tier-pyramid [--update-baseline] | source-size [--staged] [root] | coverage-floor [--package NAME] [--minimum-percent PERCENT] | crap-baseline [--write] [--against REF] | notices [--check] | native-fingerprint [--source-only] [--explain] [--cache-environment] [--target TARGET_TRIPLE] --profile core|core+memory-contract [root] | commit-identity --staged|--pre-push | classify-scope | check-architecture | check-duplication [--write] [--against REF] [--top N] | check-mod-wiring | check-metal-kernels [--fresh] [--skip-compile] | model-loading-changed PREVIOUS_TAG | app-store-packaging-changed PREVIOUS_TAG | pre-push-plan | verify-pushed | check-test-channel-isolation | menu-contracts | lint-acceptance-features [--staged] | function-length-budget [--workspace] | model-serving-default-features [--staged] | vendor-thin-talk-assets [--verify-only] | audit-test-declarations | prune-caches [--dry-run] [--repo owner/name] | save-sccache <primary-cache-key> | install-verification-tools [--prefix DIR] | bootstrap-native-dependencies [--cache-dir ABSOLUTE_PATH] [--verify] | convert-laya --checkpoint DIRECTORY --output DIRECTORY | convert-kev --adapter DIRECTORY --base DIRECTORY --output DIRECTORY | package-bonsai-ane --source DIRECTORY --output DIRECTORY [--model-name NAME] [--context-slots N] [--bank-slots N] [--context-tiers N1,N2,...] [--layers-per-chunk N] [--widths 128,32,1] [--lut-bits 8|6|4|3|2] [--factored-lut-scales | --no-factored-lut-scales] [--matmul-hadamard] [--verify-placement] | package-qwen-ane-drafter --source DIRECTORY --output DIRECTORY [--encoding lut4|lut6|int8|fp16] [--rows-per-table 32] [--compile-for-host] [--verify-placement] | package-qwen-ane-prefill --source DIRECTORY (--output DIRECTORY | --in-place) [--slices mixer-out|shared-expert|attn-gate|attn-in|dual-engine|all] [--encoding pre-scaled-w8a8|dyn-w8|fp16] [--tile-tokens 512] [--contraction-part-width 2048] [--compile-for-host] [--verify-placement] | package-qwen-ane-vision --source DIRECTORY --output DIRECTORY [--encoding fp16|dyn-w8|fp16-attn-dyn-w8-mlp|lut4|fp16-attn-lut4-mlp] [--buckets 256,576,1024,2304,4096] [--tiling query-tiled|adaptive|split-head|untiled] [--contraction-part-width 2048] [--compile-for-host] [--verify-placement] | coreai-ane (compile | package | inspect) --input PATH [--output PATH] [--architecture ARCH1,ARCH2] [--preferred-compute neural-engine|gpu|none] [--min-deployment-version VERSION] [--expect-frequent-reshapes] [--compute] [--storage] [--ops] [--json] | replay-expert-misses EVIDENCE_DIRECTORY | opencode-plugin-release-check [--require-on-main] TAG | site-layout [--check] | shared-palette [--check] | check-site-links | skill-site [--check] | usage-report [--repo owner/name] [--catalog PATH] | small-mac-matrix [--base-url URL] [--model ID]... [--mac-gb N]... | contract --list | contract NAME [TEST-RUN ARGUMENT ...] | measure --list | measure NAME [TEST-RUN ARGUMENT ...] | measure-speed [--base-url URL] [--temperature T] [--reference-set] [--write-ledger] [--compare-latest] [MODEL_ID...] | keep-model-cold MODEL_ID [--seconds N] | draft-vocabulary --tokenizer FILE --corpus DIRECTORY [--corpus DIRECTORY ...] [--rows N] --output FILE | release-speed-table [--previous VERSION|FILE --current VERSION|FILE] | release-speed-table --reference-set | fresh-mac start|stop|screen|click|drag|type|type-secret|key|boot-base RUN ... | check-cargo-citations | check-crates-alone | catalog-numbers HUGGINGFACE_ID --revision SHA --model-directory PATH | selected-cargo --selection all|none|PACKAGES [--package-slice K/N] ALIAS [ARGUMENT ...] | lane-cargo ALIAS [ARGUMENT ...] | ci-build-summary [--timings-dir PATH] [--archives-dir PATH]";

#[derive(Clone, Copy)]
pub(crate) enum CommandRunner {
    /// Needs a workspace root and returns `Result<(), String>`.
    RootedResult(fn(&Path, &[String]) -> Result<(), String>),
    /// Needs a workspace root and returns its own `ExitCode`.
    RootedExit(fn(&Path, &[String]) -> ExitCode),
    /// Operates purely on CLI arguments/environment without requiring a workspace checkout.
    StandaloneResult(fn(&[String]) -> Result<(), String>),
}

#[derive(Clone, Copy)]
pub(crate) struct CommandEntry {
    pub(crate) command_name: &'static str,
    pub(crate) runner: CommandRunner,
}

pub(crate) const XTASK_COMMANDS: &[CommandEntry] = &[
    CommandEntry {
        command_name: "app",
        runner: CommandRunner::RootedResult(app_bundle::run),
    },
    CommandEntry {
        command_name: "release",
        runner: CommandRunner::RootedResult(release::run),
    },
    CommandEntry {
        command_name: "provision-bindgen-headers",
        runner: CommandRunner::RootedResult(bindgen_headers::run),
    },
    CommandEntry {
        command_name: "prewarm-native-build",
        runner: CommandRunner::RootedResult(prewarm_native_build::run),
    },
    CommandEntry {
        command_name: "test-run",
        runner: CommandRunner::RootedExit(test_run::run),
    },
    CommandEntry {
        command_name: "mlx-c-coverage-inventory",
        runner: CommandRunner::RootedExit(test_run::refresh_coverage_inventory),
    },
    CommandEntry {
        command_name: "disposable-target",
        runner: CommandRunner::RootedExit(disposable_target::run),
    },
    CommandEntry {
        command_name: "scan-retired-native-output",
        runner: CommandRunner::RootedExit(retired_native_scan::run),
    },
    CommandEntry {
        command_name: "tier-pyramid",
        runner: CommandRunner::RootedResult(run_tier_pyramid),
    },
    CommandEntry {
        command_name: "source-size",
        runner: CommandRunner::RootedResult(source_size::run),
    },
    CommandEntry {
        command_name: "coverage-floor",
        runner: CommandRunner::RootedResult(coverage_floor::run),
    },
    CommandEntry {
        command_name: "crap-baseline",
        runner: CommandRunner::RootedResult(crap_baseline::run),
    },
    CommandEntry {
        command_name: "notices",
        runner: CommandRunner::RootedResult(run_notices),
    },
    CommandEntry {
        command_name: "native-fingerprint",
        runner: CommandRunner::RootedResult(native_fingerprint::run),
    },
    CommandEntry {
        command_name: "commit-identity",
        runner: CommandRunner::StandaloneResult(commit_identity::run),
    },
    CommandEntry {
        command_name: "classify-scope",
        runner: CommandRunner::RootedResult(run_classify_scope),
    },
    CommandEntry {
        command_name: "check-architecture",
        runner: CommandRunner::RootedResult(run_check_architecture),
    },
    CommandEntry {
        command_name: "check-duplication",
        runner: CommandRunner::RootedResult(check_duplication::run),
    },
    CommandEntry {
        command_name: "check-mod-wiring",
        runner: CommandRunner::RootedResult(check_mod_wiring::run),
    },
    CommandEntry {
        command_name: "check-metal-kernels",
        runner: CommandRunner::RootedResult(check_metal_kernels::run),
    },
    CommandEntry {
        command_name: "model-loading-changed",
        runner: CommandRunner::RootedResult(model_loading_changed::run),
    },
    CommandEntry {
        command_name: "app-store-packaging-changed",
        runner: CommandRunner::RootedResult(app_store_packaging_changed::run),
    },
    CommandEntry {
        command_name: "pre-push-plan",
        runner: CommandRunner::RootedResult(pre_push_plan::run),
    },
    CommandEntry {
        command_name: "verify-pushed",
        runner: CommandRunner::RootedResult(verify_pushed::run),
    },
    CommandEntry {
        command_name: "check-test-channel-isolation",
        runner: CommandRunner::RootedResult(test_channel_isolation::run),
    },
    CommandEntry {
        command_name: "menu-contracts",
        runner: CommandRunner::RootedResult(menu_contracts::run),
    },
    CommandEntry {
        command_name: "lint-acceptance-features",
        runner: CommandRunner::RootedResult(acceptance_feature_lint::run_where_buildable),
    },
    CommandEntry {
        command_name: "function-length-budget",
        runner: CommandRunner::RootedResult(function_length_budget::run),
    },
    CommandEntry {
        command_name: "model-serving-default-features",
        runner: CommandRunner::RootedResult(model_serving_default_features::run),
    },
    CommandEntry {
        command_name: "vendor-thin-talk-assets",
        runner: CommandRunner::RootedResult(thin_talk_assets::run),
    },
    CommandEntry {
        command_name: "audit-test-declarations",
        runner: CommandRunner::RootedResult(run_audit_test_declarations),
    },
    CommandEntry {
        command_name: "prune-caches",
        runner: CommandRunner::StandaloneResult(run_prune_caches),
    },
    CommandEntry {
        command_name: "save-sccache",
        runner: CommandRunner::StandaloneResult(sccache_save::run),
    },
    CommandEntry {
        command_name: "install-verification-tools",
        runner: CommandRunner::RootedResult(install_verification_tools::run),
    },
    CommandEntry {
        command_name: "bootstrap-native-dependencies",
        runner: CommandRunner::RootedResult(bootstrap_native_dependencies::run),
    },
    CommandEntry {
        command_name: "convert-laya",
        runner: CommandRunner::StandaloneResult(convert_laya::run),
    },
    CommandEntry {
        command_name: "convert-kev",
        runner: CommandRunner::StandaloneResult(convert_kev::run),
    },
    CommandEntry {
        command_name: "package-bonsai-ane",
        runner: CommandRunner::RootedExit(run_package_bonsai_ane),
    },
    CommandEntry {
        command_name: "package-qwen-ane-drafter",
        runner: CommandRunner::RootedExit(run_package_qwen_ane_drafter),
    },
    CommandEntry {
        command_name: "package-qwen-ane-prefill",
        runner: CommandRunner::RootedExit(run_package_qwen_ane_prefill),
    },
    CommandEntry {
        command_name: "package-qwen-ane-vision",
        runner: CommandRunner::RootedExit(run_package_qwen_ane_vision),
    },
    CommandEntry {
        command_name: "coreai-ane",
        runner: CommandRunner::RootedExit(run_coreai_ane),
    },
    CommandEntry {
        command_name: "replay-expert-misses",
        runner: CommandRunner::RootedExit(run_replay_expert_misses),
    },
    CommandEntry {
        command_name: "opencode-plugin-release-check",
        runner: CommandRunner::RootedResult(opencode_plugin_release::run),
    },
    CommandEntry {
        command_name: "site-layout",
        runner: CommandRunner::RootedResult(site_layout::run),
    },
    CommandEntry {
        command_name: "shared-palette",
        runner: CommandRunner::RootedResult(shared_palette::run),
    },
    CommandEntry {
        command_name: "check-site-links",
        runner: CommandRunner::RootedResult(site_link_check::run),
    },
    CommandEntry {
        command_name: "skill-site",
        runner: CommandRunner::RootedResult(skill_site::run),
    },
    CommandEntry {
        command_name: "usage-report",
        runner: CommandRunner::RootedResult(usage_report::run),
    },
    CommandEntry {
        command_name: "small-mac-matrix",
        runner: CommandRunner::RootedResult(small_mac_matrix::run),
    },
    CommandEntry {
        command_name: "contract",
        runner: CommandRunner::RootedExit(contract_catalog::run),
    },
    CommandEntry {
        command_name: "measure",
        runner: CommandRunner::RootedExit(measure_catalog::run),
    },
    CommandEntry {
        command_name: "measure-speed",
        runner: CommandRunner::RootedResult(measure_speed::run),
    },
    CommandEntry {
        command_name: "keep-model-cold",
        runner: CommandRunner::StandaloneResult(measure_speed::keep_model_cold::run),
    },
    CommandEntry {
        command_name: "draft-vocabulary",
        runner: CommandRunner::RootedExit(run_draft_vocabulary),
    },
    CommandEntry {
        command_name: "release-speed-table",
        runner: CommandRunner::RootedResult(release_speed::run),
    },
    CommandEntry {
        command_name: "fresh-mac",
        runner: CommandRunner::RootedResult(fresh_mac::run),
    },
    CommandEntry {
        command_name: "check-cargo-citations",
        runner: CommandRunner::RootedResult(cargo_citations::run),
    },
    CommandEntry {
        command_name: "check-crates-alone",
        runner: CommandRunner::RootedResult(check_crates_alone::run),
    },
    CommandEntry {
        command_name: "catalog-numbers",
        runner: CommandRunner::RootedExit(run_catalog_numbers),
    },
    CommandEntry {
        command_name: "selected-cargo",
        runner: CommandRunner::RootedResult(rust_test_selection::run_selected_cargo),
    },
    CommandEntry {
        command_name: "lane-cargo",
        runner: CommandRunner::RootedResult(test_lanes::run),
    },
    CommandEntry {
        command_name: "ci-build-summary",
        runner: CommandRunner::RootedResult(build_summary::run),
    },
];

pub(crate) fn dispatch_xtask_command<F>(
    mut arguments: Vec<String>,
    fallback_repository_root: F,
) -> ExitCode
where
    F: FnOnce() -> PathBuf,
{
    let repository_root_override = take_repository_root_override(&mut arguments);
    let Some(command_name) = arguments.first().map(String::as_str) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let Some(command_entry) = find_command_entry(command_name) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let command_arguments = &arguments[1..];
    match command_entry.runner {
        CommandRunner::StandaloneResult(run_standalone) => {
            exit_code_from_result(run_standalone(command_arguments))
        }
        CommandRunner::RootedResult(run_rooted) => {
            let repository_root = repository_root_override.unwrap_or_else(fallback_repository_root);
            exit_code_from_result(run_rooted(&repository_root, command_arguments))
        }
        CommandRunner::RootedExit(run_rooted_exit) => {
            let repository_root = repository_root_override.unwrap_or_else(fallback_repository_root);
            run_rooted_exit(&repository_root, command_arguments)
        }
    }
}

pub(crate) fn find_command_entry(command_name: &str) -> Option<&'static CommandEntry> {
    XTASK_COMMANDS
        .iter()
        .find(|command_entry| command_entry.command_name == command_name)
}

/// Extracts `--repository-root PATH` from `arguments` so subcommands never see
/// it, falling back to `DISPOSABLE_REPOSITORY_ROOT_ENV` when set.
pub(crate) fn take_repository_root_override(arguments: &mut Vec<String>) -> Option<PathBuf> {
    let environment_root = std::env::var(disposable_target::DISPOSABLE_REPOSITORY_ROOT_ENV).ok();
    take_repository_root_override_with_environment(arguments, environment_root.as_deref())
}

pub(crate) fn take_repository_root_override_with_environment(
    arguments: &mut Vec<String>,
    environment_override: Option<&str>,
) -> Option<PathBuf> {
    let root_flag_position = arguments
        .iter()
        .position(|argument| argument == "--repository-root");
    if let Some(root_position) = root_flag_position
        && let Some(root_path) = arguments.get(root_position + 1)
    {
        let repository_root = PathBuf::from(root_path);
        arguments.drain(root_position..=root_position + 1);
        return Some(repository_root);
    }
    match environment_override {
        Some(journey_root) if !journey_root.is_empty() => Some(PathBuf::from(journey_root)),
        _ => None,
    }
}

/// All command names registered in [`XTASK_COMMANDS`].
#[cfg(test)]
pub(crate) fn registered_command_names() -> BTreeSet<String> {
    XTASK_COMMANDS
        .iter()
        .map(|command_entry| command_entry.command_name.to_owned())
        .collect()
}

/// Top-level command names advertised by a `USAGE` string, splitting on `" | "`
/// outside `[...]` optional-flag brackets and `(...)` required-choice groups so
/// inline option choices like `[--verify-headers | --print-patch-list]` and
/// `(--test TARGET | --lib | --tests)` stay attached to their command.
#[cfg(test)]
pub(crate) fn usage_command_names(usage_text: &str) -> Result<BTreeSet<String>, String> {
    let Some(clauses_text) = usage_text.strip_prefix(USAGE_LEAD) else {
        return Err("usage text did not start with the standard cargo xtask lead".to_owned());
    };
    let mut command_names = BTreeSet::new();
    for synopsis_clause in split_top_level_usage_clauses(clauses_text)? {
        let Some(command_name) = synopsis_clause.split_whitespace().next() else {
            return Err("usage text contained an empty synopsis clause".to_owned());
        };
        command_names.insert(command_name.to_owned());
    }
    if command_names.is_empty() {
        return Err("usage text advertised no commands".to_owned());
    }
    Ok(command_names)
}

#[cfg(test)]
fn split_top_level_usage_clauses(clauses_text: &str) -> Result<Vec<&str>, String> {
    let mut clauses = Vec::new();
    let mut bracket_depth = 0usize;
    let mut parenthesis_depth = 0usize;
    let mut clause_start = 0usize;
    let clause_bytes = clauses_text.as_bytes();
    let mut byte_index = 0usize;
    while byte_index < clause_bytes.len() {
        match clause_bytes[byte_index] {
            b'[' => bracket_depth += 1,
            b']' => {
                bracket_depth = bracket_depth
                    .checked_sub(1)
                    .ok_or_else(|| "usage text closed an unopened `[` bracket".to_owned())?;
            }
            b'(' => parenthesis_depth += 1,
            b')' => {
                parenthesis_depth = parenthesis_depth
                    .checked_sub(1)
                    .ok_or_else(|| "usage text closed an unopened `(` group".to_owned())?;
            }
            b' ' if bracket_depth == 0
                && parenthesis_depth == 0
                && clauses_text[byte_index..].starts_with(" | ") =>
            {
                clauses.push(clauses_text[clause_start..byte_index].trim());
                byte_index += 3;
                clause_start = byte_index;
                continue;
            }
            _ => {}
        }
        byte_index += 1;
    }
    if bracket_depth != 0 || parenthesis_depth != 0 {
        return Err("usage text left an unclosed `[` or `(` group".to_owned());
    }
    clauses.push(clauses_text[clause_start..].trim());
    Ok(clauses)
}

fn exit_code_from_result(command_result: Result<(), String>) -> ExitCode {
    if let Err(failure_message) = command_result {
        eprintln!("{failure_message}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

fn run_tier_pyramid(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let should_update_baseline = arguments
        .iter()
        .any(|argument| argument == "--update-baseline");
    tier_pyramid::run(repository_root, should_update_baseline)
}

fn run_notices(repository_root: &Path, arguments: &[String]) -> Result<(), String> {
    let is_check_only = arguments.iter().any(|argument| argument == "--check");
    notices::run(repository_root, is_check_only)
}

fn run_classify_scope(repository_root: &Path, _arguments: &[String]) -> Result<(), String> {
    classify_scope::run(repository_root)
}

fn run_check_architecture(repository_root: &Path, _arguments: &[String]) -> Result<(), String> {
    check_architecture::run(repository_root)
}

fn run_audit_test_declarations(
    repository_root: &Path,
    _arguments: &[String],
) -> Result<(), String> {
    audit_test_declarations::run(repository_root)
}

fn run_prune_caches(arguments: &[String]) -> Result<(), String> {
    github_actions_cache_prune::run(arguments.iter().cloned())
}

fn run_package_bonsai_ane(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "package-bonsai-ane", arguments)
}

fn run_package_qwen_ane_drafter(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "package-qwen-ane-drafter", arguments)
}

fn run_package_qwen_ane_prefill(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "package-qwen-ane-prefill", arguments)
}

fn run_package_qwen_ane_vision(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "package-qwen-ane-vision", arguments)
}

fn run_coreai_ane(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "coreai-ane", arguments)
}

fn run_replay_expert_misses(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "replay-expert-misses", arguments)
}

fn run_draft_vocabulary(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "draft-vocabulary", arguments)
}

fn run_catalog_numbers(repository_root: &Path, arguments: &[String]) -> ExitCode {
    offline_model_tools::run(repository_root, "catalog-numbers", arguments)
}
