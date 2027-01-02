//! Offline developer tools for model onboarding, ANE bundle packaging,
//! draft-vocabulary corpus ranking, and `astro_expert_cache` miss replay.
//!
//! Kept outside `xtask` (issue #3198) so `xtask` and CI's `provision-xtask`
//! `github_actions_cache` entry stay free of model-engine, hardware, and
//! tokenizer dependencies while `cargo xtask <command>` continues to forward
//! these subcommands seamlessly.

pub mod catalog_numbers;
mod catalog_numbers_artifact;
pub mod convert_kev;
pub mod convert_laya;
pub mod coreai_ane;
pub mod draft_vocabulary;
mod model_files;
pub mod package_bonsai_ane;
pub mod package_inkling_ane_vision;
pub mod package_qwen_ane_drafter;
pub mod package_qwen_ane_prefill;
pub mod package_qwen_ane_vision;
mod qwen_ane_packaging_common;
pub mod replay_expert_misses;

use std::path::{Path, PathBuf};

const USAGE: &str = "usage: offline-model-tools [--repository-root PATH] <catalog-numbers|convert-kev|convert-laya|coreai-ane|draft-vocabulary|package-bonsai-ane|package-inkling-ane-vision|package-qwen-ane-drafter|package-qwen-ane-prefill|package-qwen-ane-vision|replay-expert-misses> [ARGUMENT ...]";

/// Dispatches an offline model-tool subcommand, honoring an optional leading
/// `--repository-root PATH` override from `xtask`.
pub fn dispatch_subcommand(raw_arguments: &[String]) -> Result<(), String> {
    let (repository_root_override, subcommand_arguments) =
        split_repository_root_override(raw_arguments)?;
    let Some((subcommand_name, remaining_arguments)) = subcommand_arguments.split_first() else {
        return Err(USAGE.to_owned());
    };
    match subcommand_name.as_str() {
        "catalog-numbers" => {
            let repository_root = repository_root_override.unwrap_or_else(default_repository_root);
            catalog_numbers::run(&repository_root, remaining_arguments)
        }
        "convert-kev" => convert_kev::run(remaining_arguments),
        "convert-laya" => convert_laya::run(remaining_arguments),
        "coreai-ane" => coreai_ane::run(remaining_arguments),
        "draft-vocabulary" => draft_vocabulary::run(remaining_arguments),
        "package-bonsai-ane" => package_bonsai_ane::run(remaining_arguments),
        "package-inkling-ane-vision" => package_inkling_ane_vision::run(remaining_arguments),
        "package-qwen-ane-drafter" => package_qwen_ane_drafter::run(remaining_arguments),
        "package-qwen-ane-prefill" => package_qwen_ane_prefill::run(remaining_arguments),
        "package-qwen-ane-vision" => package_qwen_ane_vision::run(remaining_arguments),
        "replay-expert-misses" => replay_expert_misses::run(remaining_arguments),
        unknown_subcommand => Err(format!(
            "unknown offline-model-tools subcommand `{unknown_subcommand}`\n{USAGE}"
        )),
    }
}

fn split_repository_root_override(
    raw_arguments: &[String],
) -> Result<(Option<PathBuf>, &[String]), String> {
    if raw_arguments.first().map(String::as_str) == Some("--repository-root") {
        let Some(repository_root_argument) = raw_arguments.get(1) else {
            return Err("missing value after --repository-root".to_owned());
        };
        return Ok((
            Some(PathBuf::from(repository_root_argument)),
            &raw_arguments[2..],
        ));
    }
    Ok((None, raw_arguments))
}

fn default_repository_root() -> PathBuf {
    if let Ok(manifest_directory) = std::env::var("CARGO_MANIFEST_DIR")
        && let Ok(workspace_root) = Path::new(&manifest_directory)
            .join("../../..")
            .canonicalize()
    {
        return workspace_root;
    }
    std::env::current_dir()
        .ok()
        .and_then(|start_directory| {
            start_directory
                .ancestors()
                .find(|candidate| is_workspace_manifest(&candidate.join("Cargo.toml")))
                .map(Path::to_path_buf)
        })
        .expect("no workspace root found above the working directory")
}

fn is_workspace_manifest(manifest_path: &Path) -> bool {
    std::fs::read_to_string(manifest_path)
        .is_ok_and(|contents| contents.lines().any(|line| line.trim() == "[workspace]"))
}

#[cfg(test)]
mod dispatch_tests {
    use super::{dispatch_subcommand, split_repository_root_override};
    use std::path::PathBuf;

    #[test]
    fn should_extract_leading_repository_root_override_before_subcommand() {
        let arguments = vec![
            "--repository-root".to_owned(),
            "/workspace/checkout".to_owned(),
            "catalog-numbers".to_owned(),
            "org/model".to_owned(),
        ];
        let (root_override, remaining) =
            split_repository_root_override(&arguments).expect("valid override should parse");
        assert_eq!(root_override, Some(PathBuf::from("/workspace/checkout")));
        assert_eq!(remaining, &arguments[2..]);
    }

    #[test]
    fn should_leave_arguments_untouched_without_repository_root_override() {
        let arguments = vec!["replay-expert-misses".to_owned(), "./evidence".to_owned()];
        let (root_override, remaining) =
            split_repository_root_override(&arguments).expect("plain subcommand should parse");
        assert_eq!(root_override, None);
        assert_eq!(remaining, arguments.as_slice());
    }

    #[test]
    fn should_refuse_missing_repository_root_value_or_unknown_subcommand() {
        let missing_root = vec!["--repository-root".to_owned()];
        assert!(split_repository_root_override(&missing_root).is_err());

        let empty_arguments: Vec<String> = Vec::new();
        assert!(dispatch_subcommand(&empty_arguments).is_err());

        let unknown = vec!["not-a-tool".to_owned()];
        assert!(dispatch_subcommand(&unknown).is_err());

        let root_only = vec!["--repository-root".to_owned(), "/workspace".to_owned()];
        assert!(dispatch_subcommand(&root_only).is_err());
    }

    #[test]
    fn should_not_strip_repository_root_after_subcommand_and_should_dispatch_known_tool() {
        let trailing_root = vec![
            "replay-expert-misses".to_owned(),
            "--repository-root".to_owned(),
            "/ignored".to_owned(),
        ];
        let (root_override, remaining) = split_repository_root_override(&trailing_root).unwrap();
        assert_eq!(root_override, None);
        assert_eq!(remaining, trailing_root.as_slice());

        let usage_error = dispatch_subcommand(&["replay-expert-misses".to_owned()]).unwrap_err();
        assert!(usage_error.contains("usage: cargo xtask replay-expert-misses"));
    }
}
