//! Forwards `cargo xtask model-sql` to the standalone `model-sql` workspace
//! crate (`#3451`), keeping `xtask` pure Rust and free of model-family or MLX
//! dependencies while enabling `--features direct-mlx` automatically only when
//! running GPU `explain` commands.

use std::path::Path;
use std::process::ExitCode;

use super::offline_model_tools::execute_forwarded_cargo_command;

const MODEL_SQL_PACKAGE: &str = "model-sql";

/// Builds the `cargo run` argument list for forwarding `subcommand_arguments`
/// to `model-sql`. Pure-Rust `describe` builds without MLX; `explain` enables
/// `direct-mlx` and runs in release optimization so GPU inspection is fast.
pub(crate) fn cargo_run_arguments(
    repository_root: &Path,
    subcommand_arguments: &[String],
    should_use_release_profile: bool,
) -> Vec<String> {
    let needs_direct_mlx = subcommand_arguments.first().is_some_and(|subcommand| {
        matches!(
            subcommand.as_str(),
            "explain" | "insert" | "update" | "delete" | "select" | "verify"
        )
    });
    let manifest_path = repository_root.join("Cargo.toml");
    let mut cargo_arguments = vec![
        "run".to_owned(),
        "--manifest-path".to_owned(),
        manifest_path.to_string_lossy().into_owned(),
    ];
    if should_use_release_profile || needs_direct_mlx {
        cargo_arguments.push("--release".to_owned());
    }
    cargo_arguments.extend(["-p".to_owned(), MODEL_SQL_PACKAGE.to_owned()]);
    if needs_direct_mlx {
        cargo_arguments.extend(["--features".to_owned(), "direct-mlx".to_owned()]);
    }
    cargo_arguments.push("--".to_owned());
    cargo_arguments.extend(subcommand_arguments.iter().cloned());
    cargo_arguments
}

pub(crate) fn run(repository_root: &Path, subcommand_arguments: &[String]) -> ExitCode {
    let cargo_arguments = cargo_run_arguments(
        repository_root,
        subcommand_arguments,
        !cfg!(debug_assertions),
    );
    execute_forwarded_cargo_command("model-sql", MODEL_SQL_PACKAGE, &cargo_arguments)
}
