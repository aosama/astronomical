//! Typed command-line parsing and `xcrun coreai-build` argv builder for
//! `cargo xtask coreai-ane` (issue #3544).

use std::path::PathBuf;

pub const COREAI_ANE_USAGE: &str = "usage: cargo xtask coreai-ane (compile | package | inspect) --input PATH [--output PATH] [--architecture ARCH1,ARCH2] [--preferred-compute neural-engine|gpu|none] [--min-deployment-version VERSION] [--expect-frequent-reshapes] [--compute] [--storage] [--ops] [--json]";

/// Preferred compute unit passed to `xcrun coreai-build compile --preferred-compute`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreAiPreferredCompute {
    NeuralEngine,
    Gpu,
    None,
}

impl CoreAiPreferredCompute {
    #[must_use]
    pub const fn as_cli_value(self) -> &'static str {
        match self {
            Self::NeuralEngine => "neural-engine",
            Self::Gpu => "gpu",
            Self::None => "none",
        }
    }

    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "neural-engine" => Ok(Self::NeuralEngine),
            "gpu" => Ok(Self::Gpu),
            "none" => Ok(Self::None),
            other => Err(format!(
                "--preferred-compute must be neural-engine, gpu, or none (got `{other}`)\n{COREAI_ANE_USAGE}"
            )),
        }
    }
}

/// Typed `cargo xtask coreai-ane` action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreAiAneCommand {
    Compile {
        input_path: PathBuf,
        output_path: PathBuf,
        architectures: Vec<String>,
        preferred_compute: CoreAiPreferredCompute,
        min_deployment_version: Option<String>,
        expect_frequent_reshapes: bool,
    },
    Package {
        input_path: PathBuf,
        output_path: PathBuf,
        min_deployment_version: Option<String>,
    },
    Inspect {
        input_path: PathBuf,
        include_compute: bool,
        include_storage: bool,
        include_ops: bool,
        output_json: bool,
    },
}

impl CoreAiAneCommand {
    pub fn parse(arguments: &[String]) -> Result<Self, String> {
        let Some((verb, rest)) = arguments.split_first() else {
            return Err(COREAI_ANE_USAGE.to_owned());
        };
        match verb.as_str() {
            "compile" => parse_compile_arguments(rest),
            "package" => parse_package_arguments(rest),
            "inspect" => parse_inspect_arguments(rest),
            unknown => Err(format!(
                "unknown coreai-ane subcommand `{unknown}`\n{COREAI_ANE_USAGE}"
            )),
        }
    }

    /// Builds the exact arguments passed to `xcrun` (`["coreai-build", ...]`).
    #[must_use]
    pub fn to_xcrun_arguments(&self) -> Vec<String> {
        match self {
            Self::Compile {
                input_path,
                output_path,
                architectures,
                preferred_compute,
                min_deployment_version,
                expect_frequent_reshapes,
            } => build_compile_xcrun_args(
                input_path,
                output_path,
                architectures,
                *preferred_compute,
                min_deployment_version.as_deref(),
                *expect_frequent_reshapes,
            ),
            Self::Package {
                input_path,
                output_path,
                min_deployment_version,
            } => {
                build_package_xcrun_args(input_path, output_path, min_deployment_version.as_deref())
            }
            Self::Inspect {
                input_path,
                include_compute,
                include_storage,
                include_ops,
                output_json,
            } => build_inspect_xcrun_args(
                input_path,
                *include_compute,
                *include_storage,
                *include_ops,
                *output_json,
            ),
        }
    }
}

#[derive(Default)]
struct CompileArgumentsDraft {
    input_path: Option<PathBuf>,
    output_path: Option<PathBuf>,
    architectures: Vec<String>,
    preferred_compute: Option<CoreAiPreferredCompute>,
    min_deployment_version: Option<String>,
    expect_frequent_reshapes: bool,
}

fn parse_compile_arguments(arguments: &[String]) -> Result<CoreAiAneCommand, String> {
    let mut draft = CompileArgumentsDraft::default();
    let mut cursor = 0_usize;
    while cursor < arguments.len() {
        apply_compile_flag(&mut draft, arguments, &mut cursor)?;
        cursor += 1;
    }

    let input_path = draft
        .input_path
        .ok_or_else(|| format!("--input is required\n{COREAI_ANE_USAGE}"))?;
    let output_path = draft
        .output_path
        .ok_or_else(|| format!("--output is required\n{COREAI_ANE_USAGE}"))?;
    Ok(CoreAiAneCommand::Compile {
        input_path,
        output_path,
        architectures: draft.architectures,
        preferred_compute: draft
            .preferred_compute
            .unwrap_or(CoreAiPreferredCompute::NeuralEngine),
        min_deployment_version: draft.min_deployment_version,
        expect_frequent_reshapes: draft.expect_frequent_reshapes,
    })
}

fn apply_compile_flag(
    draft: &mut CompileArgumentsDraft,
    arguments: &[String],
    cursor: &mut usize,
) -> Result<(), String> {
    match arguments[*cursor].as_str() {
        "--input" => {
            draft.input_path = Some(PathBuf::from(next_value(arguments, cursor, "--input")?));
        }
        "--output" => {
            draft.output_path = Some(PathBuf::from(next_value(arguments, cursor, "--output")?));
        }
        "--architecture" => {
            let raw = next_value(arguments, cursor, "--architecture")?;
            draft.architectures.extend(parse_architecture_csv(&raw)?);
        }
        "--preferred-compute" => {
            let raw = next_value(arguments, cursor, "--preferred-compute")?;
            draft.preferred_compute = Some(CoreAiPreferredCompute::parse(&raw)?);
        }
        "--min-deployment-version" => {
            draft.min_deployment_version =
                Some(next_value(arguments, cursor, "--min-deployment-version")?);
        }
        "--expect-frequent-reshapes" => draft.expect_frequent_reshapes = true,
        other => {
            return Err(format!(
                "unknown coreai-ane compile flag `{other}`\n{COREAI_ANE_USAGE}"
            ));
        }
    }
    Ok(())
}

fn parse_package_arguments(arguments: &[String]) -> Result<CoreAiAneCommand, String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut min_deployment_version: Option<String> = None;

    let mut cursor = 0_usize;
    while cursor < arguments.len() {
        match arguments[cursor].as_str() {
            "--input" => {
                input_path = Some(PathBuf::from(next_value(
                    arguments,
                    &mut cursor,
                    "--input",
                )?))
            }
            "--output" => {
                output_path = Some(PathBuf::from(next_value(
                    arguments,
                    &mut cursor,
                    "--output",
                )?))
            }
            "--min-deployment-version" => {
                min_deployment_version = Some(next_value(
                    arguments,
                    &mut cursor,
                    "--min-deployment-version",
                )?);
            }
            other => {
                return Err(format!(
                    "unknown coreai-ane package flag `{other}`\n{COREAI_ANE_USAGE}"
                ));
            }
        }
        cursor += 1;
    }

    let input_path =
        input_path.ok_or_else(|| format!("--input is required\n{COREAI_ANE_USAGE}"))?;
    let output_path =
        output_path.ok_or_else(|| format!("--output is required\n{COREAI_ANE_USAGE}"))?;
    Ok(CoreAiAneCommand::Package {
        input_path,
        output_path,
        min_deployment_version,
    })
}

#[derive(Default)]
struct InspectArgumentsDraft {
    input_path: Option<PathBuf>,
    include_compute: bool,
    include_storage: bool,
    include_ops: bool,
    output_json: bool,
}

fn parse_inspect_arguments(arguments: &[String]) -> Result<CoreAiAneCommand, String> {
    let mut draft = InspectArgumentsDraft::default();
    let mut cursor = 0_usize;
    while cursor < arguments.len() {
        apply_inspect_flag(&mut draft, arguments, &mut cursor)?;
        cursor += 1;
    }

    let input_path = draft
        .input_path
        .ok_or_else(|| format!("--input is required\n{COREAI_ANE_USAGE}"))?;
    Ok(CoreAiAneCommand::Inspect {
        input_path,
        include_compute: draft.include_compute,
        include_storage: draft.include_storage,
        include_ops: draft.include_ops,
        output_json: draft.output_json,
    })
}

fn apply_inspect_flag(
    draft: &mut InspectArgumentsDraft,
    arguments: &[String],
    cursor: &mut usize,
) -> Result<(), String> {
    match arguments[*cursor].as_str() {
        "--input" => {
            draft.input_path = Some(PathBuf::from(next_value(arguments, cursor, "--input")?));
        }
        "--compute" => draft.include_compute = true,
        "--storage" => draft.include_storage = true,
        "--ops" => draft.include_ops = true,
        "--json" => draft.output_json = true,
        other => {
            return Err(format!(
                "unknown coreai-ane inspect flag `{other}`\n{COREAI_ANE_USAGE}"
            ));
        }
    }
    Ok(())
}

fn parse_architecture_csv(raw_csv: &str) -> Result<Vec<String>, String> {
    let mut parsed = Vec::new();
    for item in raw_csv.split(',') {
        let trimmed = item.trim();
        let valid = !trimmed.is_empty()
            && trimmed
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-');
        if !valid {
            return Err(format!(
                "invalid architecture identifier `{trimmed}` in --architecture\n{COREAI_ANE_USAGE}"
            ));
        }
        if !parsed.iter().any(|existing| existing == trimmed) {
            parsed.push(trimmed.to_owned());
        }
    }
    if parsed.is_empty() {
        return Err(format!(
            "--architecture requires at least one identifier\n{COREAI_ANE_USAGE}"
        ));
    }
    Ok(parsed)
}

fn next_value(arguments: &[String], cursor: &mut usize, flag_name: &str) -> Result<String, String> {
    *cursor += 1;
    let Some(value) = arguments.get(*cursor) else {
        return Err(format!(
            "missing value after {flag_name}\n{COREAI_ANE_USAGE}"
        ));
    };
    if value.starts_with("--") {
        return Err(format!(
            "missing value after {flag_name}\n{COREAI_ANE_USAGE}"
        ));
    }
    Ok(value.clone())
}

fn build_compile_xcrun_args(
    input_path: &std::path::Path,
    output_path: &std::path::Path,
    architectures: &[String],
    preferred_compute: CoreAiPreferredCompute,
    min_deployment_version: Option<&str>,
    expect_frequent_reshapes: bool,
) -> Vec<String> {
    let mut args = vec![
        "coreai-build".to_owned(),
        "compile".to_owned(),
        input_path.to_string_lossy().into_owned(),
        "--platform".to_owned(),
        "macOS".to_owned(),
        "--preferred-compute".to_owned(),
        preferred_compute.as_cli_value().to_owned(),
        "--output".to_owned(),
        output_path.to_string_lossy().into_owned(),
    ];
    if let Some(version) = min_deployment_version {
        args.push("--min-deployment-version".to_owned());
        args.push(version.to_owned());
    }
    for arch in architectures {
        args.push("--architecture".to_owned());
        args.push(arch.clone());
    }
    if expect_frequent_reshapes {
        args.push("--expect-frequent-reshapes".to_owned());
    }
    args
}

fn build_package_xcrun_args(
    input_path: &std::path::Path,
    output_path: &std::path::Path,
    min_deployment_version: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "coreai-build".to_owned(),
        "package".to_owned(),
        input_path.to_string_lossy().into_owned(),
        "--platform".to_owned(),
        "macOS".to_owned(),
        "--output".to_owned(),
        output_path.to_string_lossy().into_owned(),
    ];
    if let Some(version) = min_deployment_version {
        args.push("--min-deployment-version".to_owned());
        args.push(version.to_owned());
    }
    args
}

fn build_inspect_xcrun_args(
    input_path: &std::path::Path,
    include_compute: bool,
    include_storage: bool,
    include_ops: bool,
    output_json: bool,
) -> Vec<String> {
    let mut args = vec![
        "coreai-build".to_owned(),
        "inspect".to_owned(),
        input_path.to_string_lossy().into_owned(),
    ];
    if include_compute {
        args.push("--compute".to_owned());
    }
    if include_storage {
        args.push("--storage".to_owned());
    }
    if include_ops {
        args.push("--ops".to_owned());
    }
    if output_json {
        args.push("--json".to_owned());
    }
    args
}
