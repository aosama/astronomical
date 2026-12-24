//! Typed CLI parser and command dispatcher for `model-sql`.

use std::path::PathBuf;

use crate::backend::{ModelDatabaseBackend, ModelSqlError};
use crate::cli_dml::{
    DmlCommand, execute_dml_command, parse_mutation_arguments, parse_patch_list_arguments,
    parse_select_arguments,
};
use crate::explain::ExplainAnalyzeOptions;
use crate::qwen4::Qwen4DatabaseBackend;
use crate::schema::{render_schema_ddl, render_schema_json};

#[cfg(feature = "direct-mlx")]
use crate::explain::{render_explain_json, render_explain_text};

pub const USAGE: &str = "usage: model-sql <describe|explain|insert|update|delete|select|patch-list> [OPTIONS]\n\
  describe   --model PATH [--format ddl|json]\n\
  explain    --model PATH --prompt TEXT [--top-k N] [--logit-lens] [--memory-limit-gb N] [--layers START..END] [--format text|json]\n\
  insert     --model PATH --patch FILE --subject S --relation R --value V [--cardinality unique|multiset] [--on-conflict abort|update] [--target-layer 33]\n\
  update     --model PATH --patch FILE --subject S --relation R --old-value OLD --value NEW [--target-layer 33]\n\
  delete     --model PATH --patch FILE --subject S --relation R --value V [--target-layer 33]\n\
  select     --model PATH --prompt TEXT [--patch FILE] [--mode dual|way1|way2|base] [--top-k N] [--generate N]\n\
  patch-list --patch FILE [--format table|json]";

/// Output representation requested by the caller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputFormat {
    HumanReadable,
    Json,
}

/// Parsed CLI subcommand.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelSqlCommand {
    Describe {
        model_directory: PathBuf,
        format: OutputFormat,
    },
    Explain {
        model_directory: PathBuf,
        options: ExplainAnalyzeOptions,
        format: OutputFormat,
    },
    Dml(DmlCommand),
}

/// Parses command-line arguments (excluding `argv[0]`) into a typed command.
pub fn parse_arguments(raw_arguments: &[String]) -> Result<ModelSqlCommand, String> {
    let Some((subcommand, remaining)) = raw_arguments.split_first() else {
        return Err(USAGE.to_owned());
    };
    match subcommand.as_str() {
        "describe" => parse_describe_arguments(remaining),
        "explain" => parse_explain_arguments(remaining),
        "insert" | "update" | "delete" => {
            parse_mutation_arguments(subcommand, remaining).map(ModelSqlCommand::Dml)
        }
        "select" => parse_select_arguments(remaining).map(ModelSqlCommand::Dml),
        "patch-list" => parse_patch_list_arguments(remaining).map(ModelSqlCommand::Dml),
        "-h" | "--help" | "help" => Err(USAGE.to_owned()),
        unknown => Err(format!("unknown model-sql subcommand `{unknown}`\n{USAGE}")),
    }
}

/// Parses and executes a CLI command, returning the rendered stdout text.
pub fn execute_cli(raw_arguments: &[String]) -> Result<String, String> {
    let command = parse_arguments(raw_arguments)?;
    let backend = Qwen4DatabaseBackend;
    match command {
        ModelSqlCommand::Describe {
            model_directory,
            format,
        } => {
            let schema = backend
                .describe_schema(&model_directory)
                .map_err(format_sql_error)?;
            match format {
                OutputFormat::HumanReadable => Ok(render_schema_ddl(&schema)),
                OutputFormat::Json => {
                    render_schema_json(&schema).map_err(|err| format!("json error: {err}"))
                }
            }
        }
        ModelSqlCommand::Explain {
            model_directory,
            options,
            format,
        } => execute_explain_command(&backend, &model_directory, &options, format),
        ModelSqlCommand::Dml(dml_command) => execute_dml_command(dml_command),
    }
}

#[cfg(feature = "direct-mlx")]
fn execute_explain_command(
    backend: &Qwen4DatabaseBackend,
    model_directory: &std::path::Path,
    options: &ExplainAnalyzeOptions,
    format: OutputFormat,
) -> Result<String, String> {
    let report = backend
        .explain_analyze(model_directory, options)
        .map_err(format_sql_error)?;
    match format {
        OutputFormat::HumanReadable => Ok(render_explain_text(&report)),
        OutputFormat::Json => {
            render_explain_json(&report).map_err(|err| format!("json error: {err}"))
        }
    }
}

#[cfg(not(feature = "direct-mlx"))]
fn execute_explain_command(
    _backend: &Qwen4DatabaseBackend,
    _model_directory: &std::path::Path,
    _options: &ExplainAnalyzeOptions,
    _format: OutputFormat,
) -> Result<String, String> {
    Err("`model-sql explain` requires the `direct-mlx` feature (`cargo run -p model-sql --features direct-mlx -- explain ...` or `cargo xtask model-sql explain ...`)".to_owned())
}

pub(crate) fn parse_single_path_and_format(
    arguments: &[String],
    verb: &str,
    path_flag: &str,
    path_placeholder: &str,
    human_format: &str,
) -> Result<(PathBuf, OutputFormat), String> {
    let mut target_path: Option<PathBuf> = None;
    let mut format = OutputFormat::HumanReadable;
    let mut position = 0;
    while position < arguments.len() {
        let flag = arguments[position].as_str();
        if flag == path_flag {
            target_path = Some(PathBuf::from(require_flag_value(
                arguments,
                &mut position,
                path_flag,
            )?));
        } else if flag == "--format" {
            let raw_format = require_flag_value(arguments, &mut position, "--format")?;
            format = parse_format(&raw_format, human_format)?;
        } else {
            return Err(format!("unexpected {verb} flag `{flag}`\n{USAGE}"));
        }
        position += 1;
    }
    let resolved_path = target_path.ok_or_else(|| {
        format!("missing required `{path_flag} {path_placeholder}` for {verb}\n{USAGE}")
    })?;
    Ok((resolved_path, format))
}

fn parse_describe_arguments(arguments: &[String]) -> Result<ModelSqlCommand, String> {
    let (model_directory, format) =
        parse_single_path_and_format(arguments, "describe", "--model", "PATH", "ddl")?;
    Ok(ModelSqlCommand::Describe {
        model_directory,
        format,
    })
}

struct ExplainFlagState {
    model_directory: Option<PathBuf>,
    options: ExplainAnalyzeOptions,
    format: OutputFormat,
}

fn parse_explain_arguments(arguments: &[String]) -> Result<ModelSqlCommand, String> {
    let mut state = ExplainFlagState {
        model_directory: None,
        options: ExplainAnalyzeOptions::default(),
        format: OutputFormat::HumanReadable,
    };
    let mut position = 0;
    while position < arguments.len() {
        apply_explain_flag(arguments, &mut position, &mut state)?;
        position += 1;
    }
    let model_directory = state
        .model_directory
        .ok_or_else(|| format!("missing required `--model PATH` for explain\n{USAGE}"))?;
    if state.options.prompt.is_empty() {
        return Err(format!(
            "missing required `--prompt TEXT` for explain\n{USAGE}"
        ));
    }
    Ok(ModelSqlCommand::Explain {
        model_directory,
        options: state.options,
        format: state.format,
    })
}

fn apply_explain_flag(
    arguments: &[String],
    position: &mut usize,
    state: &mut ExplainFlagState,
) -> Result<(), String> {
    match arguments[*position].as_str() {
        "--model" => state.model_directory = Some(parse_path_flag(arguments, position, "--model")?),
        "--prompt" => state.options.prompt = require_flag_value(arguments, position, "--prompt")?,
        "--logit-lens" => state.options.enable_logit_lens = true,
        "--format" => state.format = parse_format_flag(arguments, position, "text")?,
        other_flag => {
            apply_numeric_explain_flag(other_flag, arguments, position, &mut state.options)?
        }
    }
    Ok(())
}

fn apply_numeric_explain_flag(
    flag_name: &str,
    arguments: &[String],
    position: &mut usize,
    options: &mut ExplainAnalyzeOptions,
) -> Result<(), String> {
    match flag_name {
        "--top-k" => {
            let raw_top_k = require_flag_value(arguments, position, "--top-k")?;
            options.top_k_tokens = parse_positive_integer(&raw_top_k, "--top-k")?;
        }
        "--memory-limit-gb" => {
            options.memory_limit_binary_gb = parse_memory_limit_flag(arguments, position)?;
        }
        "--layers" => {
            let raw_range = require_flag_value(arguments, position, "--layers")?;
            let (start, end) = parse_layer_range(&raw_range)?;
            options.layer_filter_start = Some(start);
            options.layer_filter_end = Some(end);
        }
        unexpected => return Err(format!("unexpected explain flag `{unexpected}`\n{USAGE}")),
    }
    Ok(())
}

pub(crate) fn parse_path_flag(
    arguments: &[String],
    position: &mut usize,
    flag_name: &str,
) -> Result<PathBuf, String> {
    require_flag_value(arguments, position, flag_name).map(PathBuf::from)
}

pub(crate) fn parse_memory_limit_flag(
    arguments: &[String],
    position: &mut usize,
) -> Result<u64, String> {
    let raw_gb = require_flag_value(arguments, position, "--memory-limit-gb")?;
    parse_positive_integer(&raw_gb, "--memory-limit-gb")
}

pub(crate) fn parse_format_flag(
    arguments: &[String],
    position: &mut usize,
    human_keyword: &str,
) -> Result<OutputFormat, String> {
    let raw_format = require_flag_value(arguments, position, "--format")?;
    parse_format(&raw_format, human_keyword)
}

pub(crate) fn require_option<T>(
    value: Option<T>,
    flag_spec: &str,
    verb: &str,
) -> Result<T, String> {
    value.ok_or_else(|| format!("missing required `{flag_spec}` for {verb}\n{USAGE}"))
}

pub(crate) fn render_formatted_output<T, F>(
    format: OutputFormat,
    value: &T,
    render_human: F,
) -> Result<String, String>
where
    T: serde::Serialize,
    F: FnOnce(&T) -> String,
{
    match format {
        OutputFormat::HumanReadable => Ok(render_human(value)),
        OutputFormat::Json => {
            serde_json::to_string_pretty(value).map_err(|err| format!("json error: {err}"))
        }
    }
}

pub(crate) fn require_flag_value(
    arguments: &[String],
    position: &mut usize,
    flag_name: &str,
) -> Result<String, String> {
    *position += 1;
    arguments
        .get(*position)
        .cloned()
        .ok_or_else(|| format!("missing value after `{flag_name}`\n{USAGE}"))
}

pub(crate) fn parse_format(raw_format: &str, human_keyword: &str) -> Result<OutputFormat, String> {
    if raw_format == human_keyword
        || raw_format == "text"
        || raw_format == "ddl"
        || raw_format == "table"
    {
        Ok(OutputFormat::HumanReadable)
    } else if raw_format == "json" {
        Ok(OutputFormat::Json)
    } else {
        Err(format!(
            "unsupported format `{raw_format}` (expected `{human_keyword}` or `json`)"
        ))
    }
}

pub(crate) fn parse_positive_integer<T>(raw_value: &str, flag_name: &str) -> Result<T, String>
where
    T: std::str::FromStr + PartialEq + Default,
{
    let parsed = raw_value
        .parse::<T>()
        .map_err(|_| format!("`{flag_name}` must be a positive integer, got `{raw_value}`"))?;
    if parsed == T::default() {
        return Err(format!("`{flag_name}` must be greater than zero"));
    }
    Ok(parsed)
}

fn parse_layer_range(raw_range: &str) -> Result<(usize, usize), String> {
    let Some((start_text, end_text)) = raw_range.split_once("..") else {
        let single_layer = raw_range
            .parse::<usize>()
            .map_err(|_| format!("`--layers` expects `N` or `START..END`, got `{raw_range}`"))?;
        return Ok((single_layer, single_layer));
    };
    let start = start_text
        .parse::<usize>()
        .map_err(|_| format!("invalid layer range start `{start_text}`"))?;
    let end = end_text
        .parse::<usize>()
        .map_err(|_| format!("invalid layer range end `{end_text}`"))?;
    if start > end {
        return Err(format!("layer range start ({start}) exceeds end ({end})"));
    }
    Ok((start, end))
}

fn format_sql_error(error: ModelSqlError) -> String {
    error.to_string()
}
