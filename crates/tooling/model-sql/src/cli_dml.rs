//! Typed CLI parsing and execution helpers for DML verbs (`insert`, `update`,
//! `delete`, `select`, `patch-list`), keeping `cli.rs` concise and under the
//! cyclomatic-complexity budget.

use std::path::PathBuf;

use crate::cli::{
    OutputFormat, USAGE, parse_format_flag, parse_memory_limit_flag, parse_path_flag,
    parse_positive_integer, parse_single_path_and_format, render_formatted_output,
    require_flag_value, require_option,
};
use crate::patch::{
    ConflictResolution, ExecutionMode, ModelPatchStore, PatchOperation, QWEN4_DEFAULT_FACT_LAYER,
    RelationCardinality, render_patch_table,
};

/// Parsed DML command variant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DmlCommand {
    Mutate {
        model_directory: PathBuf,
        patch_path: PathBuf,
        subject: String,
        relation: String,
        object_text: String,
        cardinality: RelationCardinality,
        conflict_resolution: ConflictResolution,
        operation: PatchOperation,
        target_layer: usize,
        memory_limit_binary_gb: u64,
        format: OutputFormat,
    },
    Select {
        model_directory: PathBuf,
        patch_path: Option<PathBuf>,
        prompt: String,
        mode: ExecutionMode,
        top_k_tokens: usize,
        generate_tokens: usize,
        memory_limit_binary_gb: u64,
        format: OutputFormat,
    },
    PatchList {
        patch_path: PathBuf,
        format: OutputFormat,
    },
}

struct MutationFlagState {
    model_directory: Option<PathBuf>,
    patch_path: Option<PathBuf>,
    subject: Option<String>,
    relation: Option<String>,
    object_text: Option<String>,
    previous_object: Option<String>,
    cardinality: RelationCardinality,
    conflict_resolution: ConflictResolution,
    target_layer: usize,
    memory_limit_binary_gb: u64,
    format: OutputFormat,
}

impl Default for MutationFlagState {
    fn default() -> Self {
        Self {
            model_directory: None,
            patch_path: None,
            subject: None,
            relation: None,
            object_text: None,
            previous_object: None,
            cardinality: RelationCardinality::UniqueOneToOne,
            conflict_resolution: ConflictResolution::Abort,
            target_layer: QWEN4_DEFAULT_FACT_LAYER,
            memory_limit_binary_gb: 28,
            format: OutputFormat::HumanReadable,
        }
    }
}

struct SelectFlagState {
    model_directory: Option<PathBuf>,
    patch_path: Option<PathBuf>,
    prompt: Option<String>,
    mode: ExecutionMode,
    top_k_tokens: usize,
    generate_tokens: usize,
    memory_limit_binary_gb: u64,
    format: OutputFormat,
}

impl Default for SelectFlagState {
    fn default() -> Self {
        Self {
            model_directory: None,
            patch_path: None,
            prompt: None,
            mode: ExecutionMode::Dual,
            top_k_tokens: 5,
            generate_tokens: 0,
            memory_limit_binary_gb: 28,
            format: OutputFormat::HumanReadable,
        }
    }
}

/// Parses `insert`, `update`, or `delete` flags into [`DmlCommand::Mutate`].
pub fn parse_mutation_arguments(verb: &str, arguments: &[String]) -> Result<DmlCommand, String> {
    let mut state = MutationFlagState::default();
    let mut position = 0;
    while position < arguments.len() {
        apply_mutation_flag(arguments, &mut position, &mut state)?;
        position += 1;
    }
    let model_directory = require_option(state.model_directory, "--model PATH", verb)?;
    let patch_path = require_option(state.patch_path, "--patch FILE", verb)?;
    let subject = require_option(state.subject, "--subject TEXT", verb)?;
    let relation = require_option(state.relation, "--relation TEXT", verb)?;
    let value = require_option(state.object_text, "--value TEXT", verb)?;
    let operation = build_mutation_operation(verb, &value, state.previous_object)?;
    Ok(DmlCommand::Mutate {
        model_directory,
        patch_path,
        subject,
        relation,
        object_text: value,
        cardinality: state.cardinality,
        conflict_resolution: state.conflict_resolution,
        operation,
        target_layer: state.target_layer,
        memory_limit_binary_gb: state.memory_limit_binary_gb,
        format: state.format,
    })
}

/// Parses `select` flags into [`DmlCommand::Select`].
pub fn parse_select_arguments(arguments: &[String]) -> Result<DmlCommand, String> {
    let mut state = SelectFlagState::default();
    let mut position = 0;
    while position < arguments.len() {
        apply_select_flag(arguments, &mut position, &mut state)?;
        position += 1;
    }
    let model_directory = require_option(state.model_directory, "--model PATH", "select")?;
    let prompt = require_option(state.prompt, "--prompt TEXT", "select")?;
    Ok(DmlCommand::Select {
        model_directory,
        patch_path: state.patch_path,
        prompt,
        mode: state.mode,
        top_k_tokens: state.top_k_tokens,
        generate_tokens: state.generate_tokens,
        memory_limit_binary_gb: state.memory_limit_binary_gb,
        format: state.format,
    })
}

/// Parses `patch-list` flags into [`DmlCommand::PatchList`].
pub fn parse_patch_list_arguments(arguments: &[String]) -> Result<DmlCommand, String> {
    let (patch_path, format) =
        parse_single_path_and_format(arguments, "patch-list", "--patch", "FILE", "table")?;
    Ok(DmlCommand::PatchList { patch_path, format })
}

/// Executes a parsed [`DmlCommand`] and returns rendered stdout text.
pub fn execute_dml_command(command: DmlCommand) -> Result<String, String> {
    match command {
        DmlCommand::PatchList { patch_path, format } => {
            let store = ModelPatchStore::load(&patch_path).map_err(|err| err.to_string())?;
            render_formatted_output(format, &store, render_patch_table)
        }
        gpu_command => execute_gpu_dml_command(gpu_command),
    }
}

#[cfg(feature = "direct-mlx")]
fn execute_gpu_dml_command(command: DmlCommand) -> Result<String, String> {
    use crate::qwen4::patch_executor::{
        MutationRequest, SelectRequest, execute_qwen4_mutation, execute_qwen4_select,
        render_select_report,
    };

    match command {
        DmlCommand::Mutate {
            model_directory,
            patch_path,
            subject,
            relation,
            object_text,
            cardinality,
            conflict_resolution,
            operation,
            target_layer,
            memory_limit_binary_gb,
            format,
        } => {
            let request = MutationRequest {
                subject,
                relation,
                object_text,
                cardinality,
                conflict_resolution,
                operation,
                target_layer,
                memory_limit_binary_gb,
            };
            let outcome = execute_qwen4_mutation(&model_directory, &patch_path, &request)
                .map_err(|err| err.to_string())?;
            render_formatted_output(format, &outcome, |committed| {
                format!(
                    "{} COMMITTED: record=#{} | cardinality={} | layer=L{:02} | Way1 alpha=+{:.1}, beta=-{:.1}\n  Way2: {}\n  Saved: {}\n",
                    committed.operation_verb,
                    committed.record_id,
                    committed.cardinality.label(),
                    committed.target_layer,
                    committed.alpha,
                    committed.beta,
                    committed.way2_statement,
                    patch_path.display()
                )
            })
        }
        DmlCommand::Select {
            model_directory,
            patch_path,
            prompt,
            mode,
            top_k_tokens,
            generate_tokens,
            memory_limit_binary_gb,
            format,
        } => {
            let request = SelectRequest {
                prompt,
                mode,
                top_k_tokens,
                generate_tokens,
                memory_limit_binary_gb,
            };
            let report = execute_qwen4_select(&model_directory, patch_path.as_deref(), &request)
                .map_err(|err| err.to_string())?;
            render_formatted_output(format, &report, render_select_report)
        }
        DmlCommand::PatchList { .. } => unreachable!("patch-list handled before GPU dispatch"),
    }
}

#[cfg(not(feature = "direct-mlx"))]
fn execute_gpu_dml_command(_command: DmlCommand) -> Result<String, String> {
    Err(
        "GPU DML verbs (`insert`, `update`, `delete`, `select`) require `--features direct-mlx` (or `cargo xtask model-sql <verb> ...`)"
            .to_owned(),
    )
}

fn build_mutation_operation(
    verb: &str,
    value: &str,
    previous_object: Option<String>,
) -> Result<PatchOperation, String> {
    match verb {
        "insert" => Ok(PatchOperation::Insert),
        "update" => {
            let old = previous_object.ok_or_else(|| {
                format!("missing required `--old-value TEXT` for update\n{USAGE}")
            })?;
            Ok(PatchOperation::Update {
                previous_object: old,
            })
        }
        "delete" => Ok(PatchOperation::Delete {
            suppressed_object: value.trim().to_owned(),
        }),
        _ => Err(format!("unsupported mutation verb `{verb}`")),
    }
}

fn apply_mutation_flag(
    arguments: &[String],
    position: &mut usize,
    state: &mut MutationFlagState,
) -> Result<(), String> {
    match arguments[*position].as_str() {
        "--model" => state.model_directory = Some(parse_path_flag(arguments, position, "--model")?),
        "--patch" => state.patch_path = Some(parse_path_flag(arguments, position, "--patch")?),
        "--subject" => state.subject = Some(require_flag_value(arguments, position, "--subject")?),
        "--relation" => {
            state.relation = Some(require_flag_value(arguments, position, "--relation")?);
        }
        "--value" => state.object_text = Some(require_flag_value(arguments, position, "--value")?),
        "--old-value" => {
            state.previous_object = Some(require_flag_value(arguments, position, "--old-value")?);
        }
        other => apply_mutation_option_flag(other, arguments, position, state)?,
    }
    Ok(())
}

fn parse_cardinality(raw: &str) -> Result<RelationCardinality, String> {
    match raw {
        "unique" | "1:1" => Ok(RelationCardinality::UniqueOneToOne),
        "multiset" | "1:n" | "1:N" => Ok(RelationCardinality::MultisetOneToMany),
        _ => Err(format!(
            "unsupported cardinality `{raw}` (expected `unique` or `multiset`)"
        )),
    }
}

fn parse_conflict_resolution(raw: &str) -> Result<ConflictResolution, String> {
    match raw {
        "abort" => Ok(ConflictResolution::Abort),
        "update" => Ok(ConflictResolution::Update),
        _ => Err(format!(
            "unsupported conflict policy `{raw}` (expected `abort` or `update`)"
        )),
    }
}

fn parse_execution_mode(raw: &str) -> Result<ExecutionMode, String> {
    match raw {
        "base" => Ok(ExecutionMode::Base),
        "way1" => Ok(ExecutionMode::Way1),
        "way2" => Ok(ExecutionMode::Way2),
        "dual" => Ok(ExecutionMode::Dual),
        _ => Err(format!(
            "unsupported mode `{raw}` (expected `base`, `way1`, `way2`, or `dual`)"
        )),
    }
}

fn apply_mutation_option_flag(
    flag_name: &str,
    arguments: &[String],
    position: &mut usize,
    state: &mut MutationFlagState,
) -> Result<(), String> {
    match flag_name {
        "--cardinality" => {
            let raw = require_flag_value(arguments, position, "--cardinality")?;
            state.cardinality = parse_cardinality(&raw)?;
        }
        "--on-conflict" => {
            let raw = require_flag_value(arguments, position, "--on-conflict")?;
            state.conflict_resolution = parse_conflict_resolution(&raw)?;
        }
        "--target-layer" => {
            let raw = require_flag_value(arguments, position, "--target-layer")?;
            state.target_layer = raw.parse::<usize>().map_err(|_| {
                format!("`--target-layer` must be a non-negative integer, got `{raw}`")
            })?;
        }
        "--memory-limit-gb" => {
            state.memory_limit_binary_gb = parse_memory_limit_flag(arguments, position)?;
        }
        "--format" => state.format = parse_format_flag(arguments, position, "text")?,
        unexpected => return Err(format!("unexpected mutation flag `{unexpected}`\n{USAGE}")),
    }
    Ok(())
}

fn apply_select_flag(
    arguments: &[String],
    position: &mut usize,
    state: &mut SelectFlagState,
) -> Result<(), String> {
    match arguments[*position].as_str() {
        "--model" => state.model_directory = Some(parse_path_flag(arguments, position, "--model")?),
        "--patch" => state.patch_path = Some(parse_path_flag(arguments, position, "--patch")?),
        "--prompt" => state.prompt = Some(require_flag_value(arguments, position, "--prompt")?),
        "--mode" => {
            let raw = require_flag_value(arguments, position, "--mode")?;
            state.mode = parse_execution_mode(&raw)?;
        }
        other => apply_select_numeric_flag(other, arguments, position, state)?,
    }
    Ok(())
}

fn apply_select_numeric_flag(
    flag_name: &str,
    arguments: &[String],
    position: &mut usize,
    state: &mut SelectFlagState,
) -> Result<(), String> {
    match flag_name {
        "--top-k" => {
            let raw = require_flag_value(arguments, position, "--top-k")?;
            state.top_k_tokens = parse_positive_integer(&raw, "--top-k")?;
        }
        "--generate" => {
            let raw = require_flag_value(arguments, position, "--generate")?;
            state.generate_tokens = raw
                .parse::<usize>()
                .map_err(|_| format!("`--generate` must be a non-negative integer, got `{raw}`"))?;
        }
        "--memory-limit-gb" => {
            state.memory_limit_binary_gb = parse_memory_limit_flag(arguments, position)?;
        }
        "--format" => state.format = parse_format_flag(arguments, position, "text")?,
        unexpected => return Err(format!("unexpected select flag `{unexpected}`\n{USAGE}")),
    }
    Ok(())
}
