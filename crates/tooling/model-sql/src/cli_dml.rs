//! Typed CLI parsing and execution helpers for DML verbs (`insert`, `update`,
//! `delete`, `select`, `patch-list`), keeping `cli.rs` concise and under the
//! cyclomatic-complexity budget.

use std::path::PathBuf;

use crate::backend_registry::resolve_backend_for_model;
use crate::cli::{
    OutputFormat, USAGE, parse_format_flag, parse_memory_limit_flag, parse_path_flag,
    parse_positive_integer, parse_single_path_and_format, render_formatted_output,
    require_flag_value, require_option,
};
use crate::dml::{
    MutationRequest, PromptFraming, SelectRequest, render_mutation_outcome, render_select_report,
};
use crate::patch::{
    ConflictResolution, ExecutionMode, KnowledgeEntryKind, ModelPatchStore, PatchOperation,
    QWEN4_DEFAULT_FACT_LAYER, RelationCardinality, render_patch_table,
};
use crate::verification::{VerificationRequest, render_verification_report};

/// Parsed DML command variant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DmlCommand {
    Mutate {
        model_directory: PathBuf,
        patch_path: PathBuf,
        entry_kind: Option<KnowledgeEntryKind>,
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
        framing: PromptFraming,
        top_k_tokens: usize,
        generate_tokens: usize,
        memory_limit_binary_gb: u64,
        format: OutputFormat,
    },
    PatchList {
        patch_path: PathBuf,
        format: OutputFormat,
    },
    Verify {
        model_directory: PathBuf,
        patch_path: PathBuf,
        request: VerificationRequest,
        format: OutputFormat,
    },
}

struct MutationFlagState {
    model_directory: Option<PathBuf>,
    patch_path: Option<PathBuf>,
    entry_kind: Option<KnowledgeEntryKind>,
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
            entry_kind: None,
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
    framing: PromptFraming,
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
            mode: ExecutionMode::Unified,
            framing: PromptFraming::Auto,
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
    let operation =
        build_mutation_operation(verb, &value, state.previous_object, state.entry_kind)?;
    let cardinality = match state.entry_kind {
        Some(KnowledgeEntryKind::FactCollection | KnowledgeEntryKind::Rule) => {
            RelationCardinality::MultisetOneToMany
        }
        _ => state.cardinality,
    };
    Ok(DmlCommand::Mutate {
        model_directory,
        patch_path,
        entry_kind: state.entry_kind,
        subject,
        relation,
        object_text: value,
        cardinality,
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
        framing: state.framing,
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

/// Parses `verify` flags into [`DmlCommand::Verify`].
pub fn parse_verify_arguments(arguments: &[String]) -> Result<DmlCommand, String> {
    let mut model_directory: Option<PathBuf> = None;
    let mut patch_path: Option<PathBuf> = None;
    let mut request = VerificationRequest::default();
    let mut format = OutputFormat::HumanReadable;
    let mut position = 0;
    while position < arguments.len() {
        apply_verify_flag(
            arguments,
            &mut position,
            &mut model_directory,
            &mut patch_path,
            &mut request,
            &mut format,
        )?;
        position += 1;
    }
    Ok(DmlCommand::Verify {
        model_directory: require_option(model_directory, "--model PATH", "verify")?,
        patch_path: require_option(patch_path, "--patch FILE", "verify")?,
        request,
        format,
    })
}

fn apply_verify_flag(
    arguments: &[String],
    position: &mut usize,
    model_directory: &mut Option<PathBuf>,
    patch_path: &mut Option<PathBuf>,
    request: &mut VerificationRequest,
    format: &mut OutputFormat,
) -> Result<(), String> {
    match arguments[*position].as_str() {
        "--model" => *model_directory = Some(parse_path_flag(arguments, position, "--model")?),
        "--patch" => *patch_path = Some(parse_path_flag(arguments, position, "--patch")?),
        "--format" => *format = parse_format_flag(arguments, position, "text")?,
        other => apply_verify_numeric_flag(other, arguments, position, request)?,
    }
    Ok(())
}

fn apply_verify_numeric_flag(
    flag_name: &str,
    arguments: &[String],
    position: &mut usize,
    request: &mut VerificationRequest,
) -> Result<(), String> {
    match flag_name {
        "--record-id" => {
            let raw = require_flag_value(arguments, position, "--record-id")?;
            request.focus_record_id = Some(parse_positive_integer(&raw, "--record-id")?);
        }
        "--generate" => {
            let raw = require_flag_value(arguments, position, "--generate")?;
            request.generate_tokens = parse_positive_integer(&raw, "--generate")?;
        }
        "--memory-limit-gb" => {
            request.memory_limit_binary_gb = parse_memory_limit_flag(arguments, position)?;
        }
        unexpected => return Err(format!("unexpected verify flag `{unexpected}`\n{USAGE}")),
    }
    Ok(())
}

/// Executes a parsed [`DmlCommand`] through the checkpoint's resolved
/// [`crate::ModelDatabaseBackend`] and returns rendered stdout text.
pub fn execute_dml_command(command: DmlCommand) -> Result<String, String> {
    match command {
        DmlCommand::PatchList { patch_path, format } => {
            let store = ModelPatchStore::load(&patch_path).map_err(|err| err.to_string())?;
            render_formatted_output(format, &store, render_patch_table)
        }
        DmlCommand::Mutate {
            model_directory,
            patch_path,
            entry_kind,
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
            let backend =
                resolve_backend_for_model(&model_directory).map_err(|err| err.to_string())?;
            let request = MutationRequest {
                entry_kind,
                subject,
                relation,
                object_text,
                cardinality,
                conflict_resolution,
                operation,
                target_layer,
                memory_limit_binary_gb,
            };
            let outcome = backend
                .execute_mutation(&model_directory, &patch_path, &request)
                .map_err(|err| err.to_string())?;
            render_formatted_output(format, &outcome, |committed| {
                render_mutation_outcome(committed, &patch_path)
            })
        }
        DmlCommand::Select {
            model_directory,
            patch_path,
            prompt,
            mode,
            framing,
            top_k_tokens,
            generate_tokens,
            memory_limit_binary_gb,
            format,
        } => {
            let backend =
                resolve_backend_for_model(&model_directory).map_err(|err| err.to_string())?;
            let request = SelectRequest {
                prompt,
                mode,
                framing,
                top_k_tokens,
                generate_tokens,
                memory_limit_binary_gb,
            };
            let report = backend
                .execute_select(&model_directory, patch_path.as_deref(), &request)
                .map_err(|err| err.to_string())?;
            render_formatted_output(format, &report, render_select_report)
        }
        DmlCommand::Verify {
            model_directory,
            patch_path,
            request,
            format,
        } => {
            let backend =
                resolve_backend_for_model(&model_directory).map_err(|err| err.to_string())?;
            let report = backend
                .verify_knowledge_pack(&model_directory, &patch_path, &request)
                .map_err(|err| err.to_string())?;
            render_formatted_output(format, &report, render_verification_report)
        }
    }
}

fn build_mutation_operation(
    verb: &str,
    value: &str,
    previous_object: Option<String>,
    entry_kind: Option<KnowledgeEntryKind>,
) -> Result<PatchOperation, String> {
    if entry_kind == Some(KnowledgeEntryKind::Retraction) {
        return Ok(PatchOperation::Delete {
            suppressed_object: value.trim().to_owned(),
        });
    }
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

fn parse_entry_kind(raw: &str) -> Result<KnowledgeEntryKind, String> {
    match raw {
        "fact" | "single_fact" => Ok(KnowledgeEntryKind::SingleFact),
        "collection" | "list" | "fact_collection" => Ok(KnowledgeEntryKind::FactCollection),
        "rule" | "policy" => Ok(KnowledgeEntryKind::Rule),
        "retract" | "forget" | "retraction" => Ok(KnowledgeEntryKind::Retraction),
        _ => Err(format!(
            "unsupported `--kind` `{raw}` (expected `fact`, `collection`, `rule`, or `retract`)"
        )),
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
        "unified" => Ok(ExecutionMode::Unified),
        "base" => Ok(ExecutionMode::Base),
        "way1" => Ok(ExecutionMode::Way1),
        "way2" => Ok(ExecutionMode::Way2),
        "dual" => Ok(ExecutionMode::Dual),
        _ => Err(format!(
            "unsupported mode `{raw}` (expected `unified`, `base`, `way1`, `way2`, or `dual`)"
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
        "--kind" => {
            let raw = require_flag_value(arguments, position, "--kind")?;
            state.entry_kind = Some(parse_entry_kind(&raw)?);
        }
        "--cardinality" => {
            let raw = require_flag_value(arguments, position, "--cardinality")?;
            state.cardinality = parse_cardinality(&raw)?;
        }
        "--on-conflict" => {
            let raw = require_flag_value(arguments, position, "--on-conflict")?;
            state.conflict_resolution = parse_conflict_resolution(&raw)?;
        }
        other => apply_mutation_runtime_flag(other, arguments, position, state)?,
    }
    Ok(())
}

fn apply_mutation_runtime_flag(
    flag_name: &str,
    arguments: &[String],
    position: &mut usize,
    state: &mut MutationFlagState,
) -> Result<(), String> {
    match flag_name {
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
        "--chat" => state.framing = PromptFraming::ConversationalChat,
        "--raw" => state.framing = PromptFraming::RawCompletion,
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
