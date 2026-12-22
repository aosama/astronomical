//! `astronomical models programs [prune [--model MODEL_ID]]`: lists compiled
//! Neural Engine programs on this Mac or moves orphaned (`[model not found]`)
//! and user-selected sets in `astro_neural_engine_program_cache` to the Trash.
//! Reads only the config and the disk, so it runs with no daemon running.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::Path;

use config::{
    ListedNeuralEngineProgramSet, PathTrash, PruneProgramSetsError, PruneProgramSetsTarget,
    PrunedNeuralEngineProgramModel, prune_neural_engine_program_sets,
};
use thiserror::Error;

use crate::UsageError;
use crate::formatting::format_gigabytes;

const SHORT_REVISION_LENGTH: usize = 12;

/// Parsed `astronomical models programs` action.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelProgramsCommand {
    /// Lists every program set under `astro_neural_engine_program_cache`.
    List,
    /// Moves orphaned `[model not found]` sets (or `--model MODEL_ID`) to the Trash.
    Prune { model_id: Option<String> },
}

pub(crate) fn parse_model_programs_arguments(
    remaining_arguments: &[OsString],
) -> Result<ModelProgramsCommand, UsageError> {
    let Some(subcommand) = remaining_arguments.first() else {
        return Ok(ModelProgramsCommand::List);
    };
    if subcommand != "prune" {
        return Err(UsageError::UnknownArgument(
            subcommand.to_string_lossy().into_owned(),
        ));
    }
    let prune_arguments = &remaining_arguments[1..];
    let mut selected_model_id: Option<String> = None;
    let mut argument_index = 0;
    while argument_index < prune_arguments.len() {
        let argument = &prune_arguments[argument_index];
        if argument == "--model" {
            if selected_model_id.is_some() {
                return Err(UsageError::RepeatedArgument("--model"));
            }
            let Some(raw_value) = prune_arguments.get(argument_index + 1) else {
                return Err(UsageError::MissingValue("--model"));
            };
            let Some(model_text) = raw_value.to_str() else {
                return Err(UsageError::MissingValue("--model"));
            };
            if model_text.is_empty() || model_text.starts_with('-') {
                return Err(UsageError::MissingValue("--model"));
            }
            selected_model_id = Some(model_text.to_owned());
            argument_index += 2;
            continue;
        }
        return Err(UsageError::UnknownArgument(
            argument.to_string_lossy().into_owned(),
        ));
    }
    Ok(ModelProgramsCommand::Prune {
        model_id: selected_model_id,
    })
}

/// What the report needs, gathered by the caller.
pub struct ModelProgramsReport<'a> {
    pub program_directory: &'a Path,
    pub program_sets: &'a [ListedNeuralEngineProgramSet],
    /// `None` when discovery failed, so nothing is wrongly called missing.
    pub installed_model_ids: Option<&'a BTreeSet<String>>,
}

#[derive(Debug, Error)]
pub enum ModelProgramsPruneError {
    #[error(
        "model discovery failed, so orphaned Neural Engine program sets cannot be identified safely; pass `--model MODEL_ID` or fix the configured model directories first"
    )]
    DiscoveryRequiredForOrphanPrune,
    #[error(transparent)]
    Prune(#[from] PruneProgramSetsError),
    #[error(transparent)]
    Output(#[from] io::Error),
}

pub fn render_model_programs(
    report: &ModelProgramsReport<'_>,
    output: &mut dyn Write,
) -> io::Result<()> {
    writeln!(
        output,
        "Neural Engine programs: {}",
        report.program_directory.display()
    )?;
    if report.program_sets.is_empty() {
        return writeln!(
            output,
            "None yet. They are built when Neural Engine prefill is on and a model first loads."
        );
    }
    let mut total_bytes = 0_u64;
    for program_set in report.program_sets {
        total_bytes = total_bytes.saturating_add(program_set.byte_count);
        writeln!(
            output,
            "{}",
            set_line(program_set, report.installed_model_ids)
        )?;
    }
    writeln!(
        output,
        "Total: {} GB in {} sets",
        format_gigabytes(total_bytes),
        report.program_sets.len()
    )
}

/// Moves orphaned (`[model not found]`) or `--model MODEL_ID` Neural Engine
/// program folders to the macOS Trash and writes a summary report.
pub fn run_prune_model_programs(
    program_directory: &Path,
    selected_model_id: Option<&str>,
    installed_model_ids: Option<&BTreeSet<String>>,
    trash: &dyn PathTrash,
    output: &mut dyn Write,
) -> Result<Vec<PrunedNeuralEngineProgramModel>, ModelProgramsPruneError> {
    let pruned_models = match selected_model_id {
        Some(model_id) => prune_neural_engine_program_sets(
            program_directory,
            PruneProgramSetsTarget::Model { model_id },
            trash,
        )?,
        None => {
            let Some(installed_model_ids) = installed_model_ids else {
                return Err(ModelProgramsPruneError::DiscoveryRequiredForOrphanPrune);
            };
            prune_neural_engine_program_sets(
                program_directory,
                PruneProgramSetsTarget::Orphaned {
                    installed_model_ids,
                },
                trash,
            )?
        }
    };
    render_pruned_model_programs(program_directory, selected_model_id, &pruned_models, output)?;
    Ok(pruned_models)
}

fn render_pruned_model_programs(
    program_directory: &Path,
    selected_model_id: Option<&str>,
    pruned_models: &[PrunedNeuralEngineProgramModel],
    output: &mut dyn Write,
) -> io::Result<()> {
    writeln!(
        output,
        "Neural Engine programs: {}",
        program_directory.display()
    )?;
    if pruned_models.is_empty() {
        return match selected_model_id {
            Some(model_id) => writeln!(output, "No Neural Engine program sets for {model_id}."),
            None => writeln!(output, "No orphaned Neural Engine program sets to prune."),
        };
    }
    let mut total_sets = 0_usize;
    let mut total_bytes = 0_u64;
    for pruned_model in pruned_models {
        total_sets = total_sets.saturating_add(pruned_model.set_count);
        total_bytes = total_bytes.saturating_add(pruned_model.byte_count);
        writeln!(
            output,
            "  moved {} ({} sets, {} GB) to the Trash",
            pruned_model.model_id,
            pruned_model.set_count,
            format_gigabytes(pruned_model.byte_count)
        )?;
    }
    writeln!(
        output,
        "Moved {} GB across {} sets to the Trash",
        format_gigabytes(total_bytes),
        total_sets
    )
}

fn set_line(
    program_set: &ListedNeuralEngineProgramSet,
    installed_model_ids: Option<&BTreeSet<String>>,
) -> String {
    let revision_end = program_set.model_revision.len().min(SHORT_REVISION_LENGTH);
    let mut set_report_line = format!(
        "  {} ({}) {}: {} programs, {} GB",
        program_set.model_id,
        program_set
            .model_revision
            .get(..revision_end)
            .unwrap_or(&program_set.model_revision),
        program_set.set_name,
        program_set.program_count,
        format_gigabytes(program_set.byte_count),
    );
    if !program_set.is_complete {
        set_report_line.push_str(" [incomplete]");
    }
    if let Some(installed_model_ids) = installed_model_ids
        && !installed_model_ids.contains(&program_set.model_id)
    {
        set_report_line.push_str(" [model not found]");
    }
    set_report_line
}
