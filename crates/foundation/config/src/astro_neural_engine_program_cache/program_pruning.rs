//! Reclaims rejected `NotWorthwhile` `.mlmodelc` bundles and prunes orphaned or
//! selected model sets in `astro_neural_engine_program_cache` to the macOS Trash.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use thiserror::Error;

use super::{
    COMPILED_PROGRAM_SUFFIX, NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME,
    NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME, directory_byte_count, is_one_folder_name,
    sorted_child_directories,
};
use crate::macos_trash::{PathTrash, PathTrashError};

const PLACEMENT_RECORD_SUFFIX: &str = ".placement-verified";
const PROGRAM_MEMORY_RECORD_FILE_NAME: &str = "program-memory.txt";
const INCOMPLETE_MANIFEST_FILE_NAME: &str = ".programs.json.incomplete";
const INCOMPLETE_MEMORY_RECORD_FILE_NAME: &str = ".program-memory.txt.incomplete";

/// Which sets `prune_neural_engine_program_sets` should move to the Trash.
pub enum PruneProgramSetsTarget<'target> {
    /// Every `<program_directory>/<model_id>` whose `model_id` is absent from `installed_model_ids`.
    Orphaned {
        installed_model_ids: &'target BTreeSet<String>,
    },
    /// One user-named `<program_directory>/<model_id>`.
    Model { model_id: &'target str },
}

/// Summary of one model's sets moved to the Trash from `astro_neural_engine_program_cache`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrunedNeuralEngineProgramModel {
    pub model_id: String,
    pub set_count: usize,
    pub byte_count: u64,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum PruneProgramSetsError {
    #[error("model ID `{model_id}` must be a single folder name")]
    InvalidModelId { model_id: String },
    #[error(transparent)]
    Trash(#[from] PathTrashError),
}

/// Moves compiled `.mlmodelc` directories and per-set manifests inside
/// `mlp_set_directory` (and any companion `output_gate_set_directory`) to the
/// Trash after A/B settlement records `NotWorthwhile`, while leaving
/// `program-speed.txt` intact so later loads skip recompiling.
pub fn reclaim_not_worthwhile_program_sets(
    mlp_set_directory: Option<&Path>,
    output_gate_set_directory: Option<&Path>,
    trash: &dyn PathTrash,
) -> Result<u64, PathTrashError> {
    let mut paths_to_trash = Vec::new();
    let mut placement_records_to_remove = Vec::new();

    if let Some(mlp_directory) = mlp_set_directory
        && mlp_directory
            .join(NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME)
            .is_file()
    {
        collect_reclaimable_entries_preserving_speed_record(
            mlp_directory,
            &mut placement_records_to_remove,
            &mut paths_to_trash,
        );
    }

    if let Some(gate_directory) = output_gate_set_directory
        && gate_directory.is_dir()
        && Some(gate_directory) != mlp_set_directory
    {
        paths_to_trash.push(gate_directory.to_path_buf());
    }

    // Placement records must be forgotten before their `.mlmodelc` folders move,
    // so an interrupted removal can never leave a stale record vouching for a future compile.
    for placement_record_path in placement_records_to_remove {
        let _ = fs::remove_file(placement_record_path);
    }

    if paths_to_trash.is_empty() {
        return Ok(0);
    }

    let mut reclaimed_bytes = 0_u64;
    for target_path in &paths_to_trash {
        reclaimed_bytes = reclaimed_bytes.saturating_add(path_byte_count(target_path));
    }
    trash.move_paths_to_trash(&paths_to_trash)?;
    Ok(reclaimed_bytes)
}

fn collect_reclaimable_entries_preserving_speed_record(
    set_directory: &Path,
    placement_records_to_remove: &mut Vec<PathBuf>,
    paths_to_trash: &mut Vec<PathBuf>,
) {
    let Ok(directory_entries) = fs::read_dir(set_directory) else {
        return;
    };
    for directory_entry in directory_entries.flatten() {
        let entry_path = directory_entry.path();
        let entry_name = directory_entry.file_name();
        let entry_name = entry_name.to_string_lossy();
        if entry_name == NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME {
            continue;
        }
        if entry_name.ends_with(PLACEMENT_RECORD_SUFFIX) {
            placement_records_to_remove.push(entry_path);
            continue;
        }
        if entry_name.ends_with(COMPILED_PROGRAM_SUFFIX)
            || matches!(
                entry_name.as_ref(),
                NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME
                    | INCOMPLETE_MANIFEST_FILE_NAME
                    | PROGRAM_MEMORY_RECORD_FILE_NAME
                    | INCOMPLETE_MEMORY_RECORD_FILE_NAME
            )
        {
            paths_to_trash.push(entry_path);
        }
    }
}

/// Moves orphaned (`[model not found]`) or user-selected model directories under
/// `neural_engine_program_directory` to the macOS Trash.
pub fn prune_neural_engine_program_sets(
    neural_engine_program_directory: &Path,
    target: PruneProgramSetsTarget<'_>,
    trash: &dyn PathTrash,
) -> Result<Vec<PrunedNeuralEngineProgramModel>, PruneProgramSetsError> {
    let candidate_models = match target {
        PruneProgramSetsTarget::Orphaned {
            installed_model_ids,
        } => sorted_child_directories(neural_engine_program_directory)
            .into_iter()
            .filter(|(model_id, model_directory)| {
                !installed_model_ids.contains(model_id)
                    && model_directory_holds_neural_engine_artifacts(model_directory)
            })
            .collect::<Vec<_>>(),
        PruneProgramSetsTarget::Model { model_id } => {
            if !is_one_folder_name(model_id) {
                return Err(PruneProgramSetsError::InvalidModelId {
                    model_id: model_id.to_owned(),
                });
            }
            let model_directory = neural_engine_program_directory.join(model_id);
            if model_directory.is_dir()
                && model_directory_holds_neural_engine_artifacts(&model_directory)
            {
                vec![(model_id.to_owned(), model_directory)]
            } else {
                Vec::new()
            }
        }
    };

    if candidate_models.is_empty() {
        return Ok(Vec::new());
    }

    let mut pruned_models = Vec::with_capacity(candidate_models.len());
    let mut model_paths_to_trash = Vec::with_capacity(candidate_models.len());
    for (model_id, model_directory) in candidate_models {
        let set_count = count_sets_under_model_directory(&model_directory);
        let byte_count = directory_byte_count(&model_directory);
        pruned_models.push(PrunedNeuralEngineProgramModel {
            model_id,
            set_count,
            byte_count,
        });
        model_paths_to_trash.push(model_directory);
    }
    trash.move_paths_to_trash(&model_paths_to_trash)?;
    Ok(pruned_models)
}

fn model_directory_holds_neural_engine_artifacts(model_directory: &Path) -> bool {
    for (_, revision_directory) in sorted_child_directories(model_directory) {
        for (_, set_directory) in sorted_child_directories(&revision_directory) {
            if set_directory_holds_neural_engine_artifacts(&set_directory) {
                return true;
            }
        }
    }
    false
}

fn set_directory_holds_neural_engine_artifacts(set_directory: &Path) -> bool {
    if set_directory
        .join(NEURAL_ENGINE_PROGRAM_MANIFEST_FILE_NAME)
        .is_file()
        || set_directory
            .join(NEURAL_ENGINE_PROGRAM_SPEED_RECORD_FILE_NAME)
            .is_file()
    {
        return true;
    }
    sorted_child_directories(set_directory)
        .iter()
        .any(|(entry_name, _)| entry_name.ends_with(COMPILED_PROGRAM_SUFFIX))
}

fn count_sets_under_model_directory(model_directory: &Path) -> usize {
    let mut set_count = 0;
    for (_, revision_directory) in sorted_child_directories(model_directory) {
        for (_, set_directory) in sorted_child_directories(&revision_directory) {
            if set_directory_holds_neural_engine_artifacts(&set_directory) {
                set_count += 1;
            }
        }
    }
    set_count
}

fn path_byte_count(target_path: &Path) -> u64 {
    let Ok(metadata) = fs::symlink_metadata(target_path) else {
        return 0;
    };
    if metadata.is_dir() {
        directory_byte_count(target_path)
    } else {
        metadata.len()
    }
}

#[cfg(test)]
#[path = "program_pruning_tests.rs"]
mod program_pruning_tests;
