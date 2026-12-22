//! Reads a decision model folder's `decision_adapters.safetensors`, the
//! add-on weights a whole-model training writes beside the original weights,
//! and checks every add-on against the layer it belongs to.
//!
//! A folder without the file serves its shipped layers exactly as before. A
//! folder whose file cannot be used refuses to load: serving the shipped
//! model while the person believes their training is in force would be a
//! silent wrong answer.

use std::path::Path;

use decision_contract::DecisionFailure;
use decision_contract::decision_adapters_file::{
    DECISION_ADAPTERS_FILE_NAME, DecisionAdapters, MAXIMUM_DECISION_ADAPTERS_FILE_BYTES,
    parse_decision_adapters,
};
use mlx_bridge::{MlxBindingsContext, MlxCError};

pub use model_primitives::adapter_target::{AdapterTarget, AdapterTargetError};
use model_primitives::linear_adapters::{LinearAdapterWeights, LinearAdapters};

/// The folder's add-ons, or none when the folder has no file.
pub fn read_decision_adapters(model_directory: &Path) -> Result<DecisionAdapters, DecisionFailure> {
    let adapters_path = model_directory.join(DECISION_ADAPTERS_FILE_NAME);
    let adapters_size = match std::fs::metadata(&adapters_path) {
        Ok(adapters_metadata) => adapters_metadata.len(),
        Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(DecisionAdapters::default());
        }
        Err(_) => return Err(unusable_adapters("it cannot be read")),
    };
    if adapters_size > MAXIMUM_DECISION_ADAPTERS_FILE_BYTES {
        return Err(unusable_adapters("it is too large"));
    }
    let Ok(adapters_bytes) = std::fs::read(&adapters_path) else {
        return Err(unusable_adapters("it cannot be read"));
    };
    match parse_decision_adapters(&adapters_bytes) {
        Ok(decision_adapters) => Ok(decision_adapters),
        Err(adapters_error) => Err(unusable_adapters(&adapters_error.to_string())),
    }
}

/// Checks that every add-on belongs to one of `targets` and has its widths.
/// Any difference means the file was trained for another model.
pub fn check_adapter_targets(
    decision_adapters: &DecisionAdapters,
    targets: &[AdapterTarget],
) -> Result<(), DecisionFailure> {
    for adapter in &decision_adapters.adapters {
        // The repository's lints require `find` here over a hand-written loop.
        let Some(target) = targets
            .iter()
            .find(|candidate_target| candidate_target.name == adapter.target)
        else {
            return Err(unusable_adapters(&format!(
                "the model has no layer {} that takes an add-on",
                adapter.target
            )));
        };
        if adapter.input_width != target.input_width || adapter.output_width != target.output_width
        {
            return Err(unusable_adapters(&format!(
                "the add-on for {} maps {} inputs to {} outputs but the layer maps {} to {}",
                adapter.target,
                adapter.input_width,
                adapter.output_width,
                target.input_width,
                target.output_width
            )));
        }
    }
    Ok(())
}

pub fn unusable_adapters(reason: &str) -> DecisionFailure {
    DecisionFailure::fatal_execution(&format!(
        "{DECISION_ADAPTERS_FILE_NAME} cannot be used: {reason}"
    ))
}

/// Uploads a decision folder's parsed add-on weights onto the GPU.
pub fn upload_decision_adapters(
    context: &MlxBindingsContext,
    decision_adapters: &DecisionAdapters,
) -> Result<LinearAdapters, MlxCError> {
    let adapter_weights: Vec<LinearAdapterWeights<'_>> = decision_adapters
        .adapters
        .iter()
        .map(|adapter| LinearAdapterWeights {
            target: &adapter.target,
            rank: adapter.rank,
            input_width: adapter.input_width,
            output_width: adapter.output_width,
            down_values: &adapter.down_values,
            up_values: &adapter.up_values,
        })
        .collect();
    LinearAdapters::upload(context, &adapter_weights)
}

#[cfg(test)]
#[path = "decision_adapters_tests.rs"]
mod tests;
