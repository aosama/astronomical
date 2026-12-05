//! The reference set: the models and memory limits every release is measured
//! at, read from `registry/release_speed/reference_set.json`. Keeping it in a
//! reviewed file, not on a command line, is what makes one release's figures
//! comparable with the last: the same cases, every time.
//!
//! The file is the one place that says which memory limits a model is
//! reported under. Each model lists its limits and, when it skips any, why:
//! nobody adds a case to fill a column of the release grid, and the grid
//! shows a limit a model does not list as "not reported" instead of a figure
//! nobody would use. A limit must be a rung of the file's own memory ladder,
//! so an odd step such as 12 or 14 GB is refused when the file is read.

use std::path::Path;

use serde::Deserialize;

use crate::release_speed::speed_ledger::{LEDGER_DIRECTORY, REFERENCE_SET_FILE_NAME};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceSetFile {
    /// The only memory limits a case may be served under, in GB of 2^30
    /// bytes: whole Mac-sized steps, each half of a common Mac.
    memory_ladder_gb: Vec<u64>,
    models: Vec<ReferenceModel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceModel {
    model_id: String,
    /// The ladder rungs this model is reported under; no other rung is
    /// measured or published for it.
    memory_limits_gb: Vec<u64>,
    /// Whether it is also reported with the Mac's own memory, the grid's
    /// "No memory limit" column.
    with_this_macs_own_memory: bool,
    /// Tokens of the long prompts, when not the usual 5,000: a model that
    /// reads a prompt slowly (a dense 27B reads 250 to 300 tokens a second)
    /// is measured on a shorter one, so a release's measuring stays short.
    #[serde(default)]
    long_prompt_tokens: Option<u32>,
    /// What the model stands for, so nobody drops it without knowing.
    why: String,
    /// Why the limits it skips are skipped; required when it skips any, so
    /// the next reader does not take a missing limit for an oversight.
    #[serde(default)]
    why_no_other_limit: Option<String>,
}

/// One model under one memory limit: what a release measures and reports.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceCase {
    pub model_id: String,
    /// The memory limit to serve the model under, in GB of 2^30 bytes; `None`
    /// is the Mac's own limit.
    pub maximum_mlx_memory_gb: Option<u64>,
    pub long_prompt_tokens: Option<u32>,
    pub why: String,
}

pub fn load_reference_set(repository_root: &Path) -> Result<Vec<ReferenceCase>, String> {
    let reference_set_file = repository_root
        .join(LEDGER_DIRECTORY)
        .join(REFERENCE_SET_FILE_NAME);
    let reference_set_text =
        std::fs::read_to_string(&reference_set_file).map_err(|read_error| {
            format!(
                "could not read {}: {read_error}",
                reference_set_file.display()
            )
        })?;
    parse_reference_set(&reference_set_text)
}

/// The cases in the file's order: each model's limits as listed, then the
/// Mac's own memory. Refuses a set that would make one release's table
/// quietly different from the next, or leave a reader guessing.
pub fn parse_reference_set(reference_set_text: &str) -> Result<Vec<ReferenceCase>, String> {
    let reference_set: ReferenceSetFile = serde_json::from_str(reference_set_text)
        .map_err(|parse_error| format!("the reference set is not valid: {parse_error}"))?;
    if reference_set.models.is_empty() {
        return Err("the reference set lists no models".to_owned());
    }
    let mut reference_cases = Vec::new();
    for (model_index, reference_model) in reference_set.models.iter().enumerate() {
        let is_repeated = reference_set.models[..model_index]
            .iter()
            .any(|earlier_model| earlier_model.model_id == reference_model.model_id);
        if is_repeated {
            return Err(format!(
                "the reference set lists {} twice",
                reference_model.model_id
            ));
        }
        refuse_unclear_limits(reference_model, &reference_set.memory_ladder_gb)?;
        reference_cases.extend(cases_of(reference_model));
    }
    Ok(reference_cases)
}

fn refuse_unclear_limits(
    reference_model: &ReferenceModel,
    memory_ladder_gb: &[u64],
) -> Result<(), String> {
    let model_id = &reference_model.model_id;
    let memory_limits_gb = &reference_model.memory_limits_gb;
    if memory_limits_gb.is_empty() && !reference_model.with_this_macs_own_memory {
        return Err(format!(
            "the reference set reports {model_id} under no memory at all"
        ));
    }
    for (limit_index, memory_limit_gb) in memory_limits_gb.iter().enumerate() {
        if !memory_ladder_gb.contains(memory_limit_gb) {
            return Err(format!(
                "the reference set lists {model_id} at {memory_limit_gb} GB, which is not on the memory ladder {memory_ladder_gb:?}"
            ));
        }
        if memory_limits_gb[..limit_index].contains(memory_limit_gb) {
            return Err(format!(
                "the reference set lists {model_id} at {memory_limit_gb} GB twice"
            ));
        }
    }
    let skips_a_limit = memory_limits_gb.len() < memory_ladder_gb.len()
        || !reference_model.with_this_macs_own_memory;
    let says_why = reference_model
        .why_no_other_limit
        .as_deref()
        .is_some_and(|reason| !reason.trim().is_empty());
    match (skips_a_limit, says_why) {
        (true, false) => Err(format!(
            "the reference set skips a memory limit for {model_id} without saying why in why_no_other_limit"
        )),
        (false, true) => Err(format!(
            "the reference set gives why_no_other_limit for {model_id}, which skips no limit"
        )),
        _ => Ok(()),
    }
}

fn cases_of(reference_model: &ReferenceModel) -> Vec<ReferenceCase> {
    let mut served_memory_limits: Vec<Option<u64>> = reference_model
        .memory_limits_gb
        .iter()
        .copied()
        .map(Some)
        .collect();
    if reference_model.with_this_macs_own_memory {
        served_memory_limits.push(None);
    }
    let mut model_cases = Vec::new();
    for maximum_mlx_memory_gb in served_memory_limits {
        model_cases.push(ReferenceCase {
            model_id: reference_model.model_id.clone(),
            maximum_mlx_memory_gb,
            long_prompt_tokens: reference_model.long_prompt_tokens,
            why: reference_model.why.clone(),
        });
    }
    model_cases
}

#[cfg(test)]
#[path = "reference_set_tests.rs"]
mod reference_set_tests;
