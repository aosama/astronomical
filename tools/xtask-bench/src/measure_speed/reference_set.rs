//! The reference set: the models and memory limits every release is measured
//! at, read from `registry/release_speed/reference_set.json`. Keeping it in a
//! reviewed file, not on a command line, is what makes one release's figures
//! comparable with the last: the same cases, every time.
//!
//! The file is the one place that says which memory limits a model is
//! reported under, and it says it with two facts so nobody has to guess:
//! - `memory_ladder_gb`, the only limits anything is measured under. It ends
//!   at 32 GB: no case runs with the measuring Mac's own memory, which would
//!   be a different figure on every Mac.
//! - each model's `smallest_memory_limit_gb`, the smallest rung it is worth
//!   using under, with `why_not_under_less` when that is not the ladder's
//!   first rung.
//!
//! A model's cases are the rungs from its smallest up. Where it stops is not
//! written here because it is not a decision: once a rung holds the whole
//! model in memory, more memory changes nothing, so the measuring stops there
//! (`measurement_cases::smaller_limit_holding_the_whole_model`) and the
//! release grid points the larger limits at that rung.

use std::path::Path;

use serde::Deserialize;

use crate::release_speed::speed_ledger::{LEDGER_DIRECTORY, REFERENCE_SET_FILE_NAME};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceSetFile {
    /// The only memory limits a case may be served under, in GB of 2^30
    /// bytes, smallest first: whole Mac-sized steps, each half of a common
    /// Mac.
    memory_ladder_gb: Vec<u64>,
    models: Vec<ReferenceModel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceModel {
    model_id: String,
    /// The smallest ladder rung this model is reported under; no smaller
    /// rung is measured or published for it.
    smallest_memory_limit_gb: u64,
    /// Tokens of the long prompts, when not the usual 5,000: a model that
    /// reads a prompt slowly (a dense 27B reads 250 to 300 tokens a second)
    /// is measured on a shorter one, so a release's measuring stays short.
    #[serde(default)]
    long_prompt_tokens: Option<u32>,
    /// What the model stands for, so nobody drops it without knowing.
    why: String,
    /// Why the smaller rungs are left out; required when there are any, so
    /// the next reader does not take a missing limit for an oversight.
    #[serde(default)]
    why_not_under_less: Option<String>,
}

/// The reference set as the release tools use it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceSet {
    /// Every memory limit a case may be served under, smallest first: the
    /// columns of any table of the set.
    pub memory_ladder_gb: Vec<u64>,
    /// The cases in the file's order of models, each model's rungs from its
    /// smallest up: the order that lets measuring stop at the first rung
    /// that holds the whole model.
    pub cases: Vec<ReferenceCase>,
}

/// One model under one memory limit: what a release measures and reports.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceCase {
    pub model_id: String,
    /// The memory limit to serve the model under, in GB of 2^30 bytes. The
    /// reference set always names one; `None`, the Mac's own limit, remains
    /// only so a case compares with the ledgers that recorded it before the
    /// ladder ended at 32 GB.
    pub maximum_mlx_memory_gb: Option<u64>,
    pub long_prompt_tokens: Option<u32>,
    pub why: String,
}

pub fn load_reference_set(repository_root: &Path) -> Result<ReferenceSet, String> {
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

/// Refuses a set that would make one release's table quietly different from
/// the next, or leave a reader guessing.
pub fn parse_reference_set(reference_set_text: &str) -> Result<ReferenceSet, String> {
    let reference_set: ReferenceSetFile = serde_json::from_str(reference_set_text)
        .map_err(|parse_error| format!("the reference set is not valid: {parse_error}"))?;
    if reference_set.models.is_empty() {
        return Err("the reference set lists no models".to_owned());
    }
    let memory_ladder_gb = &reference_set.memory_ladder_gb;
    if memory_ladder_gb.is_empty()
        || !memory_ladder_gb.is_sorted_by(|smaller, larger| smaller < larger)
    {
        return Err(format!(
            "the reference set's memory ladder {memory_ladder_gb:?} must list its limits once each, smallest first"
        ));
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
        refuse_unclear_smallest_limit(reference_model, memory_ladder_gb)?;
        reference_cases.extend(cases_of(reference_model, memory_ladder_gb));
    }
    Ok(ReferenceSet {
        memory_ladder_gb: reference_set.memory_ladder_gb,
        cases: reference_cases,
    })
}

fn refuse_unclear_smallest_limit(
    reference_model: &ReferenceModel,
    memory_ladder_gb: &[u64],
) -> Result<(), String> {
    let model_id = &reference_model.model_id;
    let smallest_memory_limit_gb = reference_model.smallest_memory_limit_gb;
    if !memory_ladder_gb.contains(&smallest_memory_limit_gb) {
        return Err(format!(
            "the reference set starts {model_id} at {smallest_memory_limit_gb} GB, which is not on the memory ladder {memory_ladder_gb:?}"
        ));
    }
    let leaves_out_a_smaller_limit = memory_ladder_gb.first() != Some(&smallest_memory_limit_gb);
    let says_why = reference_model
        .why_not_under_less
        .as_deref()
        .is_some_and(|reason| !reason.trim().is_empty());
    match (leaves_out_a_smaller_limit, says_why) {
        (true, false) => Err(format!(
            "the reference set starts {model_id} above the ladder's first limit without saying why in why_not_under_less"
        )),
        (false, true) => Err(format!(
            "the reference set gives why_not_under_less for {model_id}, which starts at the ladder's first limit"
        )),
        _ => Ok(()),
    }
}

fn cases_of(reference_model: &ReferenceModel, memory_ladder_gb: &[u64]) -> Vec<ReferenceCase> {
    let mut model_cases = Vec::new();
    for memory_limit_gb in memory_ladder_gb {
        if *memory_limit_gb >= reference_model.smallest_memory_limit_gb {
            model_cases.push(ReferenceCase {
                model_id: reference_model.model_id.clone(),
                maximum_mlx_memory_gb: Some(*memory_limit_gb),
                long_prompt_tokens: reference_model.long_prompt_tokens,
                why: reference_model.why.clone(),
            });
        }
    }
    model_cases
}

#[cfg(test)]
#[path = "reference_set_tests.rs"]
mod reference_set_tests;
