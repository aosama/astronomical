//! Flag parser for `astronomical ngram refine` / `finish` supporting bounded batch caps
//! (`--limit N`), single-fact targeting (`--id FACT_ID`), and explicit full-backlog runs (`--all`).

use std::ffi::OsString;

use ngram_database_contract::{DEFAULT_MAX_REFINE_PHRASE_GROUPS, NgramDaemonAction};

use crate::arguments::{UsageError, flag_value, set_flag_once};
use crate::verbs::ngram::ngram_arguments::{
    NgramArguments, NgramDisplayOptions, arg_to_str, parse_u64_flag, parse_usize_flag,
    set_bool_flag_once,
};

pub(crate) fn try_apply_common_model_or_json_flag(
    model_id: &mut Option<String>,
    output_json: &mut bool,
    tail: &[OsString],
    index: usize,
    flag: &str,
) -> Result<Option<usize>, UsageError> {
    match flag {
        "--model" => {
            set_flag_once(model_id, "--model", flag_value(tail, index + 1, "--model")?)?;
            Ok(Some(2))
        }
        "--json" => {
            set_bool_flag_once(output_json, "--json")?;
            Ok(Some(1))
        }
        _ => Ok(None),
    }
}

#[derive(Default)]
struct RefineFlags {
    model_id: Option<String>,
    fact_id: Option<u64>,
    limit: Option<usize>,
    refine_all: bool,
    output_json: bool,
}

pub(crate) fn parse_refine_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut flags = RefineFlags::default();
    let mut index = 0;
    while index < tail.len() {
        let flag = arg_to_str(tail, index)?;
        index += apply_refine_flag(&mut flags, tail, index, flag)?;
    }
    if flags.refine_all && flags.limit.is_some() {
        return Err(UsageError::ConflictingFlags("--all", "--limit"));
    }
    if flags.refine_all && flags.fact_id.is_some() {
        return Err(UsageError::ConflictingFlags("--all", "--id"));
    }
    if flags.fact_id.is_some() && flags.limit.is_some() {
        return Err(UsageError::ConflictingFlags("--id", "--limit"));
    }
    let max_phrase_groups = if flags.refine_all || flags.fact_id.is_some() {
        None
    } else {
        Some(flags.limit.unwrap_or(DEFAULT_MAX_REFINE_PHRASE_GROUPS))
    };
    Ok(NgramArguments {
        model_id: flags.model_id,
        action: NgramDaemonAction::ContinueRefinements {
            fact_id: flags.fact_id,
            max_phrase_groups,
        },
        display: NgramDisplayOptions {
            output_json: flags.output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn apply_refine_flag(
    flags: &mut RefineFlags,
    tail: &[OsString],
    index: usize,
    flag: &str,
) -> Result<usize, UsageError> {
    if let Some(consumed) = try_apply_common_model_or_json_flag(
        &mut flags.model_id,
        &mut flags.output_json,
        tail,
        index,
        flag,
    )? {
        return Ok(consumed);
    }
    match flag {
        "--id" => {
            let parsed = parse_u64_flag(tail, index + 1, "--id")?;
            set_flag_once(&mut flags.fact_id, "--id", parsed)?;
            Ok(2)
        }
        "--limit" => {
            let parsed = parse_usize_flag(tail, index + 1, "--limit")?;
            set_flag_once(&mut flags.limit, "--limit", parsed)?;
            Ok(2)
        }
        "--all" => {
            set_bool_flag_once(&mut flags.refine_all, "--all")?;
            Ok(1)
        }
        other => Err(UsageError::UnknownArgument(other.to_owned())),
    }
}
