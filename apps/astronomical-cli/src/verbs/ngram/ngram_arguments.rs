//! Command-line parser for `astronomical ngram <subcommand>`.

use std::ffi::OsString;

use ngram_database_contract::{CompileBudgetMode, NgramDaemonAction};

use crate::arguments::{UsageError, flag_value, set_flag_once, take_single_positional};
use crate::verbs::ngram::ngram_refine_arguments::try_apply_common_model_or_json_flag;

/// Client-side status filter matching N-Gram Studio's `All / Ready / Needs Polish / Overwritten` tabs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NgramFactStatusFilter {
    #[default]
    All,
    Ready,
    NeedsPolish,
    Overwritten,
}

/// Client-side output and filtering options applied when formatting daemon responses.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct NgramDisplayOptions {
    pub output_json: bool,
    pub fact_id_filter: Option<u64>,
    pub fact_status_filter: NgramFactStatusFilter,
    pub fact_text_filter: Option<String>,
    pub show_fact_details: bool,
    pub modified_shards_only: bool,
}

/// Parsed `astronomical ngram` request and display options.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NgramArguments {
    pub model_id: Option<String>,
    pub action: NgramDaemonAction,
    pub display: NgramDisplayOptions,
}

#[derive(Default)]
struct MutationFlagAccumulator {
    model_id: Option<String>,
    entity: Option<String>,
    relation: Option<String>,
    value: Option<String>,
    fact_id: Option<u64>,
    output_json: bool,
}

/// Parses arguments following `astronomical ngram`.
pub fn parse_ngram_command(remaining_arguments: &[OsString]) -> Result<NgramArguments, UsageError> {
    let subcommand = remaining_arguments
        .first()
        .and_then(|arg| arg.to_str())
        .ok_or(UsageError::NgramSubcommandRequired)?;
    let tail = &remaining_arguments[1..];
    if let Some(parsed) = try_parse_read_subcommand(subcommand, tail)? {
        return Ok(parsed);
    }
    if let Some(parsed) = try_parse_probe_subcommand(subcommand, tail)? {
        return Ok(parsed);
    }
    parse_mutation_subcommand(subcommand, tail)
}

fn try_parse_read_subcommand(
    subcommand: &str,
    tail: &[OsString],
) -> Result<Option<NgramArguments>, UsageError> {
    let parsed = match subcommand {
        "models" => parse_models_subcommand(tail)?,
        "describe" => parse_flag_only_subcommand(tail, NgramDaemonAction::Describe)?,
        "facts" | "select" => parse_facts_subcommand(tail)?,
        "shards" => parse_shards_subcommand(tail)?,
        "row" => parse_row_subcommand(tail)?,
        _ => return Ok(None),
    };
    Ok(Some(parsed))
}

fn try_parse_probe_subcommand(
    subcommand: &str,
    tail: &[OsString],
) -> Result<Option<NgramArguments>, UsageError> {
    let parsed = match subcommand {
        "probe" | "inspect" => {
            parse_single_positional_subcommand(tail, "PHRASE", build_probe_action)?
        }
        "ablate" | "compare" => parse_ablate_subcommand(tail)?,
        "ask" | "test" => parse_ask_subcommand(tail)?,
        _ => return Ok(None),
    };
    Ok(Some(parsed))
}

fn parse_mutation_subcommand(
    subcommand: &str,
    tail: &[OsString],
) -> Result<NgramArguments, UsageError> {
    match subcommand {
        "create" => parse_create_subcommand(tail),
        "refine" | "finish" => {
            crate::verbs::ngram::ngram_refine_arguments::parse_refine_subcommand(tail)
        }
        "sql" => parse_single_positional_subcommand(tail, "SQL", build_sql_action),
        "insert" | "teach" => parse_insert_subcommand(tail),
        "update" => parse_update_subcommand(tail),
        "delete" => parse_delete_subcommand(tail),
        other => Err(UsageError::UnknownNgramSubcommand(other.to_owned())),
    }
}

fn build_sql_action(statement: String) -> NgramDaemonAction {
    NgramDaemonAction::ExecuteSql {
        statement,
        budget_mode: CompileBudgetMode::RunUntilComplete,
    }
}

fn build_probe_action(phrase: String) -> NgramDaemonAction {
    NgramDaemonAction::ProbePhrase { phrase }
}

fn parse_models_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut output_json = false;
    for arg in tail {
        if arg == "--json" {
            set_bool_flag_once(&mut output_json, "--json")?;
        } else {
            return Err(UsageError::UnknownArgument(
                arg.to_string_lossy().into_owned(),
            ));
        }
    }
    Ok(NgramArguments {
        model_id: None,
        action: NgramDaemonAction::ListModels,
        display: NgramDisplayOptions {
            output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_create_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut source_model = None;
    let mut custom_name = None;
    let mut output_json = false;
    let mut index = 0;
    while index < tail.len() {
        let flag = arg_to_str(tail, index)?;
        match flag {
            "--name" => {
                let value = flag_value(tail, index + 1, "--name")?;
                set_flag_once(&mut custom_name, "--name", value)?;
                index += 2;
            }
            "--from" | "--model" => {
                let value = flag_value(tail, index + 1, "--from")?;
                set_flag_once(&mut source_model, "--from", value)?;
                index += 2;
            }
            "--json" => {
                set_bool_flag_once(&mut output_json, "--json")?;
                index += 1;
            }
            other => return Err(UsageError::UnknownArgument(other.to_owned())),
        }
    }
    let custom_model_id = custom_name.ok_or(UsageError::MissingValue("--name"))?;
    Ok(NgramArguments {
        model_id: source_model,
        action: NgramDaemonAction::CreateCustomModel { custom_model_id },
        display: NgramDisplayOptions {
            output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_flag_only_subcommand(
    tail: &[OsString],
    action: NgramDaemonAction,
) -> Result<NgramArguments, UsageError> {
    let (model_id, output_json, positional) = parse_common_flags_and_optional_positional(tail)?;
    if let Some(unexpected) = positional {
        return Err(UsageError::UnknownArgument(unexpected));
    }
    Ok(NgramArguments {
        model_id,
        action,
        display: NgramDisplayOptions {
            output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_facts_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut model_id = None;
    let mut display = NgramDisplayOptions::default();
    let mut status_seen = false;
    let mut index = 0;
    while index < tail.len() {
        let flag = arg_to_str(tail, index)?;
        index += apply_facts_flag(
            &mut model_id,
            &mut display,
            &mut status_seen,
            tail,
            index,
            flag,
        )?;
    }
    if display.fact_id_filter.is_some() {
        display.show_fact_details = true;
    }
    Ok(NgramArguments {
        model_id,
        action: NgramDaemonAction::SelectAll,
        display,
    })
}

fn apply_facts_flag(
    model_id: &mut Option<String>,
    display: &mut NgramDisplayOptions,
    status_seen: &mut bool,
    tail: &[OsString],
    index: usize,
    flag: &str,
) -> Result<usize, UsageError> {
    if let Some(consumed) = apply_facts_bool_flag(display, flag)? {
        return Ok(consumed);
    }
    apply_facts_value_flag(model_id, display, status_seen, tail, index, flag)
}

fn apply_facts_bool_flag(
    display: &mut NgramDisplayOptions,
    flag: &str,
) -> Result<Option<usize>, UsageError> {
    match flag {
        "--details" => {
            set_bool_flag_once(&mut display.show_fact_details, "--details")?;
            Ok(Some(1))
        }
        "--json" => {
            set_bool_flag_once(&mut display.output_json, "--json")?;
            Ok(Some(1))
        }
        _ => Ok(None),
    }
}

fn apply_facts_value_flag(
    model_id: &mut Option<String>,
    display: &mut NgramDisplayOptions,
    status_seen: &mut bool,
    tail: &[OsString],
    index: usize,
    flag: &str,
) -> Result<usize, UsageError> {
    match flag {
        "--model" => {
            set_flag_once(model_id, "--model", flag_value(tail, index + 1, "--model")?)?;
            Ok(2)
        }
        "--id" => {
            let parsed = parse_u64_flag(tail, index + 1, "--id")?;
            set_flag_once(&mut display.fact_id_filter, "--id", parsed)?;
            Ok(2)
        }
        "--status" => {
            set_bool_flag_once(status_seen, "--status")?;
            let raw = flag_value(tail, index + 1, "--status")?;
            display.fact_status_filter = parse_status_filter(&raw)?;
            Ok(2)
        }
        "--filter" => {
            let query = flag_value(tail, index + 1, "--filter")?;
            set_flag_once(&mut display.fact_text_filter, "--filter", query)?;
            Ok(2)
        }
        other => Err(UsageError::UnknownArgument(other.to_owned())),
    }
}

fn parse_status_filter(raw: &str) -> Result<NgramFactStatusFilter, UsageError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "all" => Ok(NgramFactStatusFilter::All),
        "ready" | "locked" => Ok(NgramFactStatusFilter::Ready),
        "needs-polish" | "needspolish" | "needs_polish" | "partial" | "finishing" | "refining" => {
            Ok(NgramFactStatusFilter::NeedsPolish)
        }
        "overwritten" | "changed" | "mismatch" => Ok(NgramFactStatusFilter::Overwritten),
        _ => Err(UsageError::UnknownArgument(raw.to_owned())),
    }
}

fn parse_shards_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut model_id = None;
    let mut display = NgramDisplayOptions::default();
    let mut index = 0;
    while index < tail.len() {
        let flag = arg_to_str(tail, index)?;
        if let Some(consumed) = try_apply_common_model_or_json_flag(
            &mut model_id,
            &mut display.output_json,
            tail,
            index,
            flag,
        )? {
            index += consumed;
            continue;
        }
        match flag {
            "--modified-only" | "--edited-only" => {
                set_bool_flag_once(&mut display.modified_shards_only, "--modified-only")?;
                index += 1;
            }
            other => return Err(UsageError::UnknownArgument(other.to_owned())),
        }
    }
    Ok(NgramArguments {
        model_id,
        action: NgramDaemonAction::ListShards,
        display,
    })
}

fn parse_row_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let (model_id, output_json, positional) = parse_common_flags_and_optional_positional(tail)?;
    let raw_row_id = positional.ok_or(UsageError::MissingValue("ROW_ID"))?;
    let global_row_id = raw_row_id
        .parse::<u64>()
        .map_err(|_| UsageError::UnknownArgument(raw_row_id))?;
    Ok(NgramArguments {
        model_id,
        action: NgramDaemonAction::InspectRow { global_row_id },
        display: NgramDisplayOptions {
            output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_ask_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut model_id = None;
    let mut output_json = false;
    let mut enable_thinking = false;
    let mut max_new_tokens = None;
    let mut question = None;
    let mut index = 0;
    while index < tail.len() {
        let arg = &tail[index];
        if let Some(flag) = arg.to_str() {
            if let Some(consumed) = try_apply_common_model_or_json_flag(
                &mut model_id,
                &mut output_json,
                tail,
                index,
                flag,
            )? {
                index += consumed;
                continue;
            }
            match flag {
                "--thinking" => {
                    set_bool_flag_once(&mut enable_thinking, "--thinking")?;
                    index += 1;
                    continue;
                }
                "--max-tokens" => {
                    let parsed = parse_usize_flag(tail, index + 1, "--max-tokens")?;
                    set_flag_once(&mut max_new_tokens, "--max-tokens", parsed)?;
                    index += 2;
                    continue;
                }
                _ => {}
            }
        }
        take_single_positional(&mut question, arg, unknown_positional_argument)?;
        index += 1;
    }
    let required_question = question.ok_or(UsageError::MissingValue("QUESTION"))?;
    Ok(NgramArguments {
        model_id,
        action: NgramDaemonAction::Ask {
            question: required_question,
            max_new_tokens,
            enable_thinking: Some(enable_thinking),
        },
        display: NgramDisplayOptions {
            output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_ablate_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut model_id = None;
    let mut output_json = false;
    let mut max_new_tokens = None;
    let mut question = None;
    let mut index = 0;
    while index < tail.len() {
        let arg = &tail[index];
        if let Some(flag) = arg.to_str() {
            if let Some(consumed) = try_apply_common_model_or_json_flag(
                &mut model_id,
                &mut output_json,
                tail,
                index,
                flag,
            )? {
                index += consumed;
                continue;
            }
            if flag == "--max-tokens" {
                let parsed = parse_usize_flag(tail, index + 1, "--max-tokens")?;
                set_flag_once(&mut max_new_tokens, "--max-tokens", parsed)?;
                index += 2;
                continue;
            }
        }
        take_single_positional(&mut question, arg, unknown_positional_argument)?;
        index += 1;
    }
    let required_question = question.ok_or(UsageError::MissingValue("QUESTION"))?;
    Ok(NgramArguments {
        model_id,
        action: NgramDaemonAction::Ablate {
            question: required_question,
            max_new_tokens,
        },
        display: NgramDisplayOptions {
            output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_single_positional_subcommand(
    tail: &[OsString],
    missing_label: &'static str,
    build_action: fn(String) -> NgramDaemonAction,
) -> Result<NgramArguments, UsageError> {
    let (model_id, output_json, positional) = parse_common_flags_and_optional_positional(tail)?;
    let required_text = positional.ok_or(UsageError::MissingValue(missing_label))?;
    Ok(NgramArguments {
        model_id,
        action: build_action(required_text),
        display: NgramDisplayOptions {
            output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_common_flags_and_optional_positional(
    tail: &[OsString],
) -> Result<(Option<String>, bool, Option<String>), UsageError> {
    let mut model_id = None;
    let mut output_json = false;
    let mut positional = None;
    let mut index = 0;
    while index < tail.len() {
        let arg = &tail[index];
        if let Some(flag) = arg.to_str()
            && let Some(consumed) = try_apply_common_model_or_json_flag(
                &mut model_id,
                &mut output_json,
                tail,
                index,
                flag,
            )?
        {
            index += consumed;
            continue;
        }
        take_single_positional(&mut positional, arg, unknown_positional_argument)?;
        index += 1;
    }
    Ok((model_id, output_json, positional))
}

fn parse_insert_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let flags = collect_mutation_flags(tail)?;
    let entity = flags
        .entity
        .ok_or(UsageError::MissingValue("--entity or --phrase"))?;
    let value = flags
        .value
        .ok_or(UsageError::MissingValue("--value or --fact"))?;
    let statement = match flags.relation {
        Some(relation) => format!(
            "INSERT INTO ngram (entity, relation, value) VALUES ('{}', '{}', '{}')",
            escape_sql_literal(&entity),
            escape_sql_literal(&relation),
            escape_sql_literal(&value)
        ),
        None => format!(
            "INSERT INTO ngram (phrase, fact_text) VALUES ('{}', '{}')",
            escape_sql_literal(&entity),
            escape_sql_literal(&value)
        ),
    };
    Ok(NgramArguments {
        model_id: flags.model_id,
        action: build_sql_action(statement),
        display: NgramDisplayOptions {
            output_json: flags.output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_update_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let flags = collect_mutation_flags(tail)?;
    let value = flags
        .value
        .ok_or(UsageError::MissingValue("--value or --fact"))?;
    let where_sql = build_where_clause_sql(
        flags.fact_id,
        flags.entity.as_deref(),
        flags.relation.as_deref(),
    )?;
    let statement = format!(
        "UPDATE ngram SET value = '{}' WHERE {where_sql}",
        escape_sql_literal(&value)
    );
    Ok(NgramArguments {
        model_id: flags.model_id,
        action: build_sql_action(statement),
        display: NgramDisplayOptions {
            output_json: flags.output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn parse_delete_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let flags = collect_mutation_flags(tail)?;
    let where_sql = build_where_clause_sql(
        flags.fact_id,
        flags.entity.as_deref(),
        flags.relation.as_deref(),
    )?;
    let statement = format!("DELETE FROM ngram WHERE {where_sql}");
    Ok(NgramArguments {
        model_id: flags.model_id,
        action: build_sql_action(statement),
        display: NgramDisplayOptions {
            output_json: flags.output_json,
            ..NgramDisplayOptions::default()
        },
    })
}

fn collect_mutation_flags(tail: &[OsString]) -> Result<MutationFlagAccumulator, UsageError> {
    let mut acc = MutationFlagAccumulator::default();
    let mut index = 0;
    while index < tail.len() {
        let flag = arg_to_str(tail, index)?;
        index += apply_single_mutation_flag(&mut acc, tail, index, flag)?;
    }
    Ok(acc)
}

fn apply_single_mutation_flag(
    acc: &mut MutationFlagAccumulator,
    tail: &[OsString],
    index: usize,
    flag: &str,
) -> Result<usize, UsageError> {
    if let Some(consumed) = try_apply_common_model_or_json_flag(
        &mut acc.model_id,
        &mut acc.output_json,
        tail,
        index,
        flag,
    )? {
        return Ok(consumed);
    }
    if let Some(consumed) = try_apply_string_mutation_flag(acc, tail, index, flag)? {
        return Ok(consumed);
    }
    match flag {
        "--id" => {
            let parsed = parse_u64_flag(tail, index + 1, "--id")?;
            set_flag_once(&mut acc.fact_id, "--id", parsed)?;
            Ok(2)
        }
        other => Err(UsageError::UnknownArgument(other.to_owned())),
    }
}

fn try_apply_string_mutation_flag(
    acc: &mut MutationFlagAccumulator,
    tail: &[OsString],
    index: usize,
    flag: &str,
) -> Result<Option<usize>, UsageError> {
    let (target_slot, canonical_flag) = match flag {
        "--entity" | "--phrase" => (&mut acc.entity, "--entity"),
        "--relation" => (&mut acc.relation, "--relation"),
        "--value" | "--fact" => (&mut acc.value, "--value"),
        _ => return Ok(None),
    };
    set_flag_once(
        target_slot,
        canonical_flag,
        flag_value(tail, index + 1, canonical_flag)?,
    )?;
    Ok(Some(2))
}

fn build_where_clause_sql(
    fact_id: Option<u64>,
    entity: Option<&str>,
    relation: Option<&str>,
) -> Result<String, UsageError> {
    let mut predicates = Vec::new();
    if let Some(id) = fact_id {
        predicates.push(format!("id = {id}"));
    }
    if let Some(ent) = entity {
        predicates.push(format!("entity = '{}'", escape_sql_literal(ent)));
    }
    if let Some(rel) = relation {
        predicates.push(format!("relation = '{}'", escape_sql_literal(rel)));
    }
    if predicates.is_empty() {
        return Err(UsageError::MissingValue("--id or --entity"));
    }
    Ok(predicates.join(" AND "))
}

pub(crate) fn arg_to_str(tail: &[OsString], index: usize) -> Result<&str, UsageError> {
    tail[index]
        .to_str()
        .ok_or_else(|| UsageError::UnknownArgument(tail[index].to_string_lossy().into_owned()))
}

pub(crate) fn set_bool_flag_once(
    slot: &mut bool,
    flag_name: &'static str,
) -> Result<(), UsageError> {
    if *slot {
        return Err(UsageError::RepeatedArgument(flag_name));
    }
    *slot = true;
    Ok(())
}

pub(crate) fn parse_u64_flag(
    tail: &[OsString],
    value_index: usize,
    flag_name: &'static str,
) -> Result<u64, UsageError> {
    let raw = flag_value(tail, value_index, flag_name)?;
    raw.parse::<u64>()
        .map_err(|_| UsageError::UnknownArgument(raw))
}

pub(crate) fn parse_usize_flag(
    tail: &[OsString],
    value_index: usize,
    flag_name: &'static str,
) -> Result<usize, UsageError> {
    let raw = flag_value(tail, value_index, flag_name)?;
    let parsed = raw
        .parse::<usize>()
        .map_err(|_| UsageError::UnknownArgument(raw.clone()))?;
    if parsed == 0 {
        return Err(UsageError::UnknownArgument(raw));
    }
    Ok(parsed)
}

fn unknown_positional_argument(raw: &str) -> UsageError {
    UsageError::UnknownArgument(raw.to_owned())
}

fn escape_sql_literal(raw: &str) -> String {
    raw.replace('\'', "''")
}
