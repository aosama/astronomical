//! Command-line parser for `astronomical ngram <subcommand>`.

use std::ffi::OsString;

use ngram_database_contract::{CompileBudgetMode, NgramDaemonAction};

use crate::arguments::{UsageError, flag_value, set_flag_once, take_single_positional};

/// Parsed `astronomical ngram` request and output mode.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NgramArguments {
    pub model_id: Option<String>,
    pub action: NgramDaemonAction,
    pub output_json: bool,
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
    match subcommand {
        "create" => parse_create_subcommand(tail),
        "describe" => parse_flag_only_subcommand(tail, NgramDaemonAction::Describe),
        "select" => parse_flag_only_subcommand(tail, NgramDaemonAction::SelectAll),
        "refine" => parse_flag_only_subcommand(tail, NgramDaemonAction::ContinueRefinements),
        "sql" => parse_single_positional_subcommand(tail, "SQL", |statement| {
            NgramDaemonAction::ExecuteSql {
                statement,
                budget_mode: CompileBudgetMode::RunUntilComplete,
            }
        }),
        "probe" => parse_single_positional_subcommand(tail, "PHRASE", |phrase| {
            NgramDaemonAction::ProbePhrase { phrase }
        }),
        "ablate" => parse_single_positional_subcommand(tail, "QUESTION", |question| {
            NgramDaemonAction::Ablate {
                question,
                max_new_tokens: None,
            }
        }),
        "ask" => parse_single_positional_subcommand(tail, "QUESTION", |question| {
            NgramDaemonAction::Ask {
                question,
                max_new_tokens: None,
                enable_thinking: Some(false),
            }
        }),
        "insert" => parse_insert_subcommand(tail),
        "update" => parse_update_subcommand(tail),
        "delete" => parse_delete_subcommand(tail),
        other => Err(UsageError::UnknownNgramSubcommand(other.to_owned())),
    }
}

fn parse_create_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let mut source_model = None;
    let mut custom_name = None;
    let mut output_json = false;
    let mut index = 0;
    while index < tail.len() {
        let flag = tail[index].to_str().ok_or_else(|| {
            UsageError::UnknownArgument(tail[index].to_string_lossy().into_owned())
        })?;
        match flag {
            "--name" => {
                set_flag_once(
                    &mut custom_name,
                    "--name",
                    flag_value(tail, index + 1, "--name")?,
                )?;
                index += 2;
            }
            "--from" | "--model" => {
                set_flag_once(
                    &mut source_model,
                    "--from",
                    flag_value(tail, index + 1, "--from")?,
                )?;
                index += 2;
            }
            "--json" => {
                if output_json {
                    return Err(UsageError::RepeatedArgument("--json"));
                }
                output_json = true;
                index += 1;
            }
            other => return Err(UsageError::UnknownArgument(other.to_owned())),
        }
    }
    let custom_model_id = custom_name.ok_or(UsageError::MissingValue("--name"))?;
    Ok(NgramArguments {
        model_id: source_model,
        action: NgramDaemonAction::CreateCustomModel { custom_model_id },
        output_json,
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
        output_json,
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
        output_json,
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
        if arg == "--model" {
            let val = flag_value(tail, index + 1, "--model")?;
            set_flag_once(&mut model_id, "--model", val)?;
            index += 2;
            continue;
        }
        if arg == "--json" {
            if output_json {
                return Err(UsageError::RepeatedArgument("--json"));
            }
            output_json = true;
            index += 1;
            continue;
        }
        take_single_positional(&mut positional, arg, unknown_positional_argument)?;
        index += 1;
    }
    Ok((model_id, output_json, positional))
}

fn parse_insert_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let flags = collect_mutation_flags(tail)?;
    let entity = flags.entity.ok_or(UsageError::MissingValue("--entity"))?;
    let value = flags.value.ok_or(UsageError::MissingValue("--value"))?;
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
        action: NgramDaemonAction::ExecuteSql {
            statement,
            budget_mode: CompileBudgetMode::RunUntilComplete,
        },
        output_json: flags.output_json,
    })
}

fn parse_update_subcommand(tail: &[OsString]) -> Result<NgramArguments, UsageError> {
    let flags = collect_mutation_flags(tail)?;
    let value = flags.value.ok_or(UsageError::MissingValue("--value"))?;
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
        action: NgramDaemonAction::ExecuteSql {
            statement,
            budget_mode: CompileBudgetMode::RunUntilComplete,
        },
        output_json: flags.output_json,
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
        action: NgramDaemonAction::ExecuteSql {
            statement,
            budget_mode: CompileBudgetMode::RunUntilComplete,
        },
        output_json: flags.output_json,
    })
}

fn collect_mutation_flags(tail: &[OsString]) -> Result<MutationFlagAccumulator, UsageError> {
    let mut acc = MutationFlagAccumulator::default();
    let mut index = 0;
    while index < tail.len() {
        let flag = tail[index].to_str().ok_or_else(|| {
            UsageError::UnknownArgument(tail[index].to_string_lossy().into_owned())
        })?;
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
    if let Some(consumed) = try_apply_string_mutation_flag(acc, tail, index, flag)? {
        return Ok(consumed);
    }
    match flag {
        "--id" => {
            let raw_id = flag_value(tail, index + 1, "--id")?;
            let parsed = raw_id
                .parse::<u64>()
                .map_err(|_| UsageError::UnknownArgument(raw_id))?;
            set_flag_once(&mut acc.fact_id, "--id", parsed)?;
            Ok(2)
        }
        "--json" => {
            if acc.output_json {
                return Err(UsageError::RepeatedArgument("--json"));
            }
            acc.output_json = true;
            Ok(1)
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
    let target_slot = match flag {
        "--model" => &mut acc.model_id,
        "--entity" => &mut acc.entity,
        "--relation" => &mut acc.relation,
        "--value" => &mut acc.value,
        _ => return Ok(None),
    };
    let flag_name = match flag {
        "--model" => "--model",
        "--entity" => "--entity",
        "--relation" => "--relation",
        _ => "--value",
    };
    set_flag_once(
        target_slot,
        flag_name,
        flag_value(tail, index + 1, flag_name)?,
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

fn unknown_positional_argument(raw: &str) -> UsageError {
    UsageError::UnknownArgument(raw.to_owned())
}

fn escape_sql_literal(raw: &str) -> String {
    raw.replace('\'', "''")
}
