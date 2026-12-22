//! Shared flag-value, single-assignment, seed, and positional argument helpers
//! reused across top-level and sub-verb CLI parsers.

use std::ffi::OsString;

use super::UsageError;

/// Reads the strict UTF-8 value at `value_index` following a value-taking flag.
/// Missing, non-UTF-8, empty, or flag-shaped values all surface `MissingValue`.
pub(crate) fn flag_value(
    remaining_arguments: &[OsString],
    value_index: usize,
    flag_name: &'static str,
) -> Result<String, UsageError> {
    let raw_value = remaining_arguments
        .get(value_index)
        .ok_or(UsageError::MissingValue(flag_name))?
        .to_str()
        .ok_or(UsageError::MissingValue(flag_name))?;
    if raw_value.is_empty() || raw_value.starts_with('-') {
        return Err(UsageError::MissingValue(flag_name));
    }
    Ok(raw_value.to_owned())
}

/// Iterator-driven counterpart to [`flag_value`] for sub-verb parsers (`vision`,
/// `decision`) that accept lossy UTF-8 argument text.
pub(crate) fn next_lossy_flag_value(
    next_argument: Option<&OsString>,
    flag_name: &'static str,
) -> Result<String, UsageError> {
    let Some(next_argument) = next_argument else {
        return Err(UsageError::MissingValue(flag_name));
    };
    let value_text = next_argument.to_string_lossy().into_owned();
    if value_text.is_empty() || value_text.starts_with('-') {
        return Err(UsageError::MissingValue(flag_name));
    }
    Ok(value_text)
}

/// Assigns `slot` once, rejecting duplicate occurrences of `flag_name`.
pub(crate) fn set_flag_once<Value>(
    slot: &mut Option<Value>,
    flag_name: &'static str,
    assigned_value: Value,
) -> Result<(), UsageError> {
    if slot.is_some() {
        return Err(UsageError::RepeatedArgument(flag_name));
    }
    *slot = Some(assigned_value);
    Ok(())
}

/// Parses `--seed` as an unsigned 64-bit integer.
pub(crate) fn parse_seed_flag(raw_seed: &str) -> Result<u64, UsageError> {
    raw_seed
        .parse::<u64>()
        .map_err(|_parse_error| UsageError::InvalidSeed(raw_seed.to_owned()))
}

/// Consumes a single UTF-8 positional argument into `slot`, rejecting leading
/// `-` flags, invalid UTF-8, or a second positional value.
pub(crate) fn take_single_positional(
    slot: &mut Option<String>,
    argument: &OsString,
    on_duplicate_positional: impl FnOnce(&str) -> UsageError,
) -> Result<(), UsageError> {
    let lossy_argument = argument.to_string_lossy();
    if lossy_argument.starts_with('-') {
        return Err(UsageError::UnknownArgument(lossy_argument.into_owned()));
    }
    if slot.is_some() {
        return Err(on_duplicate_positional(&lossy_argument));
    }
    let Some(valid_utf8_text) = argument.to_str() else {
        return Err(UsageError::UnknownArgument(lossy_argument.into_owned()));
    };
    *slot = Some(valid_utf8_text.to_owned());
    Ok(())
}

#[cfg(test)]
#[path = "flag_parsing_tests.rs"]
mod tests;
