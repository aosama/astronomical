//! `astronomical embed TEXT | --file PATH [--model MODEL_ID]`, kept beside
//! the command tree so `arguments.rs` stays a dispatcher of verbs.

use std::{ffi::OsString, path::PathBuf};

use super::{UsageError, flag_value, set_flag_once, take_single_positional};
use crate::verbs::embed::EmbedArguments;

pub(super) fn parse_embed_arguments(
    remaining_arguments: &[OsString],
) -> Result<EmbedArguments, UsageError> {
    let mut text = None;
    let mut file_path = None;
    let mut model_id = None;
    let mut argument_index = 0;
    while argument_index < remaining_arguments.len() {
        let argument = &remaining_arguments[argument_index];
        if argument == "--model" {
            let requested_model = flag_value(remaining_arguments, argument_index + 1, "--model")?;
            set_flag_once(&mut model_id, "--model", requested_model)?;
            argument_index += 2;
            continue;
        }
        if argument == "--file" {
            let file_value = flag_value(remaining_arguments, argument_index + 1, "--file")?;
            set_flag_once(&mut file_path, "--file", PathBuf::from(file_value))?;
            argument_index += 2;
            continue;
        }
        take_single_positional(&mut text, argument, |unexpected| {
            UsageError::UnknownArgument(unexpected.to_owned())
        })?;
        argument_index += 1;
    }
    if text.is_some() && file_path.is_some() {
        return Err(UsageError::EmbedInputConflict);
    }
    // No input at all parses: the journey resolves stdin and fails at
    // runtime when even stdin is empty.
    Ok(EmbedArguments {
        text,
        file_path,
        model_id,
    })
}
