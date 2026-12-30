//! Arguments for `astronomical quantize`, an ephemeral in-process verb for
//! packing a DFlash drafter's linears at serving precision (`quantize drafter`).

use std::ffi::OsString;
use std::path::PathBuf;

use crate::arguments::UsageError;

/// Which quantize sub-verb was requested.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantizeCommand {
    Drafter(QuantizeDrafterArguments),
}

/// `quantize drafter DRAFTER_DIR --output DIR`: a DFlash drafter rewritten
/// in the packing Astronomical serves it in.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantizeDrafterArguments {
    /// The drafter's own folder: its `config.json` and bf16 `model.safetensors`.
    pub drafter_directory: PathBuf,
    /// A new folder for the packed drafter; it must not exist yet.
    pub output_directory: PathBuf,
}

/// Parses everything after `astronomical quantize`: the `drafter` sub-verb and
/// its arguments.
pub fn parse_quantize_command(
    remaining_arguments: &[OsString],
) -> Result<QuantizeCommand, UsageError> {
    let Some(sub_verb) = remaining_arguments.first() else {
        return Err(UsageError::MissingCommand);
    };
    let sub_verb_text = sub_verb.to_string_lossy();
    match sub_verb_text.as_ref() {
        "drafter" => {
            parse_drafter_arguments(&remaining_arguments[1..]).map(QuantizeCommand::Drafter)
        }
        unknown_target => Err(UsageError::UnknownQuantizeTarget(unknown_target.to_owned())),
    }
}

/// `quantize drafter DRAFTER_DIR --output DIR`.
fn parse_drafter_arguments(arguments: &[OsString]) -> Result<QuantizeDrafterArguments, UsageError> {
    let mut drafter_directory: Option<PathBuf> = None;
    let mut output_directory: Option<PathBuf> = None;
    let mut argument_index = 0usize;
    while argument_index < arguments.len() {
        let argument = arguments[argument_index].to_string_lossy();
        if argument == "--output" {
            record_output_directory(arguments, argument_index + 1, &mut output_directory)?;
            argument_index += 2;
        } else {
            record_drafter_directory(&argument, &mut drafter_directory)?;
            argument_index += 1;
        }
    }
    Ok(QuantizeDrafterArguments {
        drafter_directory: drafter_directory.ok_or(UsageError::MissingValue("DRAFTER_DIR"))?,
        output_directory: output_directory.ok_or(UsageError::MissingValue("--output"))?,
    })
}

fn record_output_directory(
    arguments: &[OsString],
    value_index: usize,
    output_directory: &mut Option<PathBuf>,
) -> Result<(), UsageError> {
    let output_value = arguments
        .get(value_index)
        .map(|raw_value| raw_value.to_string_lossy().into_owned())
        .filter(|value| !value.is_empty() && !value.starts_with('-'))
        .ok_or(UsageError::MissingValue("--output"))?;
    if output_directory.is_some() {
        return Err(UsageError::RepeatedArgument("--output"));
    }
    *output_directory = Some(PathBuf::from(output_value));
    Ok(())
}

fn record_drafter_directory(
    argument: &str,
    drafter_directory: &mut Option<PathBuf>,
) -> Result<(), UsageError> {
    if argument.starts_with('-') || drafter_directory.is_some() {
        return Err(UsageError::UnknownArgument(argument.to_owned()));
    }
    *drafter_directory = Some(PathBuf::from(argument));
    Ok(())
}
