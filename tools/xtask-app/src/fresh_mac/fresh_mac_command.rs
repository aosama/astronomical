//! Reads `cargo xtask fresh-mac` arguments into one command.

use super::vnc_actions::{ClickKind, ScreenshotPoint};

/// Seconds to let the screen settle before a capture taken after an action:
/// most sheets and windows finish animating within three seconds in the VM.
pub(crate) const DEFAULT_SETTLE_SECONDS: f64 = 3.0;

/// A capture to take after an action, or on its own.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScreenRequest {
    pub(crate) screen_name: String,
    pub(crate) settle_seconds: f64,
}

/// What one invocation does to one run (a clone of the clean base).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FreshMacAction {
    Start,
    BootBase,
    Stop,
    Screen,
    Click {
        point: ScreenshotPoint,
        click_kind: ClickKind,
    },
    Drag {
        from: ScreenshotPoint,
        to: ScreenshotPoint,
    },
    Type {
        text: String,
    },
    TypeSecret {
        account_key: String,
    },
    Key {
        key_names: Vec<String>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FreshMacCommand {
    pub(crate) run_name: String,
    pub(crate) action: FreshMacAction,
    pub(crate) screen_request: Option<ScreenRequest>,
    /// `--after` without `--screen`: wait this long after the action, so the
    /// next command does not act on an app that is still opening.
    pub(crate) wait_seconds_without_capture: Option<f64>,
}

pub(crate) const USAGE: &str = "usage: cargo xtask fresh-mac <start|stop|screen|click|drag|type|type-secret|key|boot-base> RUN [arguments] [--screen NAME] [--after SECONDS]
  start RUN                      clone the clean base into RUN and boot it headless
  stop RUN                       shut RUN down and delete it (never the clean base)
  boot-base fresh-mac-golden     boot the clean base itself, only to rebuild it
  screen RUN NAME                capture the screen as NAME
  click RUN X Y [--double|--right]   click at a point of the half-size screenshot
  drag RUN X1 Y1 X2 Y2           drag between two points of the half-size screenshot
  type RUN TEXT                  type TEXT, holding Shift where needed
  type-secret RUN ACCOUNT_KEY    type a value from the fresh Mac account file without printing it
  key RUN KEY...                 press keys: enter, esc, tab, bsp, space, up, cmd-q, cmd-space ...
  --screen NAME captures the screen after the action; --after SECONDS waits first (default 3),
  or, without --screen, waits after the action";

/// Parses everything after `fresh-mac`.
pub(crate) fn parse_fresh_mac_command(
    command_arguments: &[String],
) -> Result<FreshMacCommand, String> {
    let (positional_arguments, option_values) = split_options(command_arguments)?;
    let [action_name, run_name, action_arguments @ ..] = positional_arguments.as_slice() else {
        return Err(USAGE.to_owned());
    };
    let action = parse_action(action_name, action_arguments, &option_values)?;
    // `screen RUN NAME` captures at once unless --after says to wait; a
    // capture after an action waits for the screen to settle by default.
    let screen_request = match (&action, action_arguments, &option_values.screen_name) {
        (FreshMacAction::Screen, [screen_name], _) => Some(ScreenRequest {
            screen_name: screen_name.clone(),
            settle_seconds: option_values.settle_seconds.unwrap_or(0.0),
        }),
        (_, _, Some(screen_name)) => Some(ScreenRequest {
            screen_name: screen_name.clone(),
            settle_seconds: option_values
                .settle_seconds
                .unwrap_or(DEFAULT_SETTLE_SECONDS),
        }),
        _ => None,
    };
    let wait_seconds_without_capture = match screen_request {
        Some(_) => None,
        None => option_values.settle_seconds,
    };
    Ok(FreshMacCommand {
        run_name: run_name.clone(),
        action,
        screen_request,
        wait_seconds_without_capture,
    })
}

#[derive(Debug, Default)]
struct OptionValues {
    screen_name: Option<String>,
    settle_seconds: Option<f64>,
    click_kind: Option<ClickKind>,
}

fn split_options(command_arguments: &[String]) -> Result<(Vec<String>, OptionValues), String> {
    let mut positional_arguments = Vec::new();
    let mut option_values = OptionValues::default();
    let mut argument_iterator = command_arguments.iter();
    while let Some(argument) = argument_iterator.next() {
        match argument.as_str() {
            "--screen" => {
                option_values.screen_name = Some(next_value(&mut argument_iterator, "--screen")?)
            }
            "--after" => {
                let seconds_text = next_value(&mut argument_iterator, "--after")?;
                option_values.settle_seconds = Some(parse_seconds(&seconds_text)?);
            }
            "--double" => option_values.click_kind = Some(ClickKind::Double),
            "--right" => option_values.click_kind = Some(ClickKind::Right),
            _ => positional_arguments.push(argument.clone()),
        }
    }
    Ok((positional_arguments, option_values))
}

fn next_value<'a>(
    argument_iterator: &mut impl Iterator<Item = &'a String>,
    option_name: &str,
) -> Result<String, String> {
    match argument_iterator.next() {
        Some(option_value) => Ok(option_value.clone()),
        None => Err(format!("{option_name} needs a value\n{USAGE}")),
    }
}

fn parse_seconds(seconds_text: &str) -> Result<f64, String> {
    match seconds_text.parse::<f64>() {
        Ok(seconds) if seconds.is_finite() && (0.0..=600.0).contains(&seconds) => Ok(seconds),
        _ => Err(format!(
            "--after takes seconds from 0 to 600, not {seconds_text:?}"
        )),
    }
}

fn parse_action(
    action_name: &str,
    action_arguments: &[String],
    option_values: &OptionValues,
) -> Result<FreshMacAction, String> {
    match (action_name, action_arguments) {
        ("start", []) => Ok(FreshMacAction::Start),
        ("boot-base", []) => Ok(FreshMacAction::BootBase),
        ("stop", []) => Ok(FreshMacAction::Stop),
        ("screen", [_]) => Ok(FreshMacAction::Screen),
        ("click", [x_text, y_text]) => Ok(FreshMacAction::Click {
            point: parse_point(x_text, y_text)?,
            click_kind: option_values.click_kind.unwrap_or(ClickKind::Single),
        }),
        ("drag", [from_x, from_y, to_x, to_y]) => Ok(FreshMacAction::Drag {
            from: parse_point(from_x, from_y)?,
            to: parse_point(to_x, to_y)?,
        }),
        ("type", [text]) => Ok(FreshMacAction::Type { text: text.clone() }),
        ("type-secret", [account_key]) => Ok(FreshMacAction::TypeSecret {
            account_key: account_key.clone(),
        }),
        ("key", key_names) if !key_names.is_empty() => Ok(FreshMacAction::Key {
            key_names: key_names.to_vec(),
        }),
        _ => Err(format!(
            "cannot read `fresh-mac {action_name}` with {action_arguments:?}\n{USAGE}"
        )),
    }
}

/// The half-size screenshot is 1024 by 768 points; anything outside it is a
/// misread, refused before it clicks somewhere unexpected.
fn parse_point(x_text: &str, y_text: &str) -> Result<ScreenshotPoint, String> {
    let (Ok(x), Ok(y)) = (x_text.parse::<u32>(), y_text.parse::<u32>()) else {
        return Err(format!(
            "a point is two whole numbers, not {x_text:?} {y_text:?}"
        ));
    };
    if x >= 1024 || y >= 768 {
        return Err(format!(
            "({x}, {y}) is outside the 1024 by 768 half-size screenshot"
        ));
    }
    Ok(ScreenshotPoint { x, y })
}

#[cfg(test)]
#[path = "fresh_mac_command_tests.rs"]
mod fresh_mac_command_tests;
