//! Turns what an agent wants to do on the fresh Mac's screen into vncdotool
//! actions.
//!
//! Two traps found on the first run (2026-12-01) are handled here once, so no
//! agent rediscovers them:
//! - The Virtualization framework's VNC server ignores the case a keysym
//!   carries, so vncdotool's own `type` turned "Fresh Tester" into "fresh
//!   tester" and would silently change a password. Every character that needs
//!   Shift on a US keyboard is sent as keydown shift, the unshifted key,
//!   keyup shift.
//! - vncdotool's `click 2` is the middle button, not a double click; a double
//!   click is two presses of button 1.

/// The VM's screen is 1024 by 768 points, captured at 2048 by 1536 pixels.
/// Agents read the half-size copy of each capture, so a point they read is
/// doubled into the framebuffer's pixels here rather than in their heads.
pub(crate) const FRAMEBUFFER_PIXELS_PER_SCREENSHOT_POINT: u32 = 2;

/// A place on the half-size screenshot an agent reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScreenshotPoint {
    pub(crate) x: u32,
    pub(crate) y: u32,
}

/// Which press a click makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClickKind {
    Single,
    Double,
    Right,
}

/// Characters that need Shift on a US keyboard, with the key under them.
const SHIFTED_SYMBOL_TO_BASE_KEY: [(char, char); 21] = [
    ('!', '1'),
    ('@', '2'),
    ('#', '3'),
    ('$', '4'),
    ('%', '5'),
    ('^', '6'),
    ('&', '7'),
    ('*', '8'),
    ('(', '9'),
    (')', '0'),
    ('_', '-'),
    ('+', '='),
    ('{', '['),
    ('}', ']'),
    ('|', '\\'),
    (':', ';'),
    ('"', '\''),
    ('<', ','),
    ('>', '.'),
    ('?', '/'),
    ('~', '`'),
];

/// The vncdotool `move` to a screenshot point, in framebuffer pixels.
pub(crate) fn move_actions(screenshot_point: ScreenshotPoint) -> Vec<String> {
    vec![
        "move".to_owned(),
        (screenshot_point.x * FRAMEBUFFER_PIXELS_PER_SCREENSHOT_POINT).to_string(),
        (screenshot_point.y * FRAMEBUFFER_PIXELS_PER_SCREENSHOT_POINT).to_string(),
    ]
}

/// Moves to the point and presses as `click_kind` says.
pub(crate) fn click_actions(
    screenshot_point: ScreenshotPoint,
    click_kind: ClickKind,
) -> Vec<String> {
    let mut actions = move_actions(screenshot_point);
    let presses: &[&str] = match click_kind {
        ClickKind::Single => &["click", "1"],
        ClickKind::Double => &["click", "1", "click", "1"],
        ClickKind::Right => &["click", "3"],
    };
    actions.extend(presses.iter().copied().map(str::to_owned));
    actions
}

/// Presses at `from`, moves in four steps to `to`, and lets go. Finder
/// ignored a single jump when dragging the app onto Applications, so the
/// pointer travels with short pauses, as a hand would.
pub(crate) fn drag_actions(from: ScreenshotPoint, to: ScreenshotPoint) -> Vec<String> {
    let mut actions = move_actions(from);
    actions.extend(["mousedown", "1", "pause", "0.5"].map(str::to_owned));
    for step_number in 1..=4 {
        let step_point = ScreenshotPoint {
            x: interpolate(from.x, to.x, step_number, 4),
            y: interpolate(from.y, to.y, step_number, 4),
        };
        actions.extend(move_actions(step_point));
        actions.extend(["pause", "0.2"].map(str::to_owned));
    }
    actions.extend(["pause", "0.6", "mouseup", "1"].map(str::to_owned));
    actions
}

fn interpolate(start: u32, end: u32, step_number: u32, step_count: u32) -> u32 {
    let travelled =
        (i64::from(end) - i64::from(start)) * i64::from(step_number) / i64::from(step_count);
    u32::try_from(i64::from(start) + travelled).unwrap_or(end)
}

/// Types `text` with Shift held explicitly wherever it is needed.
pub(crate) fn typing_actions(text: &str) -> Vec<String> {
    let mut actions = Vec::new();
    for typed_character in text.chars() {
        actions.extend(character_actions(typed_character));
    }
    actions
}

fn character_actions(typed_character: char) -> Vec<String> {
    if typed_character == ' ' {
        return vec!["key".to_owned(), "space".to_owned()];
    }
    let shifted_base_key = if typed_character.is_ascii_uppercase() {
        Some(typed_character.to_ascii_lowercase())
    } else {
        base_key_of_shifted_symbol(typed_character)
    };
    match shifted_base_key {
        Some(base_key) => vec![
            "keydown".to_owned(),
            "shift".to_owned(),
            "key".to_owned(),
            base_key.to_string(),
            "keyup".to_owned(),
            "shift".to_owned(),
        ],
        None => vec!["key".to_owned(), typed_character.to_string()],
    }
}

fn base_key_of_shifted_symbol(typed_character: char) -> Option<char> {
    for (shifted_symbol, base_key) in SHIFTED_SYMBOL_TO_BASE_KEY {
        if shifted_symbol == typed_character {
            return Some(base_key);
        }
    }
    None
}

/// The modifiers a key combination may start with, and the key name that
/// produces each on the VM's VNC server. Command is sent as `alt`: tried on
/// 2026-12-01, `alt` opened Spotlight with Space while `super`, `meta` and
/// their left and right forms arrived as a bare Space.
const MODIFIER_NAME_TO_VNC_KEY: [(&str, &str); 3] =
    [("cmd", "alt"), ("shift", "shift"), ("ctrl", "ctrl")];

/// Presses each named key: `enter`, `esc`, `tab`, `bsp`, `space`, arrows
/// (`up`), or a combination such as `cmd-q`. A combination's modifiers are
/// held down explicitly around the key, because the server drops the
/// modifiers of vncdotool's own combined key names.
pub(crate) fn key_actions(key_names: &[String]) -> Vec<String> {
    let mut actions = Vec::new();
    for key_name in key_names {
        let (modifier_vnc_keys, base_key) = split_key_combination(key_name);
        for modifier_vnc_key in &modifier_vnc_keys {
            actions.extend(["keydown".to_owned(), (*modifier_vnc_key).to_owned()]);
        }
        actions.extend(["key".to_owned(), base_key.to_owned()]);
        for modifier_vnc_key in modifier_vnc_keys.iter().rev() {
            actions.extend(["keyup".to_owned(), (*modifier_vnc_key).to_owned()]);
        }
    }
    actions
}

fn vnc_key_of_modifier(modifier_name: &str) -> Option<&'static str> {
    for (known_name, vnc_key) in MODIFIER_NAME_TO_VNC_KEY {
        if known_name == modifier_name {
            return Some(vnc_key);
        }
    }
    None
}

/// Splits `cmd-shift-g` into the VNC keys of its leading modifiers and the
/// key. A name that only looks like a combination (`-`, or a name with no
/// known leading modifier) is left whole.
fn split_key_combination(key_name: &str) -> (Vec<&'static str>, &str) {
    let mut modifier_vnc_keys = Vec::new();
    let mut remaining_name = key_name;
    while let Some((leading_name, rest_of_name)) = remaining_name.split_once('-') {
        let Some(modifier_vnc_key) = vnc_key_of_modifier(leading_name) else {
            break;
        };
        if rest_of_name.is_empty() {
            break;
        }
        modifier_vnc_keys.push(modifier_vnc_key);
        remaining_name = rest_of_name;
    }
    (modifier_vnc_keys, remaining_name)
}

#[cfg(test)]
#[path = "vnc_actions_tests.rs"]
mod vnc_actions_tests;
