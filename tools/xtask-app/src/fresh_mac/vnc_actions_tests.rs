use super::{ClickKind, ScreenshotPoint, click_actions, drag_actions, key_actions, typing_actions};

fn words(actions: &[&str]) -> Vec<String> {
    actions.iter().copied().map(str::to_owned).collect()
}

#[test]
fn should_double_a_screenshot_point_into_framebuffer_pixels() {
    let point = ScreenshotPoint { x: 511, y: 418 };
    assert_eq!(
        click_actions(point, ClickKind::Single),
        words(&["move", "1022", "836", "click", "1"])
    );
}

#[test]
fn should_double_click_with_two_presses_of_the_left_button_and_right_click_with_button_three() {
    let point = ScreenshotPoint { x: 1, y: 2 };
    assert_eq!(
        click_actions(point, ClickKind::Double),
        words(&["move", "2", "4", "click", "1", "click", "1"])
    );
    assert_eq!(
        click_actions(point, ClickKind::Right),
        words(&["move", "2", "4", "click", "3"])
    );
}

#[test]
fn should_hold_shift_for_capitals_and_shifted_symbols() {
    assert_eq!(
        typing_actions("aB!"),
        words(&[
            "key", "a", "keydown", "shift", "key", "b", "keyup", "shift", "keydown", "shift",
            "key", "1", "keyup", "shift",
        ])
    );
}

#[test]
fn should_type_spaces_digits_and_unshifted_punctuation_as_plain_keys() {
    assert_eq!(
        typing_actions("a 1."),
        words(&["key", "a", "key", "space", "key", "1", "key", "."])
    );
}

#[test]
fn should_type_nothing_for_empty_text() {
    assert!(typing_actions("").is_empty());
}

#[test]
fn should_drag_in_steps_from_the_start_to_the_end_point() {
    let actions = drag_actions(
        ScreenshotPoint { x: 355, y: 268 },
        ScreenshotPoint { x: 635, y: 268 },
    );
    assert_eq!(
        &actions[..6],
        &words(&["move", "710", "536", "mousedown", "1", "pause"])[..]
    );
    assert_eq!(&actions[actions.len() - 2..], &words(&["mouseup", "1"])[..]);
    let last_move = actions
        .iter()
        .rposition(|action_word| action_word == "move")
        .expect("a move");
    assert_eq!(
        &actions[last_move + 1..last_move + 3],
        &words(&["1270", "536"])[..]
    );
}

#[test]
fn should_drag_backwards_without_overflowing() {
    let actions = drag_actions(
        ScreenshotPoint { x: 600, y: 300 },
        ScreenshotPoint { x: 0, y: 0 },
    );
    let last_move = actions
        .iter()
        .rposition(|action_word| action_word == "move")
        .expect("a move");
    assert_eq!(
        &actions[last_move + 1..last_move + 3],
        &words(&["0", "0"])[..]
    );
}

#[test]
fn should_press_plain_keys_once() {
    let key_names = vec!["enter".to_owned(), "esc".to_owned()];
    assert_eq!(
        key_actions(&key_names),
        words(&["key", "enter", "key", "esc"])
    );
}

#[test]
fn should_send_command_as_alt_and_hold_modifiers_around_the_key() {
    assert_eq!(
        key_actions(&["cmd-q".to_owned()]),
        words(&["keydown", "alt", "key", "q", "keyup", "alt"])
    );
    assert_eq!(
        key_actions(&["cmd-shift-g".to_owned()]),
        words(&[
            "keydown", "alt", "keydown", "shift", "key", "g", "keyup", "shift", "keyup", "alt"
        ])
    );
}

#[test]
fn should_leave_a_dash_and_unknown_prefixes_whole() {
    assert_eq!(key_actions(&["-".to_owned()]), words(&["key", "-"]));
    assert_eq!(
        key_actions(&["page-up".to_owned()]),
        words(&["key", "page-up"])
    );
    assert_eq!(
        key_actions(&["super-".to_owned()]),
        words(&["key", "super-"])
    );
}
