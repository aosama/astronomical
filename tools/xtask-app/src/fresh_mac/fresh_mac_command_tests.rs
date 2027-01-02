use super::{DEFAULT_SETTLE_SECONDS, FreshMacAction, ScreenRequest, parse_fresh_mac_command};
use crate::fresh_mac::vnc_actions::{ClickKind, ScreenshotPoint};

fn arguments(words: &[&str]) -> Vec<String> {
    words.iter().copied().map(str::to_owned).collect()
}

#[test]
fn should_read_a_click_with_a_capture_after_it() {
    let command = parse_fresh_mac_command(&arguments(&[
        "click", "run-1", "511", "418", "--screen", "welcome",
    ]))
    .expect("a click");
    assert_eq!(command.run_name, "run-1");
    assert_eq!(
        command.action,
        FreshMacAction::Click {
            point: ScreenshotPoint { x: 511, y: 418 },
            click_kind: ClickKind::Single
        }
    );
    assert_eq!(
        command.screen_request,
        Some(ScreenRequest {
            screen_name: "welcome".to_owned(),
            settle_seconds: DEFAULT_SETTLE_SECONDS
        })
    );
}

#[test]
fn should_read_double_and_right_clicks() {
    let double_click = parse_fresh_mac_command(&arguments(&["click", "r", "1", "2", "--double"]))
        .expect("a click");
    assert!(matches!(
        double_click.action,
        FreshMacAction::Click {
            click_kind: ClickKind::Double,
            ..
        }
    ));
    let right_click =
        parse_fresh_mac_command(&arguments(&["click", "r", "1", "2", "--right"])).expect("a click");
    assert!(matches!(
        right_click.action,
        FreshMacAction::Click {
            click_kind: ClickKind::Right,
            ..
        }
    ));
}

#[test]
fn should_capture_a_screen_at_once_unless_told_to_wait() {
    let immediate =
        parse_fresh_mac_command(&arguments(&["screen", "r", "home"])).expect("a screen");
    assert_eq!(
        immediate.screen_request.expect("a capture").settle_seconds,
        0.0
    );
    let delayed = parse_fresh_mac_command(&arguments(&["screen", "r", "home", "--after", "40"]))
        .expect("a screen");
    assert_eq!(
        delayed.screen_request.expect("a capture").settle_seconds,
        40.0
    );
}

#[test]
fn should_take_no_capture_when_none_was_asked_for() {
    let command =
        parse_fresh_mac_command(&arguments(&["type", "r", "Hello, Mac!"])).expect("typing");
    assert_eq!(
        command.action,
        FreshMacAction::Type {
            text: "Hello, Mac!".to_owned()
        }
    );
    assert_eq!(command.screen_request, None);
}

#[test]
fn should_read_keys_drags_secrets_start_and_stop() {
    let keys = parse_fresh_mac_command(&arguments(&["key", "r", "enter", "esc"])).expect("keys");
    assert_eq!(
        keys.action,
        FreshMacAction::Key {
            key_names: arguments(&["enter", "esc"])
        }
    );
    let drag = parse_fresh_mac_command(&arguments(&["drag", "r", "355", "268", "635", "268"]))
        .expect("a drag");
    assert!(matches!(drag.action, FreshMacAction::Drag { .. }));
    let secret = parse_fresh_mac_command(&arguments(&["type-secret", "r", "VM_PASSWORD"]))
        .expect("a secret");
    assert_eq!(
        secret.action,
        FreshMacAction::TypeSecret {
            account_key: "VM_PASSWORD".to_owned()
        }
    );
    assert_eq!(
        parse_fresh_mac_command(&arguments(&["start", "r"]))
            .expect("start")
            .action,
        FreshMacAction::Start
    );
    assert_eq!(
        parse_fresh_mac_command(&arguments(&["stop", "r"]))
            .expect("stop")
            .action,
        FreshMacAction::Stop
    );
}

#[test]
fn should_refuse_points_outside_the_half_size_screenshot() {
    assert!(parse_fresh_mac_command(&arguments(&["click", "r", "1024", "10"])).is_err());
    assert!(parse_fresh_mac_command(&arguments(&["click", "r", "10", "768"])).is_err());
    assert!(parse_fresh_mac_command(&arguments(&["click", "r", "1023", "767"])).is_ok());
    assert!(parse_fresh_mac_command(&arguments(&["click", "r", "-1", "10"])).is_err());
}

#[test]
fn should_refuse_missing_or_extra_arguments_and_bad_waits() {
    assert!(parse_fresh_mac_command(&arguments(&[])).is_err());
    assert!(parse_fresh_mac_command(&arguments(&["start"])).is_err());
    assert!(parse_fresh_mac_command(&arguments(&["key", "r"])).is_err());
    assert!(parse_fresh_mac_command(&arguments(&["stop", "r", "extra"])).is_err());
    assert!(parse_fresh_mac_command(&arguments(&["screen", "r", "home", "--after"])).is_err());
    assert!(
        parse_fresh_mac_command(&arguments(&["screen", "r", "home", "--after", "601"])).is_err()
    );
    assert!(parse_fresh_mac_command(&arguments(&["fly", "r"])).is_err());
}

#[test]
fn should_read_booting_the_clean_base() {
    let command =
        parse_fresh_mac_command(&arguments(&["boot-base", "fresh-mac-golden"])).expect("boot-base");
    assert_eq!(command.action, FreshMacAction::BootBase);
    assert!(parse_fresh_mac_command(&arguments(&["boot-base"])).is_err());
}

#[test]
fn should_wait_after_an_action_when_after_is_given_without_a_capture() {
    let command =
        parse_fresh_mac_command(&arguments(&["click", "r", "149", "735", "--after", "5"]))
            .expect("a click");
    assert_eq!(command.screen_request, None);
    assert_eq!(command.wait_seconds_without_capture, Some(5.0));
    let captured = parse_fresh_mac_command(&arguments(&[
        "click", "r", "1", "2", "--screen", "s", "--after", "5",
    ]))
    .expect("a click");
    assert_eq!(
        captured.wait_seconds_without_capture, None,
        "the capture already waits"
    );
}
