use super::{
    RunFolder, check_name_shape, check_run_name, connection_file_text, connection_from_file_text,
};
use crate::fresh_mac::vnc_connection::VncConnection;
use std::path::Path;

#[test]
fn should_accept_plain_throwaway_run_names() {
    assert!(check_run_name("journey-2026-12-01").is_ok());
    assert!(check_run_name("run1").is_ok());
}

#[test]
fn should_refuse_the_clean_base_and_unsafe_names() {
    assert!(check_run_name("fresh-mac-golden").is_err());
    assert!(check_run_name("").is_err());
    assert!(check_run_name("../other").is_err());
    assert!(check_run_name("has space").is_err());
    assert!(check_run_name("-looks-like-an-option").is_err());
    assert!(check_run_name(&"a".repeat(65)).is_err());
    assert!(check_run_name(&"a".repeat(64)).is_ok());
}

#[test]
fn should_keep_each_runs_files_under_target() {
    let run_folder = RunFolder::for_run(Path::new("/repository"), "run-1");
    assert_eq!(
        run_folder.tart_log_path(),
        Path::new("/repository/target/fresh-mac/run-1/tart-run.log")
    );
    let (full_size, half_size) = run_folder.screen_paths("welcome");
    assert_eq!(
        full_size,
        Path::new("/repository/target/fresh-mac/run-1/screens/welcome-full.png")
    );
    assert_eq!(
        half_size,
        Path::new("/repository/target/fresh-mac/run-1/screens/welcome.png")
    );
}

#[test]
fn should_round_trip_a_connection_through_its_file() {
    let connection = VncConnection {
        host: "127.0.0.1".to_owned(),
        port: 53992,
        password: "pw".to_owned(),
    };
    assert_eq!(
        connection_from_file_text(&connection_file_text(&connection)),
        Some(connection)
    );
}

#[test]
fn should_refuse_a_damaged_connection_file() {
    assert_eq!(connection_from_file_text(""), None);
    assert_eq!(connection_from_file_text("127.0.0.1 port pw"), None);
    assert_eq!(connection_from_file_text("127.0.0.1 5900"), None);
    assert_eq!(connection_from_file_text("127.0.0.1 5900 pw extra"), None);
}

#[test]
fn should_let_screen_actions_drive_the_clean_base_while_it_is_rebuilt() {
    assert!(check_name_shape("fresh-mac-golden").is_ok());
    assert!(check_name_shape("../fresh-mac-golden").is_err());
}
