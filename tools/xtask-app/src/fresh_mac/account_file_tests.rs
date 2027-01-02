use super::{account_file_path, account_value};
use std::path::Path;

const SAMPLE_ACCOUNT_FILE: &str = "VM_NAME=fresh-mac-golden\nVM_FULL_NAME=Fresh Tester\nVM_ACCOUNT_NAME=freshtester\nVM_PASSWORD=a=b!C d\n";

#[test]
fn should_read_a_value_with_spaces_and_no_quotes() {
    assert_eq!(
        account_value(SAMPLE_ACCOUNT_FILE, "VM_FULL_NAME").as_deref(),
        Some("Fresh Tester")
    );
}

#[test]
fn should_split_only_at_the_first_equals_sign() {
    assert_eq!(
        account_value(SAMPLE_ACCOUNT_FILE, "VM_PASSWORD").as_deref(),
        Some("a=b!C d")
    );
}

#[test]
fn should_answer_none_for_a_missing_key() {
    assert_eq!(account_value(SAMPLE_ACCOUNT_FILE, "VM_HINT"), None);
}

#[test]
fn should_answer_none_for_an_empty_value_or_a_key_that_only_starts_the_same() {
    assert_eq!(account_value("VM_HINT=\n", "VM_HINT"), None);
    assert_eq!(account_value("VM_NAME_EXTRA=x\n", "VM_NAME"), None);
}

#[test]
fn should_skip_lines_without_an_equals_sign() {
    assert_eq!(
        account_value("# a comment\n\nVM_NAME=base\n", "VM_NAME").as_deref(),
        Some("base")
    );
}

#[test]
fn should_place_the_account_file_under_the_home_folder() {
    assert_eq!(
        account_file_path(Path::new("/home/someone")),
        Path::new("/home/someone/.config/astronomical-vm-testing/fresh-mac-golden.env")
    );
}
