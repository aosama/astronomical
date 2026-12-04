use crate::check_flag::is_check_only;

const USAGE: &str = "usage: cargo xtask example [--check]";

#[test]
fn should_write_when_no_argument_is_given() {
    assert_eq!(is_check_only(&[], USAGE), Ok(false));
}

#[test]
fn should_only_check_when_given_check() {
    assert_eq!(is_check_only(&["--check".to_owned()], USAGE), Ok(true));
}

#[test]
fn should_refuse_any_other_argument_or_a_second_one_with_the_usage() {
    assert_eq!(
        is_check_only(&["--write".to_owned()], USAGE),
        Err(USAGE.to_owned())
    );
    assert_eq!(
        is_check_only(&["--check".to_owned(), "--check".to_owned()], USAGE),
        Err(USAGE.to_owned())
    );
}
