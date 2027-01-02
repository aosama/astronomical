use super::explain_failure;

#[test]
fn should_pass_a_success_through_unchanged() {
    let outcome: Result<u8, String> = Ok(7);
    assert_eq!(explain_failure(outcome, "reading the log"), Ok(7));
}

#[test]
fn should_put_what_was_being_done_before_the_underlying_error() {
    let outcome: Result<u8, &str> = Err("disk full");
    assert_eq!(
        explain_failure(outcome, "cannot save the log"),
        Err("cannot save the log: disk full".to_owned())
    );
}
