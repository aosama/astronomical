use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;

use super::{
    UsageError, flag_value, next_lossy_flag_value, parse_seed_flag, set_flag_once,
    take_single_positional,
};

#[test]
fn should_read_valid_flag_values_and_reject_missing_empty_or_flag_shaped_values() {
    let valid_arguments = [OsString::from("--model"), OsString::from("Qwen3.5-2B-4bit")];
    assert_eq!(
        flag_value(&valid_arguments, 1, "--model"),
        Ok("Qwen3.5-2B-4bit".to_owned())
    );
    assert_eq!(
        next_lossy_flag_value(valid_arguments.get(1), "--model"),
        Ok("Qwen3.5-2B-4bit".to_owned())
    );

    let invalid_values = [
        OsString::new(),
        OsString::from("--next-flag"),
        OsString::from_vec(vec![0xff]),
    ];
    for invalid_value in &invalid_values {
        let candidate_slice = [OsString::from("--model"), invalid_value.clone()];
        assert_eq!(
            flag_value(&candidate_slice, 1, "--model"),
            Err(UsageError::MissingValue("--model"))
        );
    }
    assert_eq!(
        flag_value(&valid_arguments[..1], 1, "--model"),
        Err(UsageError::MissingValue("--model"))
    );
    assert_eq!(
        next_lossy_flag_value(None, "--output"),
        Err(UsageError::MissingValue("--output"))
    );
}

#[test]
fn should_enforce_single_assignment_seed_boundaries_and_single_positional() {
    let mut chosen_model: Option<String> = None;
    assert_eq!(
        set_flag_once(&mut chosen_model, "--model", "first".to_owned()),
        Ok(())
    );
    assert_eq!(
        set_flag_once(&mut chosen_model, "--model", "second".to_owned()),
        Err(UsageError::RepeatedArgument("--model"))
    );

    assert_eq!(parse_seed_flag("0"), Ok(0));
    assert_eq!(parse_seed_flag("18446744073709551615"), Ok(u64::MAX));
    assert_eq!(
        parse_seed_flag("-1"),
        Err(UsageError::InvalidSeed("-1".to_owned()))
    );
    assert_eq!(
        parse_seed_flag("18446744073709551616"),
        Err(UsageError::InvalidSeed("18446744073709551616".to_owned()))
    );

    let mut prompt_slot: Option<String> = None;
    assert_eq!(
        take_single_positional(&mut prompt_slot, &OsString::from("--bad"), |_| {
            UsageError::MultipleTools
        }),
        Err(UsageError::UnknownArgument("--bad".to_owned()))
    );
    assert_eq!(
        take_single_positional(&mut prompt_slot, &OsString::from("hello"), |_| {
            UsageError::MultipleTools
        }),
        Ok(())
    );
    assert_eq!(
        take_single_positional(&mut prompt_slot, &OsString::from("second"), |_| {
            UsageError::MultipleTools
        }),
        Err(UsageError::MultipleTools)
    );
}
