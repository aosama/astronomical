use super::{
    CALIBRATED_LONG_PROMPT_TOKENS, LONG_CODE_CHARACTERS, SpeedPrompts, SpeedTask, characters_for,
    leading_characters, trailing_characters,
};

#[test]
fn should_keep_the_calibrated_characters_for_ten_thousand_tokens() {
    assert_eq!(
        characters_for(LONG_CODE_CHARACTERS, CALIBRATED_LONG_PROMPT_TOKENS),
        LONG_CODE_CHARACTERS
    );
}

#[test]
fn should_cut_a_fifth_of_the_characters_for_two_thousand_tokens() {
    assert_eq!(characters_for(37_000, 2_000), 7_400);
}

#[test]
fn should_cut_nothing_for_no_tokens() {
    assert_eq!(characters_for(37_000, 0), 0);
}

#[test]
fn should_cut_half_the_characters_for_the_usual_five_thousand_tokens() {
    assert_eq!(
        characters_for(37_000, super::USUAL_LONG_PROMPT_TOKENS),
        18_500
    );
}

fn prompts_over(source_code_text: &str) -> SpeedPrompts {
    SpeedPrompts {
        source_code_text: source_code_text.to_owned(),
    }
}

#[test]
fn should_measure_only_code_at_the_temperature_code_is_written_at() {
    assert_eq!(
        SpeedTask::ALL,
        [SpeedTask::ShortPromptCode, SpeedTask::LongPromptCode]
    );
    for speed_task in SpeedTask::ALL {
        assert!(speed_task.catalog_field().starts_with("code_"));
        assert!((speed_task.default_temperature() - 0.7).abs() < f64::EPSILON);
    }
}

#[test]
fn should_ask_each_round_for_different_code_and_open_a_long_prompt_with_it() {
    let prompts = prompts_over("def first():\n    pass\n");
    let first_round = prompts.task_prompt(SpeedTask::LongPromptCode, 0, 10_000);
    let second_round = prompts.task_prompt(SpeedTask::LongPromptCode, 1, 10_000);
    assert!(first_round.starts_with("Read the code below"));
    assert!(first_round.ends_with("def first():\n    pass\n"));
    assert_ne!(first_round, second_round);
    // The fourth round asks what the first asked.
    assert_eq!(
        first_round,
        prompts.task_prompt(SpeedTask::LongPromptCode, 3, 10_000)
    );
    assert_ne!(
        prompts.task_prompt(SpeedTask::ShortPromptCode, 0, 10_000),
        prompts.task_prompt(SpeedTask::ShortPromptCode, 2, 10_000)
    );
}

#[test]
fn should_warm_up_on_the_end_of_the_code_a_long_prompt_reads_the_start_of() {
    let source_code_text = format!("{}{}", "a".repeat(5_000), "z".repeat(2_000));
    let warmup_prompt = prompts_over(&source_code_text).warmup_prompt();
    assert!(warmup_prompt.starts_with(&"z".repeat(2_000)));
    assert!(warmup_prompt.ends_with("Continue the code above."));
    assert!(!warmup_prompt.contains("aa"));
}

#[test]
fn should_cut_text_on_character_boundaries_and_keep_a_short_text_whole() {
    assert_eq!(leading_characters("héllo", 2), "hé");
    assert_eq!(trailing_characters("héllo", 4), "éllo");
    assert_eq!(leading_characters("hi", 10), "hi");
    assert_eq!(trailing_characters("hi", 10), "hi");
    assert_eq!(trailing_characters("hi", 0), "");
}
