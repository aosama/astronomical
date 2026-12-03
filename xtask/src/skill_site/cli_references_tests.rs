use super::skill_text_problems;

/// A help in the CLI's own layout, small enough to read at a glance.
const HELP_TEXT: &str = "Astronomical\n\n\
Usage: astronomical launch [tool]\n\
       astronomical launch claude [--model MODEL_ID] [-- CLAUDE_ARGUMENT...]\n\
       astronomical image PROMPT [--size WIDTHxHEIGHT] [--model MODEL_ID]\n\
       astronomical models list | supported | download MODEL_ID\n\
       astronomical schema object --name NAME (--string|--int) PROPERTY...\n\n\
Options:\n\
  -h, --help           Show this help\n";

#[test]
fn should_refuse_a_command_subcommand_or_flag_the_cli_does_not_have() {
    let invented_text = "Run `astronomical teleport now`, then `astronomical image \"a cat\" --colour red`, \
                         then `astronomical models erase SOME_MODEL`, and pass `--turbo` for speed.";
    let problems = skill_text_problems(invented_text, HELP_TEXT);
    assert_eq!(problems.len(), 4, "{problems:#?}");
    assert!(problems[0].contains("teleport"));
    assert!(problems[1].contains("--colour"));
    assert!(problems[2].contains("models erase"));
    assert!(problems[3].contains("--turbo"));
}

#[test]
fn should_accept_real_commands_and_ignore_the_name_in_links_and_paths() {
    let real_text = "Run `astronomical models download MODEL_ID`, `astronomical launch claude -- -p \"hi\"`, \
                     see https://github.com/aosama/astronomical, open `astronomical://models/huggingface/a/b`, \
                     and read `~/.astronomical-dev/logs`.";
    assert_eq!(
        skill_text_problems(real_text, HELP_TEXT),
        Vec::<String>::new()
    );
}

#[test]
fn should_accept_flags_the_help_groups_as_alternatives() {
    let grouped_text =
        "Use `astronomical schema object --name Point --int x`, or `--string` alone.";
    assert_eq!(
        skill_text_problems(grouped_text, HELP_TEXT),
        Vec::<String>::new()
    );
}

#[test]
fn should_accept_trailing_punctuation_after_a_flag() {
    let punctuated_text = "Pass `astronomical image PROMPT --size 512x512`, then `--model`.";
    assert_eq!(
        skill_text_problems(punctuated_text, HELP_TEXT),
        Vec::<String>::new()
    );
}

#[test]
fn should_find_nothing_in_text_without_commands() {
    assert_eq!(skill_text_problems("", HELP_TEXT), Vec::<String>::new());
    assert_eq!(
        skill_text_problems("Plain words and a lone `--` marker.", HELP_TEXT),
        Vec::<String>::new()
    );
}
