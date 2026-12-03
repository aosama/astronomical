use std::collections::BTreeSet;

use super::index_problems;

const DESCRIPTION: &str = "Run models on this Mac: draw, read text aloud, describe pictures, \
                           make a decision, connect a coding tool.";

fn index_text(name: &str, description: &str, body: &str) -> String {
    format!("---\nname: {name}\ndescription: {description}\n---\n# Astronomical\n{body}")
}

fn reference_names(file_names: &[&str]) -> BTreeSet<String> {
    let mut reference_names = BTreeSet::new();
    for file_name in file_names {
        reference_names.insert((*file_name).to_owned());
    }
    reference_names
}

#[test]
fn should_accept_an_index_that_keeps_every_rule() {
    let index = index_text("astronomical", DESCRIPTION, "See `references/images.md`.\n");
    assert_eq!(
        index_problems(&index, &reference_names(&["images.md"])),
        Vec::<String>::new()
    );
}

#[test]
fn should_refuse_another_name_and_a_missing_description() {
    let problems = index_problems(&index_text("astro", "", ""), &BTreeSet::new());
    assert_eq!(problems.len(), 2, "{problems:#?}");
    assert!(problems[0].contains("name the skill `astronomical`"));
    assert!(problems[1].contains("needs a description"));
}

#[test]
fn should_refuse_an_index_without_frontmatter() {
    let problems = index_problems("# Astronomical\n", &BTreeSet::new());
    assert_eq!(problems.len(), 2, "{problems:#?}");
}

#[test]
fn should_name_each_ability_the_description_leaves_out() {
    let problems = index_problems(
        &index_text("astronomical", "Run models: draw and decision.", ""),
        &BTreeSet::new(),
    );
    assert_eq!(problems.len(), 3, "{problems:#?}");
    assert!(problems[0].contains("read text aloud"));
}

#[test]
fn should_accept_a_description_of_exactly_the_limit_and_refuse_one_past_it() {
    let padding_length = 1024 - DESCRIPTION.chars().count();
    let at_limit = format!("{DESCRIPTION}{}", "x".repeat(padding_length));
    assert!(
        index_problems(&index_text("astronomical", &at_limit, ""), &BTreeSet::new()).is_empty()
    );
    let past_limit = format!("{at_limit}x");
    let problems = index_problems(
        &index_text("astronomical", &past_limit, ""),
        &BTreeSet::new(),
    );
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].contains("1025 characters"));
}

#[test]
fn should_accept_an_index_of_exactly_the_line_limit_and_refuse_one_past_it() {
    let header_lines = index_text("astronomical", DESCRIPTION, "").lines().count();
    let body_at_limit = "line\n".repeat(150 - header_lines);
    let at_limit = index_text("astronomical", DESCRIPTION, &body_at_limit);
    assert!(index_problems(&at_limit, &BTreeSet::new()).is_empty());
    let past_limit = format!("{at_limit}line\n");
    let problems = index_problems(&past_limit, &BTreeSet::new());
    assert_eq!(problems.len(), 1, "{problems:#?}");
    assert!(problems[0].contains("151 lines"));
}

#[test]
fn should_refuse_an_unlinked_reference_and_a_link_to_a_missing_one() {
    let index = index_text("astronomical", DESCRIPTION, "See `references/speech.md`.\n");
    let problems = index_problems(&index, &reference_names(&["images.md"]));
    assert_eq!(problems.len(), 2, "{problems:#?}");
    assert!(problems[0].contains("never points to references/images.md"));
    assert!(problems[1].contains("missing references/speech.md"));
}
