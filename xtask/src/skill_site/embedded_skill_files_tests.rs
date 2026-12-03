use std::collections::BTreeSet;

use super::{EmbeddedSkillList, embedded_list_problems, embedded_skill_list};

const ENGINE_SOURCE_TEXT: &str = r#"
macro_rules! skill_file {
    ($relative_path:literal) => {
        ($relative_path, include_str!(concat!("../../../skill/astronomical/", $relative_path)))
    };
}

pub(crate) const EMBEDDED_SKILL_FILES: [(&str, &str); 2] = [
    skill_file!("SKILL.md"),
    skill_file!("references/images.md"),
];
"#;

fn path_set(paths: &[&str]) -> BTreeSet<String> {
    let mut path_set = BTreeSet::new();
    for path in paths {
        path_set.insert((*path).to_owned());
    }
    path_set
}

#[test]
fn should_read_every_embedded_path_and_the_declared_length() {
    assert_eq!(
        embedded_skill_list(ENGINE_SOURCE_TEXT),
        EmbeddedSkillList {
            file_paths: path_set(&["SKILL.md", "references/images.md"]),
            declared_length: Some(2),
        }
    );
}

#[test]
fn should_find_no_problem_when_the_engine_embeds_exactly_the_skill() {
    let embedded_list = embedded_skill_list(ENGINE_SOURCE_TEXT);
    let problems = embedded_list_problems(
        &embedded_list,
        &path_set(&["SKILL.md", "references/images.md"]),
    );
    assert!(problems.is_empty(), "{problems:?}");
}

#[test]
fn should_name_a_page_the_engine_no_longer_has_in_the_skill() {
    let embedded_list = embedded_skill_list(ENGINE_SOURCE_TEXT);
    let problems = embedded_list_problems(&embedded_list, &path_set(&["SKILL.md"]));
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0]
            .contains("embeds skill/astronomical/references/images.md, which is not in the skill"),
        "{problems:?}"
    );
}

#[test]
fn should_refuse_a_declared_length_that_does_not_match_the_list() {
    let source_text = ENGINE_SOURCE_TEXT.replace("; 2]", "; 3]");
    let problems = embedded_list_problems(
        &embedded_skill_list(&source_text),
        &path_set(&["SKILL.md", "references/images.md"]),
    );
    assert_eq!(problems.len(), 1, "{problems:?}");
    assert!(
        problems[0].contains("declares a length of Some(3) for 2 files"),
        "{problems:?}"
    );
}

#[test]
fn should_refuse_a_source_without_the_list() {
    let embedded_list = embedded_skill_list("fn main() {}\n");
    assert_eq!(embedded_list.declared_length, None);
    let problems = embedded_list_problems(&embedded_list, &path_set(&["SKILL.md"]));
    assert_eq!(problems.len(), 2, "{problems:?}");
}
