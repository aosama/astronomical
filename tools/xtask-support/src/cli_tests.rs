use super::{HelpSection, format_grouped_help, is_check_only};

#[test]
fn should_parse_check_only_flag_and_reject_unexpected_arguments() {
    assert_eq!(is_check_only(&[], "usage"), Ok(false));
    assert_eq!(is_check_only(&["--check".to_owned()], "usage"), Ok(true));
    assert_eq!(
        is_check_only(&["--unknown".to_owned()], "usage"),
        Err("usage".to_owned())
    );
}

#[test]
fn should_render_grouped_help_sections() {
    let rendered = format_grouped_help(
        "cargo xtask",
        &[HelpSection {
            title: "CI",
            entries: &[("classify-scope", "Classify changed files for CI")],
        }],
    );
    assert!(rendered.contains("Usage: cargo xtask"));
    assert!(rendered.contains("CI:\n  classify-scope"));
}
