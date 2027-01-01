use std::fs;

use crate::shared_palette::{
    AppearancePalette, parse_palette_source, region_end_line, region_start_line, run,
    write_palette_regions,
};

const TWO_TOKEN_SOURCE: &str = "light:\n  --ground: \"#f5f4f1\"\n  --ink: \"#1c1b19\"\ndark:\n  --ground: \"#181817\"\n  --ink: \"#eceae4\"\n";

fn two_token_palettes() -> Vec<AppearancePalette> {
    parse_palette_source(TWO_TOKEN_SOURCE).expect("the two-token source parses")
}

/// A stylesheet with one light region and two dark ones, as Observatory has,
/// whose regions hold stale values.
fn stylesheet_with_stale_regions() -> String {
    format!(
        ":root {{\n    {}\n    --ground: #000000;\n    {}\n    --line: #dedcd6;\n}}\n@media (prefers-color-scheme: dark) {{\n  :root {{\n    {}\n    {}\n  }}\n}}\n:root[data-theme=\"dark\"] {{\n  {}\n  {}\n}}\n",
        region_start_line("light"),
        region_end_line("light"),
        region_start_line("dark"),
        region_end_line("dark"),
        region_start_line("dark"),
        region_end_line("dark"),
    )
}

#[test]
fn should_read_both_appearances_in_source_order() {
    let palettes = two_token_palettes();
    assert_eq!(palettes[0].appearance, "light");
    assert_eq!(
        palettes[0].tokens,
        vec![
            ("--ground".to_owned(), "#f5f4f1".to_owned()),
            ("--ink".to_owned(), "#1c1b19".to_owned()),
        ]
    );
    assert_eq!(
        palettes[1].tokens[1],
        ("--ink".to_owned(), "#eceae4".to_owned())
    );
}

#[test]
fn should_write_every_region_at_its_own_indentation_and_keep_the_rest() {
    let written_text =
        write_palette_regions(&stylesheet_with_stale_regions(), &two_token_palettes())
            .expect("every region is well formed");
    assert!(written_text.contains("    --ground: #f5f4f1;\n    --ink: #1c1b19;\n"));
    assert!(!written_text.contains("#000000"));
    assert!(
        written_text.contains("    --line: #dedcd6;\n"),
        "a token outside the region stays"
    );
    assert_eq!(
        written_text.matches("--ground: #181817;").count(),
        2,
        "both dark regions are written"
    );
    assert!(written_text.contains("\n  --ground: #181817;\n  --ink: #eceae4;\n  /* End"));
}

#[test]
fn should_leave_a_stylesheet_already_in_step_unchanged() {
    let palettes = two_token_palettes();
    let written_once = write_palette_regions(&stylesheet_with_stale_regions(), &palettes)
        .expect("every region is well formed");
    let written_twice =
        write_palette_regions(&written_once, &palettes).expect("every region is well formed");
    assert_eq!(written_twice, written_once);
}

#[test]
fn should_refuse_a_dark_palette_that_names_other_tokens() {
    let mismatched_source =
        "light:\n  --ground: \"#f5f4f1\"\n  --ink: \"#1c1b19\"\ndark:\n  --ground: \"#181817\"\n";
    let parse_error =
        parse_palette_source(mismatched_source).expect_err("the dark palette misses --ink");
    assert!(parse_error.contains("same tokens"), "{parse_error}");
}

#[test]
fn should_refuse_a_token_without_the_custom_property_prefix_or_with_two_values() {
    for malformed_source in [
        "light:\n  ground: \"#f5f4f1\"\ndark:\n  ground: \"#181817\"\n",
        "light:\n  --ground: \"#f5f4f1; color: red\"\ndark:\n  --ground: \"#181817\"\n",
        "light:\n  --ground: \"\"\ndark:\n  --ground: \"#181817\"\n",
    ] {
        assert!(
            parse_palette_source(malformed_source).is_err(),
            "{malformed_source}"
        );
    }
}

#[test]
fn should_refuse_a_source_without_a_dark_palette() {
    let light_only_source = "light:\n  --ground: \"#f5f4f1\"\n";
    let parse_error =
        parse_palette_source(light_only_source).expect_err("there is no dark palette");
    assert!(parse_error.contains("`dark`"), "{parse_error}");
}

#[test]
fn should_refuse_a_stylesheet_without_a_dark_region() {
    let light_only_stylesheet = format!(
        ":root {{\n  {}\n  {}\n}}\n",
        region_start_line("light"),
        region_end_line("light")
    );
    let region_error = write_palette_regions(&light_only_stylesheet, &two_token_palettes())
        .expect_err("the dark region is missing");
    assert!(region_error.contains("no dark region"), "{region_error}");
}

#[test]
fn should_refuse_a_region_that_never_closes_or_closes_without_opening() {
    let unclosed_stylesheet = format!(":root {{\n  {}\n}}\n", region_start_line("light"));
    assert!(write_palette_regions(&unclosed_stylesheet, &two_token_palettes()).is_err());
    let unopened_stylesheet = format!(":root {{\n  {}\n}}\n", region_end_line("light"));
    assert!(write_palette_regions(&unopened_stylesheet, &two_token_palettes()).is_err());
}

#[test]
fn should_find_the_repositorys_stylesheets_in_step_with_the_source() {
    let repository_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    run(&repository_root, &["--check".to_owned()])
        .expect("the stylesheets match apps/shared-palette.yaml");
}

#[test]
fn should_report_a_drifted_stylesheet_in_check_mode_and_rewrite_it_otherwise() {
    let scratch_root = tempfile::tempdir().expect("a scratch repository");
    fs::create_dir_all(scratch_root.path().join("apps/thin-talk/web/src")).expect("folders");
    fs::create_dir_all(scratch_root.path().join("apps/daemon-observatory/console"))
        .expect("folders");
    fs::write(
        scratch_root.path().join("apps/shared-palette.yaml"),
        TWO_TOKEN_SOURCE,
    )
    .expect("source");
    for stylesheet_path in [
        "apps/thin-talk/web/src/tokens.css",
        "apps/daemon-observatory/console/console.css",
    ] {
        fs::write(
            scratch_root.path().join(stylesheet_path),
            stylesheet_with_stale_regions(),
        )
        .expect("stylesheet");
    }
    let check_error =
        run(scratch_root.path(), &["--check".to_owned()]).expect_err("both stylesheets are stale");
    assert!(
        check_error.contains("tokens.css") && check_error.contains("console.css"),
        "{check_error}"
    );
    run(scratch_root.path(), &[]).expect("write mode rewrites both");
    run(scratch_root.path(), &["--check".to_owned()]).expect("both now match");
}

#[test]
fn should_refuse_an_unknown_argument() {
    let usage_error =
        run(std::path::Path::new("."), &["--write".to_owned()]).expect_err("only --check is known");
    assert!(usage_error.starts_with("usage:"), "{usage_error}");
}
