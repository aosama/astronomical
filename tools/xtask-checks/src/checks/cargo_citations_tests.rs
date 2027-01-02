use super::cargo_citations::{
    CitedCommand, alias_names, citations_in_code, cited_commands, inline_code_spans, is_citable,
    run, violation_line,
};

const CONFIG_WITH_ALIASES: &str = "[build]\nwarnings = \"deny\"\n\n[alias]\n# a comment = \"no\"\nverify = \"check --workspace\"\nmeasure-speed = \"run -p xtask\"\nmeasure-memory = \"run -p xtask\"\n\n[env]\nnot-an-alias = \"1\"\n";

fn exact(command_word: &str) -> CitedCommand {
    CitedCommand::Exact(command_word.to_owned())
}

fn alias_family(alias_prefix: &str) -> CitedCommand {
    CitedCommand::AliasFamily(alias_prefix.to_owned())
}

#[test]
fn should_extract_alias_names_and_validate_exact_and_family_citations() {
    let repository_aliases = alias_names(CONFIG_WITH_ALIASES);
    assert_eq!(
        repository_aliases,
        vec!["verify", "measure-speed", "measure-memory"]
    );
    assert!(alias_names("[build]\nwarnings = \"deny\"\n").is_empty());

    for valid_citation in [
        exact("verify"),
        exact("build"),
        exact("clippy"),
        alias_family("measure-"),
        alias_family("measure"),
    ] {
        assert!(is_citable(&valid_citation, &repository_aliases));
    }
    assert!(!is_citable(
        &exact("retired-fixture-alias"),
        &repository_aliases
    ));
    assert!(!is_citable(&alias_family("retired-"), &repository_aliases));
}

#[test]
fn should_extract_cargo_citations_from_markdown_fences_and_inline_spans_only() {
    assert_eq!(
        inline_code_spans("a `one` b `` c `two` d `open"),
        vec!["one", "two"]
    );
    assert!(inline_code_spans("no spans here").is_empty());

    let markdown_text = "Text mentions cargo textword without a span.\n\n```sh\ncargo build --release\ncargo retired-fixture-alias --flag\n```\n\nRun `cargo verify` before pushing, then `cargo measure-...`.\n";
    assert_eq!(
        cited_commands(markdown_text),
        vec![
            exact("build"),
            exact("retired-fixture-alias"),
            exact("verify"),
            alias_family("measure-"),
        ]
    );
    assert_eq!(cited_commands("```\ncargo build\n"), vec![exact("build")]);

    for placeholder_citation in ["cargo measure-...", "cargo measure-*", "cargo measure-…"] {
        assert_eq!(
            citations_in_code(placeholder_citation),
            vec![alias_family("measure-")]
        );
    }
    assert_eq!(
        citations_in_code("cargo fmt && cargo verify"),
        vec![exact("fmt"), exact("verify")]
    );
    assert_eq!(
        citations_in_code("cargo verify- now"),
        vec![exact("verify")]
    );

    for non_citation in [
        "xcargo build",
        "~/.cargo build",
        "my-cargo build",
        "path/cargo run",
        "cargo --list",
        "cargo +nightly fmt",
        "cargo x",
    ] {
        assert!(citations_in_code(non_citation).is_empty(), "{non_citation}");
    }
}

#[test]
fn should_format_violation_messages_and_reject_unexpected_cli_arguments() {
    assert_eq!(
        violation_line("docs/a.md", &exact("retired-thing")),
        "docs/a.md cites unknown cargo command \"retired-thing\""
    );
    assert_eq!(
        violation_line("docs/a.md", &alias_family("nosuch-")),
        "docs/a.md cites cargo alias family \"nosuch-...\" but no alias starts with \"nosuch-\""
    );

    let sandbox = tempfile::tempdir().expect("a sandbox should be creatable");
    assert_eq!(
        run(sandbox.path(), &["--fix".to_owned()]),
        Err("usage: cargo xtask check-cargo-citations".to_owned())
    );
}
