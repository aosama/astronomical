use std::path::Path;

use native_build::identity::probes::ProbeValue;
use native_build::identity::{IdentityScope, NativeBuildProfile};

use super::{
    FingerprintOptions, github_environment_lines, host_from_rustc_version, one_line_text,
    parse_arguments, probe_source_text, resolve_target_triple,
};

fn fingerprint_options(arguments: &[&str]) -> FingerprintOptions {
    parse_arguments(
        Path::new("repository"),
        &arguments
            .iter()
            .map(|argument| (*argument).to_owned())
            .collect::<Vec<_>>(),
    )
    .expect("valid arguments should parse")
    .expect("non-help invocation should return options")
}

fn argument_failure(arguments: &[&str]) -> String {
    parse_arguments(
        Path::new("repository"),
        &arguments
            .iter()
            .map(|argument| (*argument).to_owned())
            .collect::<Vec<_>>(),
    )
    .expect_err("invalid arguments should fail")
}

#[test]
fn should_parse_fingerprint_options_defaults_and_help_flags() {
    let explicit_options = fingerprint_options(&[
        "--target",
        "x86_64-apple-darwin",
        "--profile",
        "core+memory-contract",
        "--explain",
        "selected-repository",
    ]);
    assert_eq!(
        explicit_options.repository_root,
        Path::new("selected-repository")
    );
    assert_eq!(
        explicit_options.profile,
        NativeBuildProfile::CoreMemoryContract
    );
    assert_eq!(explicit_options.scope, IdentityScope::Full);
    assert!(explicit_options.explain);
    assert_eq!(
        explicit_options.target_triple.as_deref(),
        Some("x86_64-apple-darwin")
    );

    let default_options = fingerprint_options(&["--profile", "core"]);
    assert_eq!(default_options.repository_root, Path::new("repository"));
    assert_eq!(default_options.profile, NativeBuildProfile::Core);
    assert_eq!(default_options.scope, IdentityScope::Full);
    assert!(!default_options.explain);
    assert!(!default_options.should_print_github_environment);
    assert_eq!(default_options.target_triple, None);

    let cache_env_options = fingerprint_options(&["--profile", "core", "--cache-environment"]);
    assert!(cache_env_options.should_print_github_environment);
    assert_eq!(cache_env_options.scope, IdentityScope::Full);

    for help_flag in ["--help", "-h"] {
        assert_eq!(
            parse_arguments(Path::new("repository"), &[help_flag.to_owned()]),
            Ok(None)
        );
    }
}

#[test]
fn should_reject_missing_unsupported_conflicting_and_synthetic_cli_arguments() {
    assert_eq!(argument_failure(&[]), "--profile is required");
    assert_eq!(
        argument_failure(&["--profile", "debug"]),
        "unsupported native build profile: debug"
    );

    for option_name in ["--profile", "--target"] {
        assert_eq!(
            argument_failure(&[option_name]),
            format!("{option_name} requires a value")
        );
        for invalid_option_value in ["", " \t", "--explain"] {
            assert_eq!(
                argument_failure(&[option_name, invalid_option_value]),
                format!("{option_name} requires a value")
            );
        }
    }

    for unsupported_option in [
        "--xcode",
        "--sdk",
        "--clang",
        "--cmake",
        "--rustc",
        "--build-type",
    ] {
        assert_eq!(
            argument_failure(&["--profile", "core", unsupported_option, "fixture"]),
            format!("unsupported native fingerprint option: {unsupported_option}")
        );
    }

    assert_eq!(
        argument_failure(&[
            "--profile",
            "core",
            "--target",
            "aarch64-apple-darwin",
            "--target",
            "x86_64-apple-darwin",
        ]),
        "only one --target may be given"
    );
    assert_eq!(
        argument_failure(&["--profile", "core", "first-repository", "second-repository"]),
        "only one repository root may be given"
    );
    assert_eq!(
        argument_failure(&["--profile", "core", "--source-only", "--cache-environment"]),
        "--cache-environment needs the full identity, not --source-only"
    );
}

#[test]
fn should_resolve_target_triple_and_parse_rustc_host_output() {
    assert_eq!(
        resolve_target_triple(
            Some("x86_64-apple-darwin"),
            Some("aarch64-apple-darwin"),
            || panic!("an explicit target must not probe the host"),
        ),
        Ok("x86_64-apple-darwin".to_owned())
    );
    assert_eq!(
        resolve_target_triple(None, Some("aarch64-apple-darwin"), || {
            panic!("Cargo's actual target must not be replaced by the host")
        }),
        Ok("aarch64-apple-darwin".to_owned())
    );
    for absent_or_empty_cargo_target in [None, Some("")] {
        assert_eq!(
            resolve_target_triple(None, absent_or_empty_cargo_target, || {
                Ok("x86_64-unknown-linux-gnu".to_owned())
            }),
            Ok("x86_64-unknown-linux-gnu".to_owned())
        );
    }
    assert_eq!(
        resolve_target_triple(None, None, || Err("host probe failed".to_owned())),
        Err("host probe failed".to_owned())
    );
    assert_eq!(
        resolve_target_triple(None, Some(" \t"), || {
            panic!("a supplied but blank target must fail")
        }),
        Err("the native build target triple must not be blank".to_owned())
    );

    let rustc_version_output =
        "rustc 1.101.0\nbinary: rustc\nhost: x86_64-unknown-linux-gnu\nrelease: 1.101.0\n";
    assert_eq!(
        host_from_rustc_version(rustc_version_output),
        Ok("x86_64-unknown-linux-gnu".to_owned())
    );
    for invalid_rustc_output in ["", "rustc 1.101.0\n", "host: \n", "host: \t\n"] {
        assert_eq!(
            host_from_rustc_version(invalid_rustc_output),
            Err("rustc host probe did not report a target triple".to_owned())
        );
    }
}

#[test]
fn should_build_identity_requests_and_format_probe_explanations_and_github_env() {
    let full_options =
        fingerprint_options(&["--profile", "core", "--target", "x86_64-apple-darwin"]);
    let full_request = full_options
        .request(None, || panic!("the explicit target needs no host probe"))
        .expect("full request builds");
    assert_eq!(
        full_request.overrides.target_triple.as_deref(),
        Some("x86_64-apple-darwin")
    );
    assert_eq!(full_request.overrides.xcode, None);
    assert_eq!(full_request.overrides.sdk, None);
    assert_eq!(full_request.overrides.clang, None);
    assert_eq!(full_request.overrides.cmake, None);
    assert_eq!(full_request.overrides.rustc, None);
    assert_eq!(full_request.overrides.build_type, None);

    let source_only_options = fingerprint_options(&["--source-only", "--profile", "core"]);
    let source_only_request = source_only_options
        .request(Some(" \t"), || {
            panic!("source-only identity must not probe a toolchain")
        })
        .expect("source-only request builds");
    assert_eq!(source_only_request.scope, IdentityScope::SourceOnly);
    assert_eq!(source_only_request.overrides.target_triple, None);

    assert_eq!(
        one_line_text("version=17.0.0\n target=aarch64-apple-darwin \n\n"),
        "version=17.0.0 | target=aarch64-apple-darwin"
    );
    assert_eq!(one_line_text("\n \n"), "");

    for (from_override, expected_source) in [(true, "override"), (false, "live")] {
        let probe_entry = ProbeValue {
            name: "rustc",
            value: "rustc fixture\n".to_owned(),
            from_override,
        };
        assert_eq!(probe_source_text(&probe_entry), expected_source);
    }

    assert_eq!(
        github_environment_lines(
            "feedface",
            Path::new(
                "/home-fixture/Library/Caches/Astronomical/native-builds/v3/entries/feedface"
            )
        ),
        "NATIVE_BUILD_IDENTITY=feedface\n\
         NATIVE_BUILD_ENTRY_DIRECTORY=/home-fixture/Library/Caches/Astronomical/native-builds/v3/entries/feedface\n"
    );
}
