use crate::contract_catalog::CONTRACT_SPEC;
use crate::measure_catalog::{
    assert_catalog_entries_match_existing_tests, format_catalog_list, load_catalog_entries,
    parse_named_catalog, unknown_catalog_entry_message,
};
use crate::workspace_root_from_manifest_directory;

#[test]
fn should_build_debug_by_default_and_honor_release_or_caller_profile_for_contracts() {
    let contract_entries = parse_named_catalog(
        "contracts:\n  - {name: debug-contract, description: Checks debug parity., test: installed_model_contracts, filter: sample_filter}\n  - {name: fast-contract, description: Checks release parity., test: direct_mlx, filter: fast_filter, release: true, features: []}",
        "contracts",
        "contract",
    )
    .expect("valid contract catalog");

    let debug_test_run_arguments =
        contract_entries[0].test_run_arguments_with_default_release(false, &[]);
    assert!(!debug_test_run_arguments.contains(&"--release".to_owned()));
    assert!(debug_test_run_arguments.contains(&"--ignored".to_owned()));

    let caller_release_arguments = contract_entries[0]
        .test_run_arguments_with_default_release(false, &["--release".to_owned()]);
    assert_eq!(
        caller_release_arguments
            .iter()
            .filter(|argument| *argument == "--release")
            .count(),
        1
    );

    let release_test_run_arguments =
        contract_entries[1].test_run_arguments_with_default_release(false, &[]);
    assert!(release_test_run_arguments.contains(&"--release".to_owned()));
    assert!(!release_test_run_arguments.contains(&"--features".to_owned()));

    let caller_profile_arguments = contract_entries[1]
        .test_run_arguments_with_default_release(false, &["--profile=dev".to_owned()]);
    assert!(!caller_profile_arguments.contains(&"--release".to_owned()));
    assert!(caller_profile_arguments.contains(&"--profile=dev".to_owned()));

    let formatted_list = format_catalog_list(&contract_entries, &CONTRACT_SPEC);
    assert!(
        formatted_list.contains("2 contracts. Run one with `cargo contract NAME`"),
        "{formatted_list}"
    );
}

#[test]
fn should_reject_malformed_contract_catalog_keys_and_hyphenation_boundaries() {
    let invalid_catalogs = [
        (
            "wrong root key",
            "measurements:\n  - {name: sample, description: Checks parity., test: direct_mlx}",
        ),
        (
            "unexpected extra top-level key",
            "contracts:\n  - {name: sample, description: Checks parity., test: direct_mlx}\nextra: []",
        ),
        (
            "trailing hyphen in name",
            "contracts:\n  - {name: sample-, description: Checks parity., test: direct_mlx}",
        ),
        (
            "consecutive hyphens in name",
            "contracts:\n  - {name: sample--entry, description: Checks parity., test: direct_mlx}",
        ),
    ];

    for (failure_case, catalog_yaml) in invalid_catalogs {
        assert!(
            parse_named_catalog(catalog_yaml, "contracts", "contract").is_err(),
            "expected parse_named_catalog to reject {failure_case}"
        );
    }
}

#[test]
fn should_suggest_stripped_legacy_alias_names_and_fall_back_to_list_for_unknown_contracts() {
    let contract_entries = parse_named_catalog(
        "contracts:\n  - {name: paging-answer-parity, description: Checks paging parity., test: installed_model_contracts, filter: whole_model_answer}",
        "contracts",
        "contract",
    )
    .expect("valid contract catalog");

    let test_prefix_hint = unknown_catalog_entry_message(
        &contract_entries,
        "test-paging-answer-parity",
        &CONTRACT_SPEC,
    );
    assert_eq!(
        test_prefix_hint,
        "no contract is named test-paging-answer-parity; did you mean `cargo contract paging-answer-parity`?"
    );

    let verify_prefix_hint = unknown_catalog_entry_message(
        &contract_entries,
        "verify-paging-answer-parity",
        &CONTRACT_SPEC,
    );
    assert_eq!(
        verify_prefix_hint,
        "no contract is named verify-paging-answer-parity; did you mean `cargo contract paging-answer-parity`?"
    );

    let unknown_fallback =
        unknown_catalog_entry_message(&contract_entries, "nonexistent-contract", &CONTRACT_SPEC);
    assert_eq!(
        unknown_fallback,
        "no contract is named nonexistent-contract; `cargo contract --list` prints them all"
    );
}

#[test]
fn should_point_every_shipped_contract_at_a_test_that_still_exists() {
    let repository_root = workspace_root_from_manifest_directory();
    let contract_entries =
        load_catalog_entries(&repository_root, &CONTRACT_SPEC).expect("contracts.yaml should load");
    assert!(
        contract_entries.len() >= 65,
        "expected migrated contracts catalog to hold at least 65 entries, got {}",
        contract_entries.len()
    );
    assert_catalog_entries_match_existing_tests(
        &repository_root,
        &contract_entries,
        &[
            ("astronomical-acceptance", "verification/acceptance/tests"),
            ("flux2-klein", "crates/families/image/flux2-klein/src"),
            ("inkling2", "crates/families/text/inkling2/src"),
            ("model-primitives", "crates/engine/model-primitives/src"),
            ("vision-tower", "crates/tooling/vision-tower/tests"),
        ],
    );
}

#[test]
fn should_keep_cargo_config_toml_free_of_single_filter_test_run_aliases() {
    let repository_root = workspace_root_from_manifest_directory();
    let cargo_config_text = std::fs::read_to_string(repository_root.join(".cargo/config.toml"))
        .expect(".cargo/config.toml must be readable");
    let alias_names = crate::cargo_citations::alias_names(&cargo_config_text);
    assert!(
        alias_names.contains(&"contract".to_owned()),
        ".cargo/config.toml must define `contract = \"xtask contract\"`"
    );
    for config_line in cargo_config_text.lines() {
        let trimmed = config_line.trim_start();
        if trimmed.starts_with('#') || !trimmed.contains(" = \"") {
            continue;
        }
        assert!(
            !(trimmed.contains("test-run") && trimmed.contains("--filter")),
            "single-filter test-run contracts belong in verification/contracts.yaml (`cargo contract`), not .cargo/config.toml: {trimmed}"
        );
        assert!(
            !trimmed.contains("installed_model_contracts"),
            "installed_model_contracts single-case runs belong in verification/contracts.yaml (`cargo contract`), not .cargo/config.toml: {trimmed}"
        );
    }
}
