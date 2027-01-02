use super::measurement_entry::parse_measurement_catalog;

fn arguments(argument_texts: &[&str]) -> Vec<String> {
    argument_texts
        .iter()
        .map(|argument_text| (*argument_text).to_owned())
        .collect()
}

fn one_entry(entry_fields: &str) -> String {
    format!(
        "measurements:\n  - name: kernel-ceilings\n    description: \"Where the time goes.\"\n{entry_fields}"
    )
}

#[test]
fn should_build_the_usual_invocation_from_a_test_target_and_a_filter() {
    let measurement_entries = parse_measurement_catalog(&one_entry(
        "    test: direct_mlx\n    filter: should_report_the_ceilings\n",
    ))
    .expect("a valid catalog");

    assert_eq!(
        measurement_entries[0].test_run_arguments(&[]),
        arguments(&[
            "--without-workspace-binaries",
            "--package",
            "astronomical-acceptance",
            "--features",
            "direct-mlx",
            "--test",
            "direct_mlx",
            "--release",
            "--ignored",
            "--filter",
            "should_report_the_ceilings",
        ])
    );
}

#[test]
fn should_state_everything_an_entry_sets_apart_from_the_usual() {
    let measurement_entries = parse_measurement_catalog(&one_entry(
        "    package: mlx-performance-profiler\n    lib: true\n    filter: should_report_tf32\n    features: [direct-mlx, performance-measurement]\n    exact: true\n    case_budget_seconds: 900\n    builds_workspace_binaries: true\n",
    ))
    .expect("a valid catalog");

    assert_eq!(
        measurement_entries[0].test_run_arguments(&arguments(&["--configuration", "pack.json"])),
        arguments(&[
            "--package",
            "mlx-performance-profiler",
            "--features",
            "direct-mlx,performance-measurement",
            "--lib",
            "--release",
            "--ignored",
            "--exact",
            "--case-budget-seconds",
            "900",
            "--filter",
            "should_report_tf32",
            "--configuration",
            "pack.json",
        ])
    );
}

#[test]
fn should_let_the_callers_filter_replace_the_entrys_and_stand_in_for_a_missing_one() {
    let with_a_filter = parse_measurement_catalog(&one_entry(
        "    test: direct_mlx\n    filter: every_test_of_the_module\n",
    ))
    .expect("a valid catalog");
    let without_a_filter = parse_measurement_catalog(&one_entry("    test: memory_contracts\n"))
        .expect("a valid catalog");
    let callers_filter = arguments(&["--filter", "should_time_one_fill"]);

    for measurement_entry in [&with_a_filter[0], &without_a_filter[0]] {
        let test_run_arguments = measurement_entry.test_run_arguments(&callers_filter);
        assert_eq!(
            test_run_arguments[test_run_arguments.len() - 2..],
            callers_filter[..]
        );
        assert!(!test_run_arguments.contains(&"every_test_of_the_module".to_owned()));
    }
    assert!(
        !without_a_filter[0]
            .test_run_arguments(&[])
            .contains(&"--filter".to_owned()),
        "an entry without a filter passes none"
    );
}

#[test]
fn should_refuse_a_catalog_whose_list_or_runs_would_mislead() {
    let long_description = "x".repeat(281);
    let invalid_catalogs = [
        ("not a catalog", "measurements: 7".to_owned()),
        (
            "a name twice",
            "measurements:\n  - {name: a, description: d, test: t}\n  - {name: a, description: d, test: t}".to_owned(),
        ),
        (
            "a name with capitals",
            "measurements:\n  - {name: Kernel, description: d, test: t}".to_owned(),
        ),
        (
            "a name that reads as an option",
            "measurements:\n  - {name: --list, description: d, test: t}".to_owned(),
        ),
        (
            "a blank description",
            "measurements:\n  - {name: a, description: \"  \", test: t}".to_owned(),
        ),
        (
            "a description that has grown into documentation",
            format!("measurements:\n  - {{name: a, description: {long_description}, test: t}}"),
        ),
        (
            "neither a test target nor lib",
            "measurements:\n  - {name: a, description: d}".to_owned(),
        ),
        (
            "a test target and lib together",
            "measurements:\n  - {name: a, description: d, test: t, lib: true}".to_owned(),
        ),
        (
            "an unknown field",
            "measurements:\n  - {name: a, description: d, test: t, status: archived}".to_owned(),
        ),
    ];

    for (what_is_wrong, invalid_catalog) in invalid_catalogs {
        assert!(
            parse_measurement_catalog(&invalid_catalog).is_err(),
            "should refuse {what_is_wrong}"
        );
    }
}

#[test]
fn should_accept_a_description_of_exactly_the_longest_length() {
    let longest_description = "x".repeat(280);

    let measurement_entries = parse_measurement_catalog(&format!(
        "measurements:\n  - {{name: a, description: {longest_description}, test: t}}"
    ))
    .expect("the boundary is allowed");

    assert_eq!(measurement_entries[0].description.len(), 280);
}
