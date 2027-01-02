use std::time::Duration;

use super::{TestRunRequest, TestTarget};

fn arguments(command_line: &str) -> Vec<String> {
    command_line.split_whitespace().map(str::to_owned).collect()
}

#[test]
fn should_select_a_named_test_and_explicit_configuration() {
    let request = TestRunRequest::parse(&arguments(
        "--package astronomical-acceptance --test engine_astro_ssd_prompt_cache --features direct-mlx --release --configuration cases.json --filter selected_case --exact --ignored",
    ))
    .expect("the explicit case should parse");
    assert_eq!(request.package, "astronomical-acceptance");
    assert_eq!(
        request.target,
        TestTarget::Integration("engine_astro_ssd_prompt_cache".to_owned())
    );
    assert_eq!(request.profile.as_deref(), Some("release"));
    assert_eq!(request.features.as_deref(), Some("direct-mlx"));
    assert!(request.exact && request.ignored);
}

#[test]
fn should_accept_library_and_all_test_targets_with_custom_profiles() {
    let library_request = TestRunRequest::parse(&arguments(
        "--package test-harness --lib --profile full-debug",
    ))
    .expect("custom profile");
    assert_eq!(library_request.target, TestTarget::Library);
    assert_eq!(library_request.profile.as_deref(), Some("full-debug"));
    let all_tests = TestRunRequest::parse(&arguments(
        "--package astronomical-acceptance --tests --release --ignored",
    ))
    .expect("all ignored cases");
    assert_eq!(all_tests.target, TestTarget::AllTests);
}

#[test]
fn should_reject_missing_values_conflicting_targets_and_unknown_options() {
    for command_line in [
        "",
        "--package",
        "--package selected",
        "--package selected --test",
        "--package selected --lib --test another",
        "--package selected --tests --lib",
        "--package selected --lib --release --profile full-debug",
        "--package selected --lib --configuration",
        "--package selected --lib --exact",
        "--package selected --lib --unknown",
        "--package selected --lib --ignored --ignored",
        "--package selected --package another --lib",
    ] {
        assert!(
            TestRunRequest::parse(&arguments(command_line)).is_err(),
            "unexpectedly accepted {command_line}"
        );
    }
}

#[test]
fn should_accept_without_workspace_binaries_once_and_refuse_it_twice() {
    let request = TestRunRequest::parse(&arguments(
        "--package astronomical-acceptance --test installed_model_contracts --without-workspace-binaries",
    ))
    .expect("one skip flag should parse");
    assert!(request.without_workspace_binaries);
    let repeated = TestRunRequest::parse(&arguments(
        "--package astronomical-acceptance --lib --without-workspace-binaries --without-workspace-binaries",
    ));
    assert!(
        repeated
            .expect_err("a repeated skip flag should be refused")
            .contains("--without-workspace-binaries conflicts with an earlier selection")
    );
}

#[test]
fn should_require_optimized_builds_for_ignored_performance_measurements() {
    assert!(
        TestRunRequest::parse(&arguments(
            "--package astronomical-acceptance --test performance_measurement --ignored",
        ))
        .is_err()
    );
    assert!(
        TestRunRequest::parse(&arguments(
            "--package astronomical-acceptance --test performance_measurement --release --ignored",
        ))
        .is_ok()
    );
}

#[test]
fn should_keep_exact_case_selection_when_listing_ignored_tests() {
    let request = TestRunRequest::parse(&arguments(
        "--package selected --lib --filter selected_case --exact --ignored",
    ))
    .expect("selected test");
    assert_eq!(
        request.listing_arguments(true),
        arguments("--list --format terse selected_case --exact --ignored")
    );
    assert!(
        !request
            .listing_arguments(false)
            .contains(&"--ignored".to_owned())
    );
}

#[test]
fn should_keep_the_default_case_budget_unless_one_is_requested() {
    let default_request = TestRunRequest::parse(&arguments("--package journeys --tests"))
        .expect("the default budget should parse");
    assert_eq!(
        default_request.effective_case_budget(Duration::from_secs(120)),
        Duration::from_secs(120)
    );
    let long_request = TestRunRequest::parse(&arguments(
        "--package journeys --tests --case-budget-seconds 900",
    ))
    .expect("a long budget should parse");
    assert_eq!(
        long_request.effective_case_budget(Duration::from_secs(120)),
        Duration::from_secs(900)
    );
}

#[test]
fn should_accept_the_shortest_case_budget() {
    let shortest_request = TestRunRequest::parse(&arguments(
        "--package journeys --tests --case-budget-seconds 1",
    ))
    .expect("one second is a positive budget");
    assert_eq!(shortest_request.case_budget, Some(Duration::from_secs(1)));
}

#[test]
fn should_reject_a_zero_negative_fractional_or_repeated_case_budget() {
    for command_line in [
        "--package journeys --tests --case-budget-seconds 0",
        "--package journeys --tests --case-budget-seconds -5",
        "--package journeys --tests --case-budget-seconds 1.5",
        "--package journeys --tests --case-budget-seconds soon",
        "--package journeys --tests --case-budget-seconds",
        "--package journeys --tests --case-budget-seconds 5 --case-budget-seconds 6",
    ] {
        assert!(
            TestRunRequest::parse(&arguments(command_line)).is_err(),
            "{command_line} should be rejected"
        );
    }
}
