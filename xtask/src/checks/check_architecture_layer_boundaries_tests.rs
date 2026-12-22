use crate::check_architecture_layer_boundaries::{
    CONTRACTS_WITHOUT_FOUNDATION_RULE, ENGINE_WITHOUT_SERVING_RULE, FAMILY_WITHOUT_TOOLING_RULE,
    FOUNDATION_WITHOUT_ENGINE_RULE, FOUNDATION_WITHOUT_FAMILIES_RULE,
    FOUNDATION_WITHOUT_HARDWARE_RULE, FOUNDATION_WITHOUT_MLX_FORK_RULE,
    FOUNDATION_WITHOUT_MLX_RULE, FOUNDATION_WITHOUT_SERVING_RULE, FOUNDATION_WITHOUT_TOOLING_RULE,
    layer_boundary_violations,
};
use crate::check_architecture_test_support::{metadata_document_for, with_dependencies};

fn clean_layered_packages() -> Vec<(&'static str, &'static str, Vec<&'static str>)> {
    vec![
        (
            "rest-contract",
            "crates/contracts/rest-contract",
            Vec::new(),
        ),
        ("mlx-bridge", "vendor/mlx-bridge", Vec::new()),
        (
            "mlx-c-fork",
            "crates/hardware/mlx-c-fork",
            vec!["mlx-bridge"],
        ),
        (
            "runtime-integration",
            "crates/hardware/runtime-integration",
            vec!["mlx-c-fork"],
        ),
        (
            "memory-policy",
            "crates/foundation/memory-policy",
            vec!["rest-contract"],
        ),
        (
            "engine-core",
            "crates/engine/engine-core",
            vec!["memory-policy", "runtime-integration"],
        ),
        (
            "jangtq2-qwen35",
            "crates/weight-formats/jangtq2-qwen35",
            Vec::new(),
        ),
        (
            "qwen35",
            "crates/families/text/qwen35",
            vec!["engine-core", "jangtq2-qwen35"],
        ),
        (
            "model-serving",
            "crates/serving/model-serving",
            vec!["qwen35", "engine-core"],
        ),
        (
            "quantization",
            "crates/tooling/quantization",
            vec!["engine-core"],
        ),
    ]
}

#[test]
fn should_pass_when_all_layer_boundaries_are_respected() {
    let metadata = metadata_document_for(&clean_layered_packages());
    let violations = layer_boundary_violations(&metadata).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_detect_foundation_reaching_mlx_bindings_or_hardware() {
    let direct_mlx = with_dependencies(
        clean_layered_packages(),
        "memory-policy",
        vec!["mlx-bridge"],
    );
    let mlx_violations = layer_boundary_violations(&metadata_document_for(&direct_mlx)).unwrap();
    assert_eq!(mlx_violations.len(), 1, "{mlx_violations:?}");
    assert_eq!(mlx_violations[0].rule_name, FOUNDATION_WITHOUT_MLX_RULE);
    assert_eq!(
        mlx_violations[0].dependency_chain,
        vec!["memory-policy", "mlx-bridge"]
    );

    let via_hardware = with_dependencies(
        clean_layered_packages(),
        "memory-policy",
        vec!["runtime-integration"],
    );
    let hardware_violations =
        layer_boundary_violations(&metadata_document_for(&via_hardware)).unwrap();
    let rule_names: Vec<&str> = hardware_violations
        .iter()
        .map(|violation| violation.rule_name)
        .collect();
    assert!(rule_names.contains(&FOUNDATION_WITHOUT_MLX_RULE));
    assert!(rule_names.contains(&FOUNDATION_WITHOUT_MLX_FORK_RULE));
    assert!(rule_names.contains(&FOUNDATION_WITHOUT_HARDWARE_RULE));
}

#[test]
fn should_detect_engine_reaching_serving_and_family_reaching_tooling() {
    let engine_to_serving = with_dependencies(
        clean_layered_packages(),
        "engine-core",
        vec!["memory-policy", "model-serving"],
    );
    let serving_violations =
        layer_boundary_violations(&metadata_document_for(&engine_to_serving)).unwrap();
    assert_eq!(serving_violations.len(), 1, "{serving_violations:?}");
    assert_eq!(serving_violations[0].rule_name, ENGINE_WITHOUT_SERVING_RULE);
    assert_eq!(
        serving_violations[0].dependency_chain,
        vec!["engine-core", "model-serving"]
    );

    let mut family_to_tooling = clean_layered_packages();
    family_to_tooling.push((
        "relay-helper",
        "crates/families/text/relay-helper",
        vec!["quantization"],
    ));
    let tooling_violations =
        layer_boundary_violations(&metadata_document_for(&family_to_tooling)).unwrap();
    assert_eq!(tooling_violations.len(), 1, "{tooling_violations:?}");
    assert_eq!(tooling_violations[0].rule_name, FAMILY_WITHOUT_TOOLING_RULE);
    assert_eq!(
        tooling_violations[0].dependency_chain,
        vec!["relay-helper", "quantization"]
    );
}

#[test]
fn should_detect_foundation_reaching_engine_families_serving_or_tooling() {
    for (forbidden_target, expected_rule) in [
        ("engine-core", FOUNDATION_WITHOUT_ENGINE_RULE),
        ("qwen35", FOUNDATION_WITHOUT_FAMILIES_RULE),
        ("model-serving", FOUNDATION_WITHOUT_SERVING_RULE),
        ("quantization", FOUNDATION_WITHOUT_TOOLING_RULE),
    ] {
        let packages = with_dependencies(
            clean_layered_packages(),
            "memory-policy",
            vec!["rest-contract", forbidden_target],
        );
        let violations = layer_boundary_violations(&metadata_document_for(&packages)).unwrap();
        assert!(
            violations
                .iter()
                .any(|violation| violation.rule_name == expected_rule
                    && violation.dependency_chain == vec!["memory-policy", forbidden_target]),
            "expected `{expected_rule}` for memory-policy -> {forbidden_target}, got {violations:?}"
        );
    }
}

#[test]
fn should_detect_contracts_reaching_foundation() {
    let contracts_to_foundation = with_dependencies(
        clean_layered_packages(),
        "rest-contract",
        vec!["memory-policy"],
    );
    let contract_violations =
        layer_boundary_violations(&metadata_document_for(&contracts_to_foundation)).unwrap();
    assert_eq!(contract_violations.len(), 1, "{contract_violations:?}");
    assert_eq!(
        contract_violations[0].rule_name,
        CONTRACTS_WITHOUT_FOUNDATION_RULE
    );
    assert_eq!(
        contract_violations[0].dependency_chain,
        vec!["rest-contract", "memory-policy"]
    );
}

#[test]
fn should_fail_closed_when_any_layer_or_forbidden_crate_is_missing() {
    for (removed_package, expected_error_fragment) in [
        ("rest-contract", "/crates/contracts/"),
        ("memory-policy", "/crates/foundation/"),
        ("model-serving", "/crates/serving/"),
        ("quantization", "/crates/tooling/"),
        ("mlx-bridge", "unknown crate mlx-bridge"),
    ] {
        let filtered_packages: Vec<_> = clean_layered_packages()
            .into_iter()
            .filter(|package| package.0 != removed_package)
            .collect();
        let error = layer_boundary_violations(&metadata_document_for(&filtered_packages))
            .expect_err("missing layer or forbidden crate must fail closed");
        assert!(
            error.contains(expected_error_fragment),
            "removing {removed_package}: expected `{expected_error_fragment}` in `{error}`"
        );
    }
}
