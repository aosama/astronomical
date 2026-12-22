use crate::check_architecture::architecture_violations;

/// Minimal `cargo metadata` document for a workspace whose packages are the
/// given `(name, dependency names, dependency kind)` tuples. All
/// dependencies of one package share the kind, which is enough for these
/// fixtures.
fn metadata_document_for(packages: &[(&str, Vec<&str>, &str)]) -> String {
    let package_json_entries: Vec<String> = packages
        .iter()
        .map(|(package_name, dependency_names, dependency_kind)| {
            let dependency_json_entries: Vec<String> = dependency_names
                .iter()
                .map(|dependency_name| {
                    format!("{{\"name\":\"{dependency_name}\",\"kind\":\"{dependency_kind}\"}}")
                })
                .collect();
            format!(
                "{{\"name\":\"{package_name}\",\"dependencies\":[{}]}}",
                dependency_json_entries.join(",")
            )
        })
        .collect();
    format!("{{\"packages\":[{}]}}", package_json_entries.join(","))
}

/// Baseline packages covering every rule endpoint with no violations.
fn clean_rule_packages() -> Vec<(&'static str, Vec<&'static str>, &'static str)> {
    vec![
        ("memory-policy", vec!["serde_json"], "normal"),
        ("model-discovery", vec!["serde_json"], "normal"),
        ("model-family-registry", vec!["model-discovery"], "normal"),
        ("mlx-bridge", Vec::new(), "normal"),
        ("mlx-c-fork", Vec::new(), "normal"),
        ("image-generation", vec!["mlx-bridge"], "normal"),
        ("artifact-validation", Vec::new(), "normal"),
        ("engine-core", vec!["mlx-bridge"], "normal"),
        ("qwen35", vec!["mlx-bridge"], "normal"),
        ("decision-models", vec!["mlx-bridge"], "normal"),
        ("quantization", Vec::new(), "normal"),
        ("speech", vec!["mlx-bridge"], "normal"),
        ("model-primitives", vec!["mlx-bridge"], "normal"),
        ("model-serving", Vec::new(), "normal"),
        ("jangtq2-qwen35", vec!["mlx-bridge"], "normal"),
        ("prism-hadamard", Vec::new(), "normal"),
        ("expert-atlas", Vec::new(), "normal"),
        (
            "chat-protocol",
            vec!["chat-template", "ipc-protocol"],
            "normal",
        ),
        (
            "model-library",
            vec!["config", "download-catalog", "ipc-protocol"],
            "normal",
        ),
        ("neural-engine-runtime", vec!["neural-engine"], "normal"),
        ("xtask", Vec::new(), "normal"),
    ]
}

fn metadata_with_overrides(
    overrides: &[(&'static str, Vec<&'static str>, &'static str)],
) -> String {
    let mut packages = clean_rule_packages();
    for (package_name, dependency_names, dependency_kind) in overrides {
        if let Some(existing) = packages.iter_mut().find(|entry| entry.0 == *package_name) {
            existing.1 = dependency_names.clone();
            existing.2 = dependency_kind;
        } else {
            packages.push((package_name, dependency_names.clone(), dependency_kind));
        }
    }
    metadata_document_for(&packages)
}

#[test]
fn should_pass_when_no_rule_crate_reaches_the_forbidden_crate() {
    let metadata_json_text = metadata_with_overrides(&[]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert!(violations.is_empty());
}

#[test]
fn should_detect_a_direct_family_to_serving_dependency() {
    let metadata_json_text = metadata_with_overrides(&[
        (
            "model-serving",
            vec!["mlx-bridge", "jangtq2-qwen35"],
            "normal",
        ),
        ("jangtq2-qwen35", vec!["model-serving"], "normal"),
    ]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule_name, "weight-format-without-serving");
    assert_eq!(
        violations[0].dependency_chain,
        vec!["jangtq2-qwen35", "model-serving"]
    );
}

#[test]
fn should_detect_a_model_primitives_to_serving_dependency() {
    let metadata_json_text = metadata_with_overrides(&[
        (
            "model-primitives",
            vec!["mlx-bridge", "model-serving"],
            "normal",
        ),
        ("model-serving", vec!["model-primitives"], "normal"),
    ]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule_name, "model-primitives-without-serving");
    assert_eq!(
        violations[0].dependency_chain,
        vec!["model-primitives", "model-serving"]
    );
}

#[test]
fn should_detect_a_artifact_validation_to_serving_dependency() {
    let metadata_json_text = metadata_with_overrides(&[
        ("artifact-validation", vec!["model-serving"], "normal"),
        ("model-serving", vec!["artifact-validation"], "normal"),
    ]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(
        violations[0].rule_name,
        "artifact-validation-without-serving"
    );
    assert_eq!(
        violations[0].dependency_chain,
        vec!["artifact-validation", "model-serving"]
    );
}

#[test]
fn should_detect_an_engine_core_to_serving_dependency() {
    let metadata_json_text = metadata_with_overrides(&[
        ("engine-core", vec!["model-serving"], "normal"),
        ("model-serving", vec!["engine-core"], "normal"),
    ]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule_name, "engine-core-without-serving");
    assert_eq!(
        violations[0].dependency_chain,
        vec!["engine-core", "model-serving"]
    );
}

#[test]
fn should_detect_an_engine_core_to_qwen35_family_dependency() {
    let metadata_json_text = metadata_with_overrides(&[("engine-core", vec!["qwen35"], "normal")]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule_name, "engine-core-without-qwen35-family");
    assert_eq!(
        violations[0].dependency_chain,
        vec!["engine-core", "qwen35"]
    );
}

#[test]
fn should_detect_a_qwen35_to_quantizer_dependency() {
    let metadata_json_text =
        metadata_with_overrides(&[("qwen35", vec!["mlx-bridge", "quantization"], "normal")]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule_name, "qwen35-without-quantizer");
    assert_eq!(
        violations[0].dependency_chain,
        vec!["qwen35", "quantization"]
    );
}

#[test]
fn should_detect_new_issue_3198_boundary_violations() {
    for (source_crate, forbidden_crate, expected_rule) in [
        (
            "engine-core",
            "jangtq2-qwen35",
            "engine-core-without-jangtq2",
        ),
        (
            "decision-models",
            "qwen35",
            "decision-models-without-qwen35",
        ),
        (
            "prism-hadamard",
            "model-serving",
            "prism-hadamard-without-serving",
        ),
        (
            "expert-atlas",
            "model-serving",
            "expert-atlas-without-serving",
        ),
        ("xtask", "mlx-bridge", "xtask-without-mlx-bindings"),
        ("xtask", "mlx-c-fork", "xtask-without-mlx-fork-bindings"),
        (
            "chat-protocol",
            "mlx-bridge",
            "chat-protocol-without-mlx-bindings",
        ),
        (
            "chat-protocol",
            "mlx-c-fork",
            "chat-protocol-without-mlx-fork-bindings",
        ),
        (
            "chat-protocol",
            "model-serving",
            "chat-protocol-without-serving",
        ),
    ] {
        let metadata_json_text =
            metadata_with_overrides(&[(source_crate, vec![forbidden_crate], "normal")]);
        let violations = architecture_violations(&metadata_json_text).unwrap();
        assert_eq!(violations.len(), 1, "{expected_rule}: {violations:?}");
        assert_eq!(violations[0].rule_name, expected_rule);
        assert_eq!(
            violations[0].dependency_chain,
            vec![source_crate, forbidden_crate]
        );
    }
}

#[test]
fn should_detect_a_direct_forbidden_fork_dependency() {
    let metadata_json_text =
        metadata_with_overrides(&[("memory-policy", vec!["mlx-c-fork"], "normal")]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(violations[0].rule_name, "policy-without-mlx-fork-bindings");
    assert_eq!(
        violations[0].dependency_chain,
        vec!["memory-policy", "mlx-c-fork"]
    );
}

#[test]
fn should_detect_a_direct_forbidden_dependency() {
    let metadata_json_text =
        metadata_with_overrides(&[("memory-policy", vec!["mlx-bridge"], "normal")]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(
        violations[0].dependency_chain,
        vec!["memory-policy", "mlx-bridge"]
    );
}

#[test]
fn should_detect_a_transitive_forbidden_dependency() {
    let metadata_json_text = metadata_with_overrides(&[
        (
            "memory-policy",
            vec!["astronomical-new-intermediate"],
            "normal",
        ),
        (
            "astronomical-new-intermediate",
            vec!["mlx-bridge"],
            "normal",
        ),
    ]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    assert_eq!(violations.len(), 1);
    assert_eq!(
        violations[0].dependency_chain,
        vec![
            "memory-policy",
            "astronomical-new-intermediate",
            "mlx-bridge"
        ]
    );
}

#[test]
fn should_count_dev_and_build_dependencies_as_reachability_edges() {
    for breach_kind in ["dev", "build"] {
        let metadata_json_text =
            metadata_with_overrides(&[("memory-policy", vec!["mlx-bridge"], breach_kind)]);
        let violations = architecture_violations(&metadata_json_text).unwrap();
        assert_eq!(
            violations.len(),
            1,
            "a {breach_kind} dependency must count as a breach"
        );
    }
}

#[test]
fn should_fail_closed_when_a_rule_source_crate_is_absent() {
    let metadata_json_text =
        metadata_document_for(&[("astronomical-unrelated-crate", Vec::new(), "normal")]);
    let check_outcome = architecture_violations(&metadata_json_text);
    assert!(check_outcome.is_err());
    assert!(
        check_outcome
            .unwrap_err()
            .contains("unknown source crate memory-policy")
    );
}

#[test]
fn should_fail_closed_when_the_forbidden_crate_is_absent() {
    // A renamed forbidden crate would make the rule pass vacuously forever;
    // rename drift must surface as a hard error instead.
    let metadata_json_text = metadata_document_for(&[("memory-policy", Vec::new(), "normal")]);
    let check_outcome = architecture_violations(&metadata_json_text);
    assert!(check_outcome.is_err());
    assert!(
        check_outcome
            .unwrap_err()
            .contains("unknown forbidden crate mlx-bridge")
    );
}

#[test]
fn should_fail_closed_when_the_metadata_is_malformed() {
    for malformed_json_text in ["", "not json", "{\"packages\": 4}"] {
        assert!(
            architecture_violations(malformed_json_text).is_err(),
            "malformed metadata must fail closed: {malformed_json_text}"
        );
    }
}

#[test]
fn should_detect_model_discovery_reaching_the_mlx_bindings_through_another_crate() {
    // The daemon discovers models and never links MLX, so discovery reaching
    // the bindings through any crate fails, with the whole chain named.
    let metadata_json_text = metadata_with_overrides(&[
        ("model-discovery", vec!["expert-atlas"], "normal"),
        ("expert-atlas", vec!["mlx-bridge"], "normal"),
    ]);
    let violations = architecture_violations(&metadata_json_text).unwrap();
    // The family list reaches the bindings through discovery, so both rules
    // fire, each naming its own chain.
    let rule_chains: Vec<(&str, Vec<String>)> = violations
        .iter()
        .map(|violation| (violation.rule_name, violation.dependency_chain.clone()))
        .collect();
    assert_eq!(
        rule_chains,
        vec![
            (
                "model-discovery-without-mlx-bindings",
                vec![
                    "model-discovery".to_owned(),
                    "expert-atlas".to_owned(),
                    "mlx-bridge".to_owned()
                ]
            ),
            (
                "model-family-registry-without-mlx-bindings",
                vec![
                    "model-family-registry".to_owned(),
                    "model-discovery".to_owned(),
                    "expert-atlas".to_owned(),
                    "mlx-bridge".to_owned()
                ]
            ),
        ]
    );
}

#[test]
fn should_forbid_model_library_from_reaching_mlx_or_model_serving() {
    for (forbidden_target, expected_rule) in [
        ("mlx-bridge", "model-library-without-mlx-bindings"),
        ("mlx-c-fork", "model-library-without-mlx-fork-bindings"),
        ("model-serving", "model-library-without-serving"),
    ] {
        let metadata_json_text =
            metadata_with_overrides(&[("model-library", vec![forbidden_target], "normal")]);
        let violations = architecture_violations(&metadata_json_text).unwrap();
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].rule_name, expected_rule);
        assert_eq!(
            violations[0].dependency_chain,
            vec!["model-library", forbidden_target]
        );
    }
}

#[test]
fn should_forbid_neural_engine_runtime_from_reaching_qwen35_serving_or_mlx_fork() {
    for (forbidden_target, expected_rule) in [
        ("qwen35", "neural-engine-runtime-without-qwen35"),
        ("model-serving", "neural-engine-runtime-without-serving"),
        (
            "mlx-c-fork",
            "neural-engine-runtime-without-mlx-fork-bindings",
        ),
    ] {
        let metadata_json_text =
            metadata_with_overrides(&[("neural-engine-runtime", vec![forbidden_target], "normal")]);
        let violations = architecture_violations(&metadata_json_text).unwrap();
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].rule_name, expected_rule);
        assert_eq!(
            violations[0].dependency_chain,
            vec!["neural-engine-runtime", forbidden_target]
        );
    }
}
