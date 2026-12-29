use crate::check_architecture::architecture_violations;

/// Minimal `cargo metadata` document for a workspace whose packages are the
/// given `(name, dependency names, dependency kind)` tuples.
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
            existing.1.clone_from(dependency_names);
            existing.2 = dependency_kind;
        } else {
            packages.push((package_name, dependency_names.clone(), dependency_kind));
        }
    }
    metadata_document_for(&packages)
}

fn assert_single_rule_breaches(breach_cases: &[(&'static str, &'static str, &str)]) {
    for (source_crate, forbidden_crate, expected_rule) in breach_cases {
        let metadata_json_text =
            metadata_with_overrides(&[(source_crate, vec![forbidden_crate], "normal")]);
        let violations =
            architecture_violations(&metadata_json_text).expect("override metadata parses");
        assert_eq!(violations.len(), 1, "{expected_rule}: {violations:?}");
        assert_eq!(violations[0].rule_name, *expected_rule);
        assert_eq!(
            violations[0].dependency_chain,
            vec![*source_crate, *forbidden_crate]
        );
    }
}

#[test]
fn should_pass_clean_workspace_and_detect_serving_engine_and_family_layer_breaches() {
    assert!(
        architecture_violations(&metadata_with_overrides(&[]))
            .expect("clean baseline parses")
            .is_empty()
    );

    assert_single_rule_breaches(&[
        (
            "jangtq2-qwen35",
            "model-serving",
            "weight-format-without-serving",
        ),
        (
            "model-primitives",
            "model-serving",
            "model-primitives-without-serving",
        ),
        (
            "artifact-validation",
            "model-serving",
            "artifact-validation-without-serving",
        ),
        (
            "engine-core",
            "model-serving",
            "engine-core-without-serving",
        ),
        ("engine-core", "qwen35", "engine-core-without-qwen35-family"),
        ("qwen35", "quantization", "qwen35-without-quantizer"),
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
    ]);
}

#[test]
fn should_forbid_non_engine_crates_from_reaching_mlx_bindings_or_serving() {
    assert_single_rule_breaches(&[
        ("memory-policy", "mlx-bridge", "policy-without-mlx-bindings"),
        (
            "memory-policy",
            "mlx-c-fork",
            "policy-without-mlx-fork-bindings",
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
        (
            "model-library",
            "mlx-bridge",
            "model-library-without-mlx-bindings",
        ),
        (
            "model-library",
            "mlx-c-fork",
            "model-library-without-mlx-fork-bindings",
        ),
        (
            "model-library",
            "model-serving",
            "model-library-without-serving",
        ),
        (
            "neural-engine-runtime",
            "qwen35",
            "neural-engine-runtime-without-qwen35",
        ),
        (
            "neural-engine-runtime",
            "model-serving",
            "neural-engine-runtime-without-serving",
        ),
        (
            "neural-engine-runtime",
            "mlx-c-fork",
            "neural-engine-runtime-without-mlx-fork-bindings",
        ),
    ]);
}

#[test]
fn should_detect_transitive_and_dev_or_build_dependency_breaches() {
    let policy_transitive = metadata_with_overrides(&[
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
    let policy_violations =
        architecture_violations(&policy_transitive).expect("transitive metadata parses");
    assert_eq!(policy_violations.len(), 1);
    assert_eq!(
        policy_violations[0].dependency_chain,
        vec![
            "memory-policy",
            "astronomical-new-intermediate",
            "mlx-bridge",
        ]
    );

    // The daemon discovers models and never links MLX, so any transitive path must name the chain.
    let discovery_transitive = metadata_with_overrides(&[
        ("model-discovery", vec!["expert-atlas"], "normal"),
        ("expert-atlas", vec!["mlx-bridge"], "normal"),
    ]);
    let discovery_violations =
        architecture_violations(&discovery_transitive).expect("discovery metadata parses");
    assert_eq!(discovery_violations.len(), 1);
    assert_eq!(
        discovery_violations[0].rule_name,
        "model-discovery-without-mlx-bindings"
    );
    assert_eq!(
        discovery_violations[0].dependency_chain,
        vec!["model-discovery", "expert-atlas", "mlx-bridge"]
    );

    for dependency_kind in ["dev", "build"] {
        let edge_metadata =
            metadata_with_overrides(&[("memory-policy", vec!["mlx-bridge"], dependency_kind)]);
        assert_eq!(
            architecture_violations(&edge_metadata)
                .expect("edge metadata parses")
                .len(),
            1
        );
    }
}

#[test]
fn should_fail_closed_when_metadata_is_malformed_or_rule_crates_are_renamed() {
    let missing_source =
        metadata_document_for(&[("astronomical-unrelated-crate", Vec::new(), "normal")]);
    assert!(
        architecture_violations(&missing_source)
            .expect_err("missing source crate must fail")
            .contains("unknown source crate memory-policy")
    );

    // A renamed forbidden crate would otherwise let the rule pass vacuously forever.
    let missing_forbidden = metadata_document_for(&[("memory-policy", Vec::new(), "normal")]);
    assert!(
        architecture_violations(&missing_forbidden)
            .expect_err("missing forbidden crate must fail")
            .contains("unknown forbidden crate mlx-bridge")
    );

    for malformed_json_text in ["", "not json", "{\"packages\": 4}"] {
        assert!(architecture_violations(malformed_json_text).is_err());
    }
}
