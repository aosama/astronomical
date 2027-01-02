use crate::check_architecture_family_layer::{
    FAMILY_LAYER_RULE_NAMES, FAMILY_WITHOUT_OTHER_FAMILY_RULE, FAMILY_WITHOUT_SERVING_RULE,
    SUPPORT_CRATE_DEPENDENCY_CEILING_RULE, family_layer_violations,
};
use crate::check_architecture_test_support::{
    metadata_document_for, metadata_document_for_with_roles, with_dependencies,
};

const BASE_SUPPORT_ROLES: &[(&str, &str)] = &[
    ("speech", "support"),
    ("image-generation", "support"),
    ("text-generation", "support"),
    ("decision-models", "support"),
    ("qwen-backbone", "support"),
    ("qwen-decision-backbone", "support"),
];

/// A speech kind with its shell and two families, an image kind with its
/// shell and one family, and the serving crate above them all.
fn layered_workspace_packages() -> Vec<(&'static str, &'static str, Vec<&'static str>)> {
    vec![
        (
            "speech",
            "crates/families/speech/speech",
            vec!["mlx-bridge"],
        ),
        ("kokoro", "crates/families/speech/kokoro", vec!["speech"]),
        ("phonon", "crates/families/speech/phonon", vec!["speech"]),
        (
            "image-generation",
            "crates/families/image/image-generation",
            vec!["mlx-bridge"],
        ),
        (
            "text-generation",
            "crates/families/text/text-generation",
            vec!["mlx-bridge"],
        ),
        (
            "flux2-klein",
            "crates/families/image/flux2-klein",
            vec!["image-generation"],
        ),
        ("mlx-bridge", "vendor/mlx-bridge", Vec::new()),
        (
            "model-serving",
            "crates/serving/model-serving",
            vec!["speech", "kokoro", "phonon", "flux2-klein"],
        ),
    ]
}

fn metadata_with_base_roles(packages: &[(&str, &str, Vec<&str>)]) -> String {
    metadata_document_for_with_roles(packages, BASE_SUPPORT_ROLES)
}

#[test]
fn should_pass_a_layout_where_families_reach_only_their_shell() {
    let metadata_json_text = metadata_with_base_roles(&layered_workspace_packages());
    let violations = family_layer_violations(&metadata_json_text).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_detect_one_family_depending_on_another_of_its_kind() {
    let packages = with_dependencies(
        layered_workspace_packages(),
        "kokoro",
        vec!["speech", "phonon"],
    );
    let violations = family_layer_violations(&metadata_with_base_roles(&packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(violations[0].rule_name, FAMILY_WITHOUT_OTHER_FAMILY_RULE);
    assert_eq!(violations[0].dependency_chain, vec!["kokoro", "phonon"]);
}

#[test]
fn should_detect_a_family_crate_reaching_the_serving_crate() {
    let packages = with_dependencies(
        layered_workspace_packages(),
        "flux2-klein",
        vec!["image-generation", "model-serving"],
    );
    // Clear model-serving's outgoing edges so this test isolates the serving
    // rule rather than also tripping cross-kind family reachability through it.
    let packages = with_dependencies(packages, "model-serving", Vec::new());
    let violations = family_layer_violations(&metadata_with_base_roles(&packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(violations[0].rule_name, FAMILY_WITHOUT_SERVING_RULE);
    assert_eq!(
        violations[0].dependency_chain,
        vec!["flux2-klein", "model-serving"]
    );
}

#[test]
fn should_detect_a_shell_crate_reaching_the_serving_crate_through_another_crate() {
    let mut packages = with_dependencies(
        layered_workspace_packages(),
        "speech",
        vec!["mlx-bridge", "relay"],
    );
    packages.push(("relay", "crates/engine/relay", vec!["model-serving"]));
    let violations = family_layer_violations(&metadata_with_base_roles(&packages)).unwrap();
    let serving_chains: Vec<&Vec<String>> = violations
        .iter()
        .filter(|violation| violation.rule_name == FAMILY_WITHOUT_SERVING_RULE)
        .map(|violation| &violation.dependency_chain)
        .collect();
    assert_eq!(
        serving_chains,
        vec![
            &vec!["kokoro", "speech", "relay", "model-serving"],
            &vec!["phonon", "speech", "relay", "model-serving"],
            &vec!["speech", "relay", "model-serving"],
        ],
        "{violations:?}"
    );
    assert_eq!(violations.len(), 7, "{violations:?}");
}

#[test]
fn should_allow_families_of_different_kinds_to_share_a_foundation_crate() {
    let packages = with_dependencies(
        layered_workspace_packages(),
        "kokoro",
        vec!["speech", "mlx-bridge"],
    );
    let violations = family_layer_violations(&metadata_with_base_roles(&packages)).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_ignore_a_manifest_nested_deeper_than_a_crate_folder() {
    let mut packages = layered_workspace_packages();
    packages.push((
        "speech-fixture",
        "crates/families/speech/speech/fixtures",
        vec!["model-serving"],
    ));
    let violations = family_layer_violations(&metadata_with_base_roles(&packages)).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_fail_closed_when_no_crate_or_no_family_or_unknown_role_is_present() {
    let no_families = metadata_document_for(&[
        ("mlx-bridge", "vendor/mlx-bridge", Vec::new()),
        ("model-serving", "crates/serving/model-serving", Vec::new()),
    ]);
    assert!(
        family_layer_violations(&no_families)
            .unwrap_err()
            .contains("no crate sits under")
    );

    let only_support = metadata_with_base_roles(&[
        ("speech", "crates/families/speech/speech", Vec::new()),
        ("model-serving", "crates/serving/model-serving", Vec::new()),
    ]);
    assert!(
        family_layer_violations(&only_support)
            .unwrap_err()
            .contains("no model family crate sits under")
    );

    let unknown_role = metadata_document_for_with_roles(
        &layered_workspace_packages(),
        &[("speech", "unknown-role")],
    );
    assert!(
        family_layer_violations(&unknown_role)
            .unwrap_err()
            .contains("unsupported family-role `unknown-role`")
    );

    let without_serving: Vec<_> = layered_workspace_packages()
        .into_iter()
        .filter(|package| package.0 != "model-serving")
        .collect();
    assert!(
        family_layer_violations(&metadata_with_base_roles(&without_serving))
            .unwrap_err()
            .contains("unknown crate model-serving")
    );

    let missing_manifest_path =
        "{\"packages\":[{\"name\":\"speech\",\"dependencies\":[]}]}".to_owned();
    assert!(
        family_layer_violations(&missing_manifest_path)
            .unwrap_err()
            .contains("has no manifest_path")
    );
}

#[test]
fn should_detect_unsanctioned_cross_kind_family_dependency() {
    let packages = with_dependencies(
        layered_workspace_packages(),
        "kokoro",
        vec!["speech", "flux2-klein"],
    );
    let violations = family_layer_violations(&metadata_with_base_roles(&packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(violations[0].rule_name, FAMILY_WITHOUT_OTHER_FAMILY_RULE);
    assert_eq!(
        violations[0].dependency_chain,
        vec!["kokoro", "flux2-klein"]
    );
}

#[test]
fn should_allow_kev_reaching_shared_qwen_backbone_and_reject_any_path_to_qwen35() {
    let mut shared_backbone_packages = layered_workspace_packages();
    shared_backbone_packages.extend([
        (
            "qwen-backbone",
            "crates/families/text/qwen-backbone",
            vec!["mlx-bridge"],
        ),
        (
            "qwen35",
            "crates/families/text/qwen35",
            vec!["qwen-backbone"],
        ),
        (
            "decision-models",
            "crates/families/decision/decision-models",
            vec!["mlx-bridge"],
        ),
        (
            "qwen-decision-backbone",
            "crates/families/decision/qwen-decision-backbone",
            vec!["decision-models", "qwen-backbone"],
        ),
        (
            "kev",
            "crates/families/decision/kev",
            vec!["decision-models", "qwen-decision-backbone"],
        ),
    ]);
    assert!(
        family_layer_violations(&metadata_with_base_roles(&shared_backbone_packages))
            .unwrap()
            .is_empty()
    );

    let retired_bridge_packages = with_dependencies(
        shared_backbone_packages.clone(),
        "qwen-decision-backbone",
        vec!["decision-models", "qwen35"],
    );
    let bridge_violations =
        family_layer_violations(&metadata_with_base_roles(&retired_bridge_packages)).unwrap();
    assert_eq!(bridge_violations.len(), 1, "{bridge_violations:?}");
    assert_eq!(
        bridge_violations[0].dependency_chain,
        vec!["kev", "qwen-decision-backbone", "qwen35"]
    );

    let direct_packages = with_dependencies(
        shared_backbone_packages,
        "kev",
        vec!["decision-models", "qwen35"],
    );
    let direct_violations =
        family_layer_violations(&metadata_with_base_roles(&direct_packages)).unwrap();
    assert_eq!(direct_violations.len(), 1, "{direct_violations:?}");
    assert_eq!(direct_violations[0].dependency_chain, vec!["kev", "qwen35"]);
}

#[test]
fn should_list_all_three_family_layer_rules() {
    assert_eq!(
        FAMILY_LAYER_RULE_NAMES,
        [
            FAMILY_WITHOUT_SERVING_RULE,
            FAMILY_WITHOUT_OTHER_FAMILY_RULE,
            SUPPORT_CRATE_DEPENDENCY_CEILING_RULE,
        ]
    );
}

#[test]
fn should_allow_support_crate_staying_within_dependency_ceiling() {
    let mut packages = layered_workspace_packages();
    packages.extend([
        (
            "astro-expert-cache",
            "crates/engine/astro-expert-cache",
            Vec::new(),
        ),
        (
            "expert-atlas",
            "crates/weight-formats/expert-atlas",
            Vec::new(),
        ),
        ("neural-engine", "crates/hardware/neural-engine", Vec::new()),
        (
            "prism-hadamard",
            "crates/weight-formats/prism-hadamard",
            Vec::new(),
        ),
        (
            "qwen4-ngram-store",
            "crates/engine/qwen4-ngram-store",
            Vec::new(),
        ),
    ]);
    let violations = family_layer_violations(&metadata_with_base_roles(&packages)).unwrap();
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn should_detect_transitive_support_crate_dependency_ceiling_violations_across_edge_kinds() {
    let mut packages = layered_workspace_packages();
    packages.extend([
        (
            "support-relay",
            "crates/engine/support-relay",
            vec!["neural-engine"],
        ),
        ("neural-engine", "crates/hardware/neural-engine", Vec::new()),
        (
            "prism-hadamard",
            "crates/weight-formats/prism-hadamard",
            Vec::new(),
        ),
    ]);
    let transitive_packages = with_dependencies(
        packages.clone(),
        "text-generation",
        vec!["mlx-bridge", "support-relay"],
    );
    let violations =
        family_layer_violations(&metadata_with_base_roles(&transitive_packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(
        violations[0].rule_name,
        SUPPORT_CRATE_DEPENDENCY_CEILING_RULE
    );
    assert_eq!(
        violations[0].dependency_chain,
        vec!["text-generation", "support-relay", "neural-engine"]
    );

    for dependency_kind in ["normal", "build", "dev"] {
        let metadata_json_text = format!(
            "{{\"packages\":[\
{{\"name\":\"speech\",\"manifest_path\":\"/workspace/crates/families/speech/speech/Cargo.toml\",\"dependencies\":[],\"metadata\":{{\"astronomical\":{{\"family-role\":\"support\"}}}}}},\
{{\"name\":\"kokoro\",\"manifest_path\":\"/workspace/crates/families/speech/kokoro/Cargo.toml\",\"dependencies\":[]}},\
{{\"name\":\"model-serving\",\"manifest_path\":\"/workspace/crates/serving/model-serving/Cargo.toml\",\"dependencies\":[]}},\
{{\"name\":\"prism-hadamard\",\"manifest_path\":\"/workspace/crates/weight-formats/prism-hadamard/Cargo.toml\",\"dependencies\":[]}},\
{{\"name\":\"text-generation\",\"manifest_path\":\"/workspace/crates/families/text/text-generation/Cargo.toml\",\"dependencies\":[{{\"name\":\"prism-hadamard\",\"kind\":\"{dependency_kind}\"}}],\"metadata\":{{\"astronomical\":{{\"family-role\":\"support\"}}}}}}\
]}}"
        );
        let edge_violations = family_layer_violations(&metadata_json_text).unwrap();
        assert_eq!(
            edge_violations.len(),
            1,
            "{dependency_kind}: {edge_violations:?}"
        );
        assert_eq!(
            edge_violations[0].rule_name,
            SUPPORT_CRATE_DEPENDENCY_CEILING_RULE
        );
        assert_eq!(
            edge_violations[0].dependency_chain,
            vec!["text-generation", "prism-hadamard"]
        );
    }
}

#[test]
fn should_skip_pending_qwen_format_and_fail_closed_when_text_generation_is_absent() {
    let packages_without_qwen_format = layered_workspace_packages();
    assert!(
        !packages_without_qwen_format
            .iter()
            .any(|package| package.0 == "qwen-format")
    );
    assert!(
        family_layer_violations(&metadata_with_base_roles(&packages_without_qwen_format))
            .unwrap()
            .is_empty()
    );

    let packages_without_text_generation: Vec<_> = layered_workspace_packages()
        .into_iter()
        .filter(|package| package.0 != "text-generation")
        .collect();
    let error_message =
        family_layer_violations(&metadata_with_base_roles(&packages_without_text_generation))
            .unwrap_err();
    assert!(
        error_message.contains("unknown support crate text-generation"),
        "{error_message}"
    );
}
