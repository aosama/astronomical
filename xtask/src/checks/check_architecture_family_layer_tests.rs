use crate::check_architecture_family_layer::{
    FAMILY_WITHOUT_OTHER_FAMILY_RULE, FAMILY_WITHOUT_SERVING_RULE, family_layer_violations,
};
use crate::check_architecture_test_support::{
    metadata_document_for, metadata_document_for_with_roles, with_dependencies,
};

const BASE_SUPPORT_ROLES: &[(&str, &str)] = &[
    ("speech", "support"),
    ("image-generation", "support"),
    ("text-generation", "support"),
    ("decision-models", "support"),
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
fn should_allow_kev_reaching_qwen35_only_through_qwen_decision_backbone() {
    let mut bridged_packages = layered_workspace_packages();
    bridged_packages.extend([
        ("qwen35", "crates/families/text/qwen35", vec!["mlx-bridge"]),
        (
            "decision-models",
            "crates/families/decision/decision-models",
            vec!["mlx-bridge"],
        ),
        (
            "qwen-decision-backbone",
            "crates/families/decision/qwen-decision-backbone",
            vec!["decision-models", "qwen35"],
        ),
        (
            "kev",
            "crates/families/decision/kev",
            vec!["decision-models", "qwen-decision-backbone"],
        ),
    ]);
    assert!(
        family_layer_violations(&metadata_with_base_roles(&bridged_packages))
            .unwrap()
            .is_empty()
    );

    let direct_packages = with_dependencies(
        bridged_packages.clone(),
        "kev",
        vec!["decision-models", "qwen35"],
    );
    let violations = family_layer_violations(&metadata_with_base_roles(&direct_packages)).unwrap();
    assert_eq!(violations.len(), 1, "{violations:?}");
    assert_eq!(violations[0].dependency_chain, vec!["kev", "qwen35"]);

    let mut parallel_bypass = with_dependencies(
        bridged_packages.clone(),
        "kev",
        vec!["decision-models", "qwen-decision-backbone", "z-relay"],
    );
    parallel_bypass.push(("z-relay", "crates/foundation/z-relay", vec!["qwen35"]));
    let bypass_violations =
        family_layer_violations(&metadata_with_base_roles(&parallel_bypass)).unwrap();
    assert_eq!(bypass_violations.len(), 1, "{bypass_violations:?}");
    assert_eq!(
        bypass_violations[0].dependency_chain,
        vec!["kev", "z-relay", "qwen35"]
    );

    let mut wrong_source = bridged_packages;
    wrong_source.push((
        "laya",
        "crates/families/decision/laya",
        vec!["decision-models", "qwen-decision-backbone"],
    ));
    let wrong_source_violations =
        family_layer_violations(&metadata_with_base_roles(&wrong_source)).unwrap();
    assert_eq!(
        wrong_source_violations.len(),
        1,
        "{wrong_source_violations:?}"
    );
    assert_eq!(
        wrong_source_violations[0].dependency_chain,
        vec!["laya", "qwen-decision-backbone", "qwen35"]
    );
}
