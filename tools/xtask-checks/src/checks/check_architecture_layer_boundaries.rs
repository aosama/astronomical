//! Layer-boundary rules for `cargo xtask check-architecture` (issue #3430).
//!
//! Enforces strict downward layer invariants across the workspace folders:
//! - `crates/foundation/` stays pure Rust and never reaches MLX bindings or
//!   `crates/hardware/`;
//! - `crates/engine/` sits strictly below `crates/serving/`;
//! - `crates/families/` never depends upward on `crates/tooling/`.

use std::collections::{BTreeMap, BTreeSet};

use crate::check_architecture::{
    ArchitectureViolation, dependency_graph_from_metadata, package_manifest_paths,
    reachability_violations,
};

const CONTRACTS_LAYER_MARKER: &str = "/crates/contracts/";
const FOUNDATION_LAYER_MARKER: &str = "/crates/foundation/";
const HARDWARE_LAYER_MARKER: &str = "/crates/hardware/";
const ENGINE_LAYER_MARKER: &str = "/crates/engine/";
const SERVING_LAYER_MARKER: &str = "/crates/serving/";
const FAMILY_LAYER_MARKER: &str = "/crates/families/";
const TOOLING_LAYER_MARKER: &str = "/crates/tooling/";

pub(crate) const CONTRACTS_WITHOUT_FOUNDATION_RULE: &str = "contracts-without-foundation";
const CONTRACTS_WITHOUT_FOUNDATION_RATIONALE: &str = "wire and protocol crates under crates/contracts/ sit at layer 0 below crates/foundation/ and must never reach upward into foundation crates";

pub(crate) const FOUNDATION_WITHOUT_MLX_RULE: &str = "foundation-without-mlx-bindings";
const FOUNDATION_WITHOUT_MLX_RATIONALE: &str = "every crate under crates/foundation/ must stay pure Rust and free of MLX bindings so daemons and tooling never link the native GPU runtime";

pub(crate) const FOUNDATION_WITHOUT_MLX_FORK_RULE: &str = "foundation-without-mlx-fork-bindings";
const FOUNDATION_WITHOUT_MLX_FORK_RATIONALE: &str = "every crate under crates/foundation/ must stay free of MLX fork bindings so pure-Rust primitives never pull native linkage";

pub(crate) const FOUNDATION_WITHOUT_HARDWARE_RULE: &str = "foundation-without-hardware";
const FOUNDATION_WITHOUT_HARDWARE_RATIONALE: &str = "every crate under crates/foundation/ sits below crates/hardware/ and must not reach native GPU or Neural Engine crates";

pub(crate) const FOUNDATION_WITHOUT_ENGINE_RULE: &str = "foundation-without-engine";
const FOUNDATION_WITHOUT_ENGINE_RATIONALE: &str = "every crate under crates/foundation/ sits below crates/engine/ so daemons and discovery never pull in engine internals";

pub(crate) const FOUNDATION_WITHOUT_FAMILIES_RULE: &str = "foundation-without-families";
const FOUNDATION_WITHOUT_FAMILIES_RATIONALE: &str = "every crate under crates/foundation/ sits below crates/families/ so model discovery and config never depend on model family crates";

pub(crate) const FOUNDATION_WITHOUT_SERVING_RULE: &str = "foundation-without-serving";
const FOUNDATION_WITHOUT_SERVING_RATIONALE: &str = "every crate under crates/foundation/ sits below crates/serving/ and must never depend on the serving orchestration layer";

pub(crate) const FOUNDATION_WITHOUT_TOOLING_RULE: &str = "foundation-without-tooling";
const FOUNDATION_WITHOUT_TOOLING_RATIONALE: &str = "every crate under crates/foundation/ sits below crates/tooling/ and must never depend on offline or auxiliary tooling crates";

pub(crate) const ENGINE_WITHOUT_SERVING_RULE: &str = "engine-without-serving";
const ENGINE_WITHOUT_SERVING_RATIONALE: &str = "every crate under crates/engine/ sits below crates/serving/ and must not reach the serving orchestration layer";

pub(crate) const FAMILY_WITHOUT_TOOLING_RULE: &str = "family-without-tooling";
const FAMILY_WITHOUT_TOOLING_RATIONALE: &str = "model families under crates/families/ must not depend on offline or auxiliary tools under crates/tooling/";

/// Every layer-boundary rule this module checks, for the checker's pass lines.
pub(crate) const LAYER_BOUNDARY_RULE_NAMES: [&str; 10] = [
    CONTRACTS_WITHOUT_FOUNDATION_RULE,
    FOUNDATION_WITHOUT_MLX_RULE,
    FOUNDATION_WITHOUT_MLX_FORK_RULE,
    FOUNDATION_WITHOUT_HARDWARE_RULE,
    FOUNDATION_WITHOUT_ENGINE_RULE,
    FOUNDATION_WITHOUT_FAMILIES_RULE,
    FOUNDATION_WITHOUT_SERVING_RULE,
    FOUNDATION_WITHOUT_TOOLING_RULE,
    ENGINE_WITHOUT_SERVING_RULE,
    FAMILY_WITHOUT_TOOLING_RULE,
];

struct LayerToLayerRule {
    rule_name: &'static str,
    source_layer_marker: &'static str,
    forbidden_layer_marker: &'static str,
    rationale: &'static str,
}

const LAYER_TO_LAYER_RULES: &[LayerToLayerRule] = &[
    LayerToLayerRule {
        rule_name: CONTRACTS_WITHOUT_FOUNDATION_RULE,
        source_layer_marker: CONTRACTS_LAYER_MARKER,
        forbidden_layer_marker: FOUNDATION_LAYER_MARKER,
        rationale: CONTRACTS_WITHOUT_FOUNDATION_RATIONALE,
    },
    LayerToLayerRule {
        rule_name: FOUNDATION_WITHOUT_HARDWARE_RULE,
        source_layer_marker: FOUNDATION_LAYER_MARKER,
        forbidden_layer_marker: HARDWARE_LAYER_MARKER,
        rationale: FOUNDATION_WITHOUT_HARDWARE_RATIONALE,
    },
    LayerToLayerRule {
        rule_name: FOUNDATION_WITHOUT_ENGINE_RULE,
        source_layer_marker: FOUNDATION_LAYER_MARKER,
        forbidden_layer_marker: ENGINE_LAYER_MARKER,
        rationale: FOUNDATION_WITHOUT_ENGINE_RATIONALE,
    },
    LayerToLayerRule {
        rule_name: FOUNDATION_WITHOUT_FAMILIES_RULE,
        source_layer_marker: FOUNDATION_LAYER_MARKER,
        forbidden_layer_marker: FAMILY_LAYER_MARKER,
        rationale: FOUNDATION_WITHOUT_FAMILIES_RATIONALE,
    },
    LayerToLayerRule {
        rule_name: FOUNDATION_WITHOUT_SERVING_RULE,
        source_layer_marker: FOUNDATION_LAYER_MARKER,
        forbidden_layer_marker: SERVING_LAYER_MARKER,
        rationale: FOUNDATION_WITHOUT_SERVING_RATIONALE,
    },
    LayerToLayerRule {
        rule_name: FOUNDATION_WITHOUT_TOOLING_RULE,
        source_layer_marker: FOUNDATION_LAYER_MARKER,
        forbidden_layer_marker: TOOLING_LAYER_MARKER,
        rationale: FOUNDATION_WITHOUT_TOOLING_RATIONALE,
    },
    LayerToLayerRule {
        rule_name: ENGINE_WITHOUT_SERVING_RULE,
        source_layer_marker: ENGINE_LAYER_MARKER,
        forbidden_layer_marker: SERVING_LAYER_MARKER,
        rationale: ENGINE_WITHOUT_SERVING_RATIONALE,
    },
    LayerToLayerRule {
        rule_name: FAMILY_WITHOUT_TOOLING_RULE,
        source_layer_marker: FAMILY_LAYER_MARKER,
        forbidden_layer_marker: TOOLING_LAYER_MARKER,
        rationale: FAMILY_WITHOUT_TOOLING_RATIONALE,
    },
];

/// Checks all folder-level layer boundary rules against a
/// `cargo metadata --format-version 1` document. Fails closed when any
/// referenced layer folder or forbidden crate is absent from the workspace.
pub(crate) fn layer_boundary_violations(
    metadata_json_text: &str,
) -> Result<Vec<ArchitectureViolation>, String> {
    let dependency_graph = dependency_graph_from_metadata(metadata_json_text)?;
    let package_manifests = package_manifest_paths(metadata_json_text)?;
    let foundation_crates = required_layer_crates(&package_manifests, FOUNDATION_LAYER_MARKER)?;
    let mut violations = Vec::new();
    for (forbidden_crate, rule_name, rationale) in [
        (
            "mlx-bridge",
            FOUNDATION_WITHOUT_MLX_RULE,
            FOUNDATION_WITHOUT_MLX_RATIONALE,
        ),
        (
            "mlx-c-fork",
            FOUNDATION_WITHOUT_MLX_FORK_RULE,
            FOUNDATION_WITHOUT_MLX_FORK_RATIONALE,
        ),
    ] {
        require_crate_in_graph(&dependency_graph, forbidden_crate, rule_name)?;
        violations.extend(reachability_violations(
            &dependency_graph,
            foundation_crates.iter().map(String::as_str),
            forbidden_crate,
            rule_name,
            rationale,
        ));
    }
    for layer_rule in LAYER_TO_LAYER_RULES {
        violations.extend(check_layer_to_layer_rule(
            &dependency_graph,
            &package_manifests,
            layer_rule,
        )?);
    }
    Ok(violations)
}

fn check_layer_to_layer_rule(
    dependency_graph: &BTreeMap<String, BTreeSet<String>>,
    package_manifests: &[(String, String)],
    layer_rule: &LayerToLayerRule,
) -> Result<Vec<ArchitectureViolation>, String> {
    let source_crates = required_layer_crates(package_manifests, layer_rule.source_layer_marker)?;
    let forbidden_crates =
        required_layer_crates(package_manifests, layer_rule.forbidden_layer_marker)?;
    let mut violations = Vec::new();
    for forbidden_crate in &forbidden_crates {
        violations.extend(reachability_violations(
            dependency_graph,
            source_crates.iter().map(String::as_str),
            forbidden_crate,
            layer_rule.rule_name,
            layer_rule.rationale,
        ));
    }
    Ok(violations)
}

fn required_layer_crates(
    package_manifests: &[(String, String)],
    layer_marker: &str,
) -> Result<BTreeSet<String>, String> {
    let mut matched_crates = BTreeSet::new();
    for (package_name, manifest_path) in package_manifests {
        if manifest_path.contains(layer_marker) {
            matched_crates.insert(package_name.clone());
        }
    }
    if matched_crates.is_empty() {
        return Err(format!(
            "[check-architecture] no crate sits under {layer_marker}; a folder rename must update the layer boundary rules"
        ));
    }
    Ok(matched_crates)
}

fn require_crate_in_graph(
    dependency_graph: &BTreeMap<String, BTreeSet<String>>,
    crate_name: &str,
    rule_name: &str,
) -> Result<(), String> {
    if dependency_graph.contains_key(crate_name) {
        return Ok(());
    }
    Err(format!(
        "[check-architecture] rule={rule_name} references unknown crate {crate_name}; rename drift must update the rule"
    ))
}
