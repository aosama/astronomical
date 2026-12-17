//! The rules `cargo xtask check-architecture` holds every family's
//! discovery crate to, read from the folder layout (issue #2473, Step 5).
//!
//! A family keeps how discovery recognizes its folders in a crate at
//! `crates/families/<kind>/<family>/discovery/`, beside its engine. The
//! daemon discovers models through those crates and never links MLX, so none
//! of them may reach the MLX bindings, the serving crate, or any other crate
//! under `crates/engine/`. Naming no crate means a new family's discovery
//! crate is held to all three rules the moment it exists.

use std::collections::BTreeSet;

use crate::check_architecture::{
    ArchitectureViolation, dependency_graph_from_metadata, package_manifest_paths,
    reachability_violations,
};

const DISCOVERY_MANIFEST_MARKER: &str = "/crates/families/";
const DISCOVERY_FOLDER_NAME: &str = "discovery";
const ENGINE_LAYER_MARKER: &str = "/crates/engine/";

pub(crate) const DISCOVERY_WITHOUT_MLX_RULE: &str = "discovery-without-mlx-bindings";
const DISCOVERY_WITHOUT_MLX_RATIONALE: &str = "a family's discovery crate must build without the MLX bindings, because the daemon discovers models through it and never links MLX";

pub(crate) const DISCOVERY_WITHOUT_SERVING_RULE: &str = "discovery-without-serving";
const DISCOVERY_WITHOUT_SERVING_RATIONALE: &str = "a family's discovery crate must build without the serving crate, which sits above every family";

pub(crate) const DISCOVERY_WITHOUT_ENGINE_RULE: &str = "discovery-without-engine";
const DISCOVERY_WITHOUT_ENGINE_RATIONALE: &str = "a family's discovery crate must build without reaching crates/engine/, because the daemon links every discovery crate";

/// Every rule this module checks, for the checker's pass lines.
pub(crate) const DISCOVERY_RULE_NAMES: [&str; 3] = [
    DISCOVERY_WITHOUT_MLX_RULE,
    DISCOVERY_WITHOUT_SERVING_RULE,
    DISCOVERY_WITHOUT_ENGINE_RULE,
];

/// The crates each discovery crate must never reach, with the rule that
/// forbids it.
const FORBIDDEN_CRATES: [(&str, &str, &str); 2] = [
    (
        "mlx-bridge",
        DISCOVERY_WITHOUT_MLX_RULE,
        DISCOVERY_WITHOUT_MLX_RATIONALE,
    ),
    (
        "model-serving",
        DISCOVERY_WITHOUT_SERVING_RULE,
        DISCOVERY_WITHOUT_SERVING_RATIONALE,
    ),
];

/// Checks the discovery rules against a `cargo metadata --format-version 1`
/// document. Fails closed when no discovery crate exists, when a forbidden
/// crate is absent, or when no crate sits under `crates/engine/` beside
/// `model-serving`, so a folder rename cannot make the rules pass by matching
/// nothing.
pub(crate) fn discovery_crate_violations(
    metadata_json_text: &str,
) -> Result<Vec<ArchitectureViolation>, String> {
    let dependency_graph = dependency_graph_from_metadata(metadata_json_text)?;
    let discovery_crates = discovery_crate_names(metadata_json_text)?;
    if discovery_crates.is_empty() {
        return Err(format!(
            "[check-architecture] no crate sits at crates/families/<kind>/<family>/{DISCOVERY_FOLDER_NAME}; a folder rename must update the discovery rules"
        ));
    }
    let mut violations = forbidden_crate_violations(&dependency_graph, &discovery_crates)?;
    violations.extend(all_engine_layer_violations(
        &dependency_graph,
        &discovery_crates,
        metadata_json_text,
    )?);
    Ok(violations)
}

fn forbidden_crate_violations(
    dependency_graph: &std::collections::BTreeMap<String, BTreeSet<String>>,
    discovery_crates: &BTreeSet<String>,
) -> Result<Vec<ArchitectureViolation>, String> {
    let mut violations = Vec::new();
    for (forbidden_crate, rule_name, rationale) in FORBIDDEN_CRATES {
        if !dependency_graph.contains_key(forbidden_crate) {
            return Err(format!(
                "[check-architecture] rule={rule_name} references unknown crate {forbidden_crate}; rename drift must update the rule"
            ));
        }
        violations.extend(reachability_violations(
            dependency_graph,
            discovery_crates.iter().map(String::as_str),
            forbidden_crate,
            rule_name,
            rationale,
        ));
    }
    Ok(violations)
}

fn all_engine_layer_violations(
    dependency_graph: &std::collections::BTreeMap<String, BTreeSet<String>>,
    discovery_crates: &BTreeSet<String>,
    metadata_json_text: &str,
) -> Result<Vec<ArchitectureViolation>, String> {
    let engine_crates = engine_layer_crates(metadata_json_text)?;
    let mut violations = Vec::new();
    for discovery_crate in discovery_crates {
        for engine_crate in &engine_crates {
            violations.extend(reachability_violations(
                dependency_graph,
                std::iter::once(discovery_crate.as_str()),
                engine_crate,
                DISCOVERY_WITHOUT_ENGINE_RULE,
                DISCOVERY_WITHOUT_ENGINE_RATIONALE,
            ));
        }
    }
    Ok(violations)
}

fn engine_layer_crates(metadata_json_text: &str) -> Result<BTreeSet<String>, String> {
    let mut engine_crates = BTreeSet::new();
    for (package_name, manifest_path) in package_manifest_paths(metadata_json_text)? {
        if manifest_path.contains(ENGINE_LAYER_MARKER) && package_name != "model-serving" {
            engine_crates.insert(package_name);
        }
    }
    if engine_crates.is_empty() {
        return Err(format!(
            "[check-architecture] no crate sits under {ENGINE_LAYER_MARKER} beside model-serving; a folder rename must update the discovery rules"
        ));
    }
    Ok(engine_crates)
}

/// The packages whose manifest sits at
/// `.../crates/families/<kind>/<family>/discovery/Cargo.toml`.
fn discovery_crate_names(metadata_json_text: &str) -> Result<BTreeSet<String>, String> {
    let mut discovery_crates = BTreeSet::new();
    for (package_name, manifest_path) in package_manifest_paths(metadata_json_text)? {
        if is_discovery_manifest(&manifest_path) {
            discovery_crates.insert(package_name);
        }
    }
    Ok(discovery_crates)
}

fn is_discovery_manifest(manifest_path: &str) -> bool {
    discovery_parent_coordinates(manifest_path).is_some()
}

/// Returns `(kind, crate_folder)` for a manifest at
/// `.../crates/families/<kind>/<crate>/discovery/Cargo.toml`.
pub(crate) fn discovery_parent_coordinates(manifest_path: &str) -> Option<(&str, &str)> {
    let (_, path_below_families) = manifest_path.split_once(DISCOVERY_MANIFEST_MARKER)?;
    let path_segments: Vec<&str> = path_below_families.split('/').collect();
    (path_segments.len() == 4
        && path_segments[2] == DISCOVERY_FOLDER_NAME
        && path_segments[3] == "Cargo.toml")
        .then_some((path_segments[0], path_segments[1]))
}
