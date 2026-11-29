//! The rules `cargo xtask check-architecture` holds every family's
//! discovery crate to, read from the folder layout (issue #2473, Step 5).
//!
//! A family keeps how discovery recognizes its folders in a crate at
//! `crates/families/<kind>/<family>/discovery/`, beside its engine. The
//! daemon discovers models through those crates and never links MLX, so none
//! of them may reach the MLX bindings; and like every family crate they stay
//! off the serving crate. Naming no crate means a new family's discovery
//! crate is held to both rules the moment it exists.

use std::collections::BTreeSet;

use crate::check_architecture::{
    ArchitectureViolation, dependency_graph_from_metadata, package_manifest_paths,
    shortest_dependency_chain,
};

const DISCOVERY_MANIFEST_MARKER: &str = "/crates/families/";
const DISCOVERY_FOLDER_NAME: &str = "discovery";

pub(crate) const DISCOVERY_WITHOUT_MLX_RULE: &str = "discovery-without-mlx-bindings";
const DISCOVERY_WITHOUT_MLX_RATIONALE: &str = "a family's discovery crate must build without the MLX bindings, because the daemon discovers models through it and never links MLX";

pub(crate) const DISCOVERY_WITHOUT_SERVING_RULE: &str = "discovery-without-serving";
const DISCOVERY_WITHOUT_SERVING_RATIONALE: &str = "a family's discovery crate must build without the serving crate, which sits above every family";

/// Every rule this module checks, for the checker's pass lines.
pub(crate) const DISCOVERY_RULE_NAMES: [&str; 2] =
    [DISCOVERY_WITHOUT_MLX_RULE, DISCOVERY_WITHOUT_SERVING_RULE];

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
/// document. Fails closed when no discovery crate exists or a forbidden
/// crate is absent, so a folder rename cannot make the rules match nothing.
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
    let mut violations = Vec::new();
    for (forbidden_crate, rule_name, rationale) in FORBIDDEN_CRATES {
        if !dependency_graph.contains_key(forbidden_crate) {
            return Err(format!(
                "[check-architecture] rule={rule_name} references unknown crate {forbidden_crate}; rename drift must update the rule"
            ));
        }
        for discovery_crate in &discovery_crates {
            if let Some(dependency_chain) =
                shortest_dependency_chain(&dependency_graph, discovery_crate, forbidden_crate)
            {
                violations.push(ArchitectureViolation {
                    rule_name,
                    rationale,
                    dependency_chain,
                });
            }
        }
    }
    Ok(violations)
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
    let Some((_, path_below_families)) = manifest_path.split_once(DISCOVERY_MANIFEST_MARKER) else {
        return false;
    };
    let path_segments: Vec<&str> = path_below_families.split('/').collect();
    path_segments.len() == 4
        && path_segments[2] == DISCOVERY_FOLDER_NAME
        && path_segments[3] == "Cargo.toml"
}
