//! Leaf model identities used by the e2e and acceptance journeys.
//!
//! Artifact names change as we retarget checkpoints. Tests look up a stable role
//! from `registry/e2e_test_model_names.json` instead of embedding those names.

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::sync::OnceLock;

const E2E_TEST_MODEL_NAMES_JSON: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../registry/e2e_test_model_names.json"
));
const LARGE_SPARSE_MOE_STREAMING_ROLE: &str = "large_sparse_moe_streaming";
const LARGEST_SPARSE_MOE_STREAMING_ROLE: &str = "largest_sparse_moe_streaming";
const RESIDENT_SPARSE_MOE_ROLE: &str = "resident_sparse_moe";
const SMALL_DENSE_ROLE: &str = "small_dense";
const FLUX2_KLEIN_ROLE: &str = "flux2_klein";
const DENSE_VISION_ROLE: &str = "dense_vision";
const FLUX2_KLEIN_4BIT_ROLE: &str = "flux2_klein_4bit";
const STREAMED_DENSE_ROLE: &str = "streamed_dense";
const SMALL_SPARSE_MOE_STREAMING_ROLE: &str = "small_sparse_moe_streaming";
const LANE_MIXING_SPARSE_MOE_STREAMING_ROLE: &str = "lane_mixing_sparse_moe_streaming";
const DENSE_DRAFTING_ROLE: &str = "dense_drafting";
const OPTIQ_ORNITH_DFLASH2_ROLE: &str = "optiq_ornith_dflash2";
const E2E_TEST_MODEL_ROLES: [&str; 12] = [
    LARGE_SPARSE_MOE_STREAMING_ROLE,
    RESIDENT_SPARSE_MOE_ROLE,
    SMALL_DENSE_ROLE,
    FLUX2_KLEIN_ROLE,
    LARGEST_SPARSE_MOE_STREAMING_ROLE,
    DENSE_VISION_ROLE,
    FLUX2_KLEIN_4BIT_ROLE,
    STREAMED_DENSE_ROLE,
    SMALL_SPARSE_MOE_STREAMING_ROLE,
    LANE_MIXING_SPARSE_MOE_STREAMING_ROLE,
    DENSE_DRAFTING_ROLE,
    OPTIQ_ORNITH_DFLASH2_ROLE,
];

fn e2e_test_model_names() -> &'static BTreeMap<String, String> {
    static NAMES: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let names: BTreeMap<String, String> = serde_json::from_str(E2E_TEST_MODEL_NAMES_JSON)
            .expect(
            "registry/e2e_test_model_names.json should map each e2e role to a discovered leaf model id",
        );
        for role in E2E_TEST_MODEL_ROLES {
            let model_id = names.get(role).unwrap_or_else(|| {
                panic!("registry/e2e_test_model_names.json must declare {role}")
            });
            assert_leaf_model_id(role, model_id);
        }
        assert_eq!(
            names.len(),
            E2E_TEST_MODEL_ROLES.len(),
            "registry/e2e_test_model_names.json must declare only the known e2e roles"
        );
        names
    })
}

fn assert_leaf_model_id(role: &str, model_id: &str) {
    assert!(
        !model_id.is_empty(),
        "registry/e2e_test_model_names.json role {role} must declare a leaf model id"
    );
    assert_eq!(
        model_id,
        model_id.trim(),
        "registry/e2e_test_model_names.json role {role} must not pad the leaf model id"
    );
    assert!(
        !model_id.contains('/') && !model_id.contains('\\'),
        "registry/e2e_test_model_names.json role {role} must be a discovered leaf id, not a path or provider id"
    );
}

fn model_id_for_role(role: &str) -> &'static str {
    e2e_test_model_names()
        .get(role)
        .map(String::as_str)
        .unwrap_or_else(|| panic!("registry/e2e_test_model_names.json must declare {role}"))
}

pub fn large_sparse_moe_streaming_model_id() -> &'static str {
    model_id_for_role(LARGE_SPARSE_MOE_STREAMING_ROLE)
}

pub fn resident_sparse_moe_model_id() -> &'static str {
    model_id_for_role(RESIDENT_SPARSE_MOE_ROLE)
}

/// The small chat model the deployment journeys load. It is also the
/// catalog's Get started chat pick: Ternary Bonsai 2 2B.
pub fn small_dense_model_id() -> &'static str {
    model_id_for_role(SMALL_DENSE_ROLE)
}

pub fn flux2_klein_model_id() -> &'static str {
    model_id_for_role(FLUX2_KLEIN_ROLE)
}

/// The largest sparse model in the catalog: its 4,096-token prefill chunk
/// leaves almost no headroom at a 37 GiB ceiling, which is what exposed the
/// prefill memory-recovery freeze being undone (issue #1729).
pub fn largest_sparse_moe_streaming_model_id() -> &'static str {
    model_id_for_role(LARGEST_SPARSE_MOE_STREAMING_ROLE)
}

/// The dense model whose artifact carries a vision tower, for image-chat
/// contracts: Ternary Bonsai 2 9B, a folded 2-bit pack whose text weights
/// are about 2.37 GB. Contracts that need a 4-bit dense layout name the
/// Ornith 1.5 9B 4-bit build themselves instead of this role.
pub fn dense_vision_model_id() -> &'static str {
    model_id_for_role(DENSE_VISION_ROLE)
}

/// The dense model placed on the engine when its text weights do not fit
/// under the MLX limit (issue #1985). The leaf carries a vision tower and is
/// listed in the download catalog.
pub fn streamed_dense_model_id() -> &'static str {
    model_id_for_role(STREAMED_DENSE_ROLE)
}

/// The smallest sparse model in the catalog, for streaming measurements at a
/// limit near half its size: a low limit keeps the machine out of swap, which
/// made timings on the larger builds noise (issue #2221).
pub fn small_sparse_moe_streaming_model_id() -> &'static str {
    model_id_for_role(SMALL_SPARSE_MOE_STREAMING_ROLE)
}

/// Qwen3.8-Flash-Next, whose residual stream has several lanes and whose
/// n-gram table stays on the SSD (issue #2533). Not required: its acceptance contract fails at discovery
/// on a Mac without it.
pub fn lane_mixing_sparse_moe_streaming_model_id() -> &'static str {
    model_id_for_role(LANE_MIXING_SPARSE_MOE_STREAMING_ROLE)
}

/// The dense Qwen3.8 27B package that carries its DFlash2 drafter in its
/// own `drafter` folder, for the draft-round journeys: one installed folder
/// holds the target and its drafter, as the engine serves them.
pub fn dense_drafting_model_id() -> &'static str {
    model_id_for_role(DENSE_DRAFTING_ROLE)
}

/// Ornith 1.5 35B OptiQ 4-bit with its DFlash2 drafter packed in the same folder.
/// The `astro_ssd_prompt_cache` journeys load this pack.
pub fn optiq_ornith_dflash2_model_id() -> &'static str {
    model_id_for_role(OPTIQ_ORNITH_DFLASH2_ROLE)
}

/// The 4-bit MLX build of FLUX.2 Klein 4B (issue #1904).
pub fn flux2_klein_4bit_model_id() -> &'static str {
    model_id_for_role(FLUX2_KLEIN_4BIT_ROLE)
}

pub fn e2e_test_model_ids() -> [&'static str; 12] {
    [
        large_sparse_moe_streaming_model_id(),
        resident_sparse_moe_model_id(),
        small_dense_model_id(),
        flux2_klein_model_id(),
        largest_sparse_moe_streaming_model_id(),
        dense_vision_model_id(),
        flux2_klein_4bit_model_id(),
        streamed_dense_model_id(),
        small_sparse_moe_streaming_model_id(),
        lane_mixing_sparse_moe_streaming_model_id(),
        dense_drafting_model_id(),
        optiq_ornith_dflash2_model_id(),
    ]
}

/// Roles remaining chat journeys require on disk. FLUX is optional here
/// because its own tests fail closed at discovery.
pub fn required_e2e_test_model_ids() -> [&'static str; 3] {
    [
        large_sparse_moe_streaming_model_id(),
        resident_sparse_moe_model_id(),
        small_dense_model_id(),
    ]
}
