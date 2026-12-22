//! Source-only identity over the real repository tree: the git enumeration
//! seam is the subject, so this stays an integration journey rather
//! than a beside-source unit test (real filesystem, no network, no model
//! artifacts).

use native_build::identity::probes::ToolchainOverrides;
use native_build::identity::{
    FingerprintRequest, IdentityScope, NativeBuildProfile, native_build_identity,
};

fn repository_root() -> std::path::PathBuf {
    // The source-identity pathspecs are workspace-relative.
    native_build::identity::workspace_root_above(std::path::Path::new(env!("CARGO_MANIFEST_DIR")))
        .expect("the crate lives inside the workspace, beside its Cargo.lock")
}

fn source_only_identity(repository_root: &std::path::Path, profile: NativeBuildProfile) -> String {
    native_build_identity(&FingerprintRequest {
        repository_root,
        profile,
        scope: IdentityScope::SourceOnly,
        overrides: ToolchainOverrides::none(),
    })
    .unwrap()
}

#[test]
fn should_keep_source_only_identity_stable_and_self_covering() {
    let repository_root = repository_root();
    let first_identity = source_only_identity(&repository_root, NativeBuildProfile::Core);
    let second_identity = source_only_identity(&repository_root, NativeBuildProfile::Core);
    assert_eq!(first_identity, second_identity);
    assert_eq!(first_identity.len(), 64);
    assert!(
        first_identity
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    );
}

#[test]
fn should_change_identity_when_the_profile_changes() {
    let repository_root = repository_root();
    let core_identity = source_only_identity(&repository_root, NativeBuildProfile::Core);
    let memory_contract_identity =
        source_only_identity(&repository_root, NativeBuildProfile::CoreMemoryContract);
    assert_ne!(core_identity, memory_contract_identity);
}
