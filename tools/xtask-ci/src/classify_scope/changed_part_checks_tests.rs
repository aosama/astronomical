use super::changed_part_checks::{
    ChangedPartChecks, LockfileReach, changed_part_checks, output_lines,
};

fn checks_for(changed_paths: &[&str]) -> ChangedPartChecks {
    let owned_paths: Vec<String> = changed_paths
        .iter()
        .map(|path| (*path).to_owned())
        .collect();
    changed_part_checks(&owned_paths, false, true, LockfileReach::nothing())
}

#[test]
fn should_run_no_check_for_a_change_to_ordinary_product_code() {
    let part_checks = checks_for(&[
        "apps/daemon/src/rest/openai/chat.rs",
        "crates/families/text/qwen35/src/lib.rs",
        "docs/glossary.md",
    ]);
    assert_eq!(part_checks, ChangedPartChecks::none());
    assert!(!part_checks.is_any_required());
}

#[test]
fn should_run_only_the_check_whose_part_changed() {
    assert_eq!(
        checks_for(&["crates/hardware/neural-engine/src/lib.rs"]),
        ChangedPartChecks {
            neural_engine_tests: true,
            ..ChangedPartChecks::none()
        }
    );
    assert_eq!(
        checks_for(&["xtask/src/notices.rs"]),
        ChangedPartChecks {
            xtask_tests: true,
            ..ChangedPartChecks::none()
        }
    );
    assert_eq!(
        checks_for(&["verification/test-harness/src/fixtures.rs"]),
        ChangedPartChecks {
            test_fixture_tests: true,
            ..ChangedPartChecks::none()
        }
    );
    let memory_policy_only = checks_for(&["crates/foundation/memory-policy/src/lib.rs"]);
    assert_eq!(
        memory_policy_only,
        ChangedPartChecks {
            expert_cache_replay: true,
            ..ChangedPartChecks::none()
        }
    );
    assert!(
        !memory_policy_only.is_any_required(),
        "expert_cache_replay runs on Linux config-contracts and must not open macOS neural-engine"
    );
}

#[test]
fn should_skip_macos_xtask_tests_for_linux_only_workflow_contracts_but_keep_unknown_tests_fail_safe()
 {
    for linux_only_xtask_test in [
        "xtask/tests/workflow_contracts.rs",
        "xtask/tests/workflow_contracts/workflow_structural_contract.rs",
        "xtask/tests/workflow_contracts/workflow_lane_split_contract.rs",
        "xtask/tests/workflow_contracts/github_actions_cache_owner_assertions.rs",
        "xtask/tests/contract_support/workflow_yaml.rs",
        "xtask/tests/integration_classify_scope_journeys.rs",
        "xtask/tests/cargo_alias_nested_config_contract.rs",
        "xtask/tests/integration_source_size_journeys.rs",
    ] {
        let checks = checks_for(&[linux_only_xtask_test]);
        assert_eq!(
            checks,
            ChangedPartChecks::none(),
            "{linux_only_xtask_test} runs on Ubuntu config-contracts and must not boot macOS neural-engine"
        );
        assert!(!checks.is_any_required());
    }
    for macos_or_unknown_xtask_path in [
        "tools/xtask-app/src/app_bundle.rs",
        "xtask/Cargo.toml",
        "xtask/src/main.rs",
        "xtask/tests/integration_gh_shim_journeys.rs",
        "xtask/tests/disposable_target_retirement_contract.rs",
        "xtask/tests/brand_new_unclassified_journey.rs",
    ] {
        assert_eq!(
            checks_for(&[macos_or_unknown_xtask_path]),
            ChangedPartChecks {
                xtask_tests: true,
                ..ChangedPartChecks::none()
            },
            "{macos_or_unknown_xtask_path} must still run macOS xtask tests"
        );
    }
}

#[test]
fn should_not_open_macos_changed_part_checks_for_metal_kernel_inputs() {
    for kernel_input in [
        "crates/families/text/qwen4-hybrid/src/metal/astro_family_qwen4_hybrid_hc.metal",
        "crates/engine/model-primitives/src/metal_common/astro_primitive_ops.h",
        "crates/foundation/metal-kernel-declarations/src/signature_block.rs",
        "third-party/patches/mlx/0001-example.patch",
        "xtask/src/check_metal_kernels/offline_compile.rs",
    ] {
        assert_eq!(
            checks_for(&[kernel_input]),
            ChangedPartChecks {
                xtask_tests: kernel_input.starts_with("xtask/"),
                ..ChangedPartChecks::none()
            },
            "{kernel_input} must not trigger macOS offline Metal compilation (#3750)"
        );
    }
}

#[test]
fn should_not_take_a_path_that_only_resembles_a_part_for_that_part() {
    let part_checks = checks_for(&[
        "crates/hardware/neural-engine-notes.md",
        "docs/xtask/overview.md",
        "crates/families/text/metallic/src/lib.rs",
    ]);
    assert_eq!(part_checks, ChangedPartChecks::none());
}

#[test]
fn should_run_every_check_when_a_change_reaches_every_crate() {
    for whole_tree_input in [
        "Cargo.toml",
        "rust-toolchain.toml",
        ".github/workflows/ci.yml",
    ] {
        assert_eq!(
            checks_for(&[whole_tree_input]),
            ChangedPartChecks::every(),
            "{whole_tree_input} must run every check"
        );
    }
    let no_changed_paths: Vec<String> = Vec::new();
    assert_eq!(
        changed_part_checks(&no_changed_paths, true, true, LockfileReach::nothing()),
        ChangedPartChecks::every(),
        "changed native inputs must run every check"
    );
}

#[test]
fn should_run_no_check_when_the_macos_lanes_are_not_needed() {
    let xtask_change = vec!["xtask/src/notices.rs".to_owned(), "Cargo.lock".to_owned()];
    assert_eq!(
        changed_part_checks(
            &xtask_change,
            true,
            false,
            LockfileReach::between(None, None)
        ),
        ChangedPartChecks::none()
    );
    assert_eq!(checks_for(&[]), ChangedPartChecks::none());
}

#[test]
fn should_publish_one_line_a_check_and_whether_any_is_needed() {
    let only_xtask = ChangedPartChecks {
        xtask_tests: true,
        ..ChangedPartChecks::none()
    };
    assert_eq!(
        output_lines(only_xtask),
        vec![
            "neural_engine_tests_required=false",
            "xtask_tests_required=true",
            "xtask_linux_tests_required=false",
            "test_fixture_tests_required=false",
            "changed_part_checks_required=true",
            "expert_cache_replay_required=false",
        ]
    );
    assert_eq!(
        output_lines(ChangedPartChecks::none())[4],
        "changed_part_checks_required=false"
    );
    assert_eq!(
        output_lines(ChangedPartChecks::none())[5],
        "expert_cache_replay_required=false"
    );
}

fn lockfile_change_reaching(lockfile_reach: LockfileReach) -> ChangedPartChecks {
    changed_part_checks(&["Cargo.lock".to_owned()], false, true, lockfile_reach)
}

#[test]
fn should_run_no_check_for_a_lockfile_change_that_reaches_none_of_the_lanes_crates() {
    assert_eq!(
        lockfile_change_reaching(LockfileReach::nothing()),
        ChangedPartChecks::none()
    );
}

#[test]
fn should_run_the_checks_of_the_crates_a_lockfile_change_reaches() {
    assert_eq!(
        lockfile_change_reaching(LockfileReach {
            neural_engine: true,
            ..LockfileReach::nothing()
        }),
        ChangedPartChecks {
            neural_engine_tests: true,
            ..ChangedPartChecks::none()
        }
    );
    assert_eq!(
        lockfile_change_reaching(LockfileReach {
            test_fixtures: true,
            ..LockfileReach::nothing()
        }),
        ChangedPartChecks {
            test_fixture_tests: true,
            ..ChangedPartChecks::none()
        }
    );
    assert_eq!(
        lockfile_change_reaching(LockfileReach {
            xtask: true,
            ..LockfileReach::nothing()
        }),
        ChangedPartChecks {
            xtask_tests: true,
            ..ChangedPartChecks::none()
        }
    );
    assert_eq!(
        lockfile_change_reaching(LockfileReach {
            memory_policy: true,
            ..LockfileReach::nothing()
        }),
        ChangedPartChecks {
            expert_cache_replay: true,
            ..ChangedPartChecks::none()
        }
    );
}

#[test]
fn should_run_every_check_for_a_lockfile_that_could_not_be_read() {
    assert_eq!(
        lockfile_change_reaching(LockfileReach::between(None, None)),
        ChangedPartChecks::every()
    );
}
