use super::pre_commit::{PreCommitPlan, plan_for_staged_paths};

#[test]
fn should_trigger_shared_palette_on_observatory_console_css() {
    let plan = plan_for_staged_paths(&["apps/daemon-observatory/console/console.css".to_owned()]);
    assert!(plan.check_shared_palette);
    assert!(!plan.check_crap_baseline);
    assert!(!plan.check_function_length);
}

#[test]
fn should_skip_all_code_checks_for_markdown_only_commit() {
    let plan = plan_for_staged_paths(&["docs/development.md".to_owned()]);
    assert_eq!(plan, PreCommitPlan::default());
}

#[test]
fn should_enable_rust_ratchets_and_coverage_floor_for_memory_policy_edits() {
    let plan = plan_for_staged_paths(&["crates/foundation/memory-policy/src/mod.rs".to_owned()]);
    assert!(plan.check_mod_wiring);
    assert!(plan.check_crap_baseline);
    assert!(plan.check_duplication);
    assert!(plan.check_metal_kernels);
    assert!(plan.check_function_length);
    assert!(plan.check_default_features);
    assert!(plan.check_acceptance_features);
    assert!(plan.check_coverage_floor);
}
