//! Consolidated GitHub Actions workflow and tooling contract suite.
//!
//! Previously compiled and linked as 17 separate `[[test]]` executables on
//! every Linux `config-contracts` run; consolidating into one test target
//! eliminates 16 redundant `rustc` and linker invocations per pull request
//! while keeping every single contract test executing identically.

mod contract_support;

#[path = "workflow_contracts/workflow_code_shape_ratchet_contract.rs"]
mod workflow_code_shape_ratchet_contract;
#[path = "workflow_contracts/workflow_discord_release_contract.rs"]
mod workflow_discord_release_contract;
#[path = "workflow_contracts/workflow_github_actions_cache_owner_contract.rs"]
mod workflow_github_actions_cache_owner_contract;
#[path = "workflow_contracts/workflow_lane_split_contract.rs"]
mod workflow_lane_split_contract;
#[path = "workflow_contracts/workflow_macos_packaging_contract.rs"]
mod workflow_macos_packaging_contract;
#[path = "workflow_contracts/workflow_opencode_plugin_publish_contract.rs"]
mod workflow_opencode_plugin_publish_contract;
#[path = "workflow_contracts/workflow_run_timeline_contract.rs"]
mod workflow_run_timeline_contract;
#[path = "workflow_contracts/workflow_shell_script_contract.rs"]
mod workflow_shell_script_contract;
#[path = "workflow_contracts/workflow_structural_contract.rs"]
mod workflow_structural_contract;
#[path = "workflow_contracts/workflow_unit_slices_contract.rs"]
mod workflow_unit_slices_contract;
#[path = "workflow_contracts/workflow_verdict_contract.rs"]
mod workflow_verdict_contract;
#[path = "workflow_contracts/workflow_verification_tools_github_actions_cache_contract.rs"]
mod workflow_verification_tools_github_actions_cache_contract;
#[path = "workflow_contracts/workflow_verified_work_contract.rs"]
mod workflow_verified_work_contract;
#[path = "workflow_contracts/workflow_xcode_pin_contract.rs"]
mod workflow_xcode_pin_contract;
#[path = "workflow_contracts/workflow_xtask_binary_contract.rs"]
mod workflow_xtask_binary_contract;
#[path = "workflow_contracts/workflow_xtask_binary_key_contract.rs"]
mod workflow_xtask_binary_key_contract;
