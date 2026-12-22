//! The launch geometry of the software-pipelined Qwen3.5 gated-delta kernels
//! (sequence, sequence with boundary checkpoints, tree and replay).
//!
//! The kernels themselves are the `.metal` files under `metal/`
//! (`astro_family_qwen_model_core_gated_delta_sequence.metal` explains the pipelining
//! and why its text repeats). They hard-code these two numbers, so the
//! launchers take them from here and a unit test checks the kernel text still
//! agrees.

/// Value rows owned by one sequence/checkpoint/replay kernel block.
pub const VALUE_ROW_BLOCK_SIZE: usize = 16;
/// Eight lanes cooperate on each value row.
pub const THREADGROUP_THREAD_COUNT: usize = VALUE_ROW_BLOCK_SIZE * 8;

/// Value rows owned by one DFS draft-tree kernel block (one 32-lane simdgroup):
/// keeps per-slot threadgroup state snapshots at 2 KiB (4 rows x 128 floats)
/// while quadrupling threadgroup count across GPU cores (`-56.9%` GPU time in
/// 12 interleaved profiler rounds against 16-row chain replay).
pub const TREE_VALUE_ROW_BLOCK_SIZE: usize = 4;
/// One 32-lane simdgroup owns the four value rows of a draft-tree block, so
/// per-thread saved states require zero threadgroup barriers.
pub const TREE_THREADGROUP_THREAD_COUNT: usize = TREE_VALUE_ROW_BLOCK_SIZE * 8;

#[cfg(test)]
#[path = "gated_delta_launch_geometry_tests.rs"]
mod gated_delta_launch_geometry_tests;
