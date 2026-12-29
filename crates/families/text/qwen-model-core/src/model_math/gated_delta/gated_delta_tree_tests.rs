//! The tree recurrence against the sequence kernel it must agree with bit for
//! bit: a row's output equals the sequence kernel's last output over that
//! row's chain alone.

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use crate::astro_decoder_state_cache::PendingGatedDeltaRankACommit;
use crate::model_math::gated_delta_sequence::{
    qwen3_5_gated_delta_kernel, qwen3_5_gated_delta_sequence,
};
use crate::model_math::gated_delta_test_inputs::{
    RecurrenceInputs, gated_delta_test_runtime as test_runtime,
};
use crate::model_math::gated_delta_tree::{
    TreeRowChains, qwen3_5_gated_delta_fold_deltas, qwen3_5_gated_delta_fold_deltas_kernel,
    qwen3_5_gated_delta_replay, qwen3_5_gated_delta_replay_kernel, qwen3_5_gated_delta_tree,
    qwen3_5_gated_delta_tree_fused_commit, qwen3_5_gated_delta_tree_fused_commit_kernel,
    qwen3_5_gated_delta_tree_kernel, qwen3_5_gated_delta_tree_with_deltas,
};

const KEY_HEAD_COUNT: i32 = 2;
const VALUE_HEAD_COUNT: i32 = 4;
/// The kernels' lane layout reads 128-wide keys.
const KEY_HEAD_DIMENSION: i32 = 128;
const VALUE_HEAD_DIMENSION: i32 = 32;

fn recurrence_inputs(runtime: &MlxRuntime, row_count: i32, seed: u64) -> RecurrenceInputs {
    recurrence_inputs_of_spread(runtime, row_count, seed, 1.0)
}

/// The same inputs with queries, keys, values and state `input_spread`
/// times further from zero; rates stay between 0 and 1.
fn recurrence_inputs_of_spread(
    runtime: &MlxRuntime,
    row_count: i32,
    seed: u64,
    input_spread: f32,
) -> RecurrenceInputs {
    let key = runtime.random_key(seed).expect("a key builds");
    let normal = |shape: &[i32], dtype: MlxDtype, scale: f32| {
        runtime
            .random_normal(shape, dtype, 0.0, scale * input_spread, &key)
            .expect("random inputs build")
    };
    // Rates are drawn at their own spread whatever the inputs' is.
    let unit_interval = |shape: &[i32]| {
        runtime
            .random_normal(shape, MlxDtype::Float32, 0.0, 1.0, &key)
            .and_then(|rate_logits| runtime.sigmoid(&rate_logits))
            .expect("rates build")
    };
    let key_shape = [1, row_count, KEY_HEAD_COUNT, KEY_HEAD_DIMENSION];
    RecurrenceInputs {
        queries: normal(&key_shape, MlxDtype::BFloat16, 0.1),
        keys: normal(&key_shape, MlxDtype::BFloat16, 0.1),
        values: normal(
            &[1, row_count, VALUE_HEAD_COUNT, VALUE_HEAD_DIMENSION],
            MlxDtype::BFloat16,
            1.0,
        ),
        decays: unit_interval(&[1, row_count, VALUE_HEAD_COUNT]),
        update_rates: unit_interval(&[1, row_count, VALUE_HEAD_COUNT]),
        recurrent_state: normal(
            &[
                1,
                VALUE_HEAD_COUNT,
                VALUE_HEAD_DIMENSION,
                KEY_HEAD_DIMENSION,
            ],
            MlxDtype::Float32,
            0.5,
        ),
    }
}

fn bits(runtime: &MlxRuntime, array: &MlxArray) -> Vec<u32> {
    let widened = runtime
        .astype(array, MlxDtype::Float32)
        .expect("the output widens");
    runtime
        .array_to_vec_f32(&widened)
        .expect("the output reads back")
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// Rows `rows` of every input, in order, along the row axis.
fn gathered(runtime: &MlxRuntime, inputs: &RecurrenceInputs, rows: &[i32]) -> RecurrenceInputs {
    let row_ids = runtime
        .array_from_i32(rows, &[rows.len() as i32])
        .expect("row ids build");
    let take = |array: &MlxArray| runtime.take_axis(array, &row_ids, 1).expect("rows gather");
    RecurrenceInputs {
        queries: take(&inputs.queries),
        keys: take(&inputs.keys),
        values: take(&inputs.values),
        decays: take(&inputs.decays),
        update_rates: take(&inputs.update_rates),
        recurrent_state: runtime
            .multiply_scalar(&inputs.recurrent_state, 1.0)
            .expect("the state copies"),
    }
}

fn tree_outputs(
    runtime: &MlxRuntime,
    inputs: &RecurrenceInputs,
    parents: &[Option<usize>],
) -> MlxArray {
    let tree_kernel = qwen3_5_gated_delta_tree_kernel().expect("the tree kernel declares");
    qwen3_5_gated_delta_tree(
        runtime,
        &tree_kernel,
        &inputs.as_gated_delta_inputs(),
        &TreeRowChains::from_parent_rows(parents)
            .upload(runtime)
            .expect("the chains upload"),
    )
    .expect("the tree recurrence runs")
}

fn sequence_outputs(runtime: &MlxRuntime, inputs: &RecurrenceInputs) -> MlxArray {
    let sequence_kernel = qwen3_5_gated_delta_kernel().expect("the sequence kernel declares");
    qwen3_5_gated_delta_sequence(
        runtime,
        Some(&sequence_kernel),
        &inputs.as_gated_delta_inputs(),
    )
    .expect("the sequence recurrence runs")
    .0
}

fn assert_chain_and_spread_parity(runtime: &MlxRuntime) {
    let chain = [None, Some(0), Some(1), Some(2), Some(3), Some(4)];
    for (seed, input_spread) in [(3_u64, 1.0_f32), (11, 20.0), (12, 200.0)] {
        let inputs = recurrence_inputs_of_spread(runtime, 6, seed, input_spread);
        assert_eq!(
            bits(runtime, &tree_outputs(runtime, &inputs, &chain)),
            bits(runtime, &sequence_outputs(runtime, &inputs)),
            "inputs {input_spread} times further from zero"
        );
    }
}

fn assert_branch_row_and_replay_parity(runtime: &MlxRuntime) {
    let inputs = recurrence_inputs(runtime, 7, 5);
    let parents = [None, Some(0), Some(0), Some(1), Some(3), Some(2), Some(3)];
    let tree = bits(runtime, &tree_outputs(runtime, &inputs, &parents));
    let row_width = (VALUE_HEAD_COUNT * VALUE_HEAD_DIMENSION) as usize;
    let chains: [&[i32]; 7] = [
        &[0],
        &[0, 1],
        &[0, 2],
        &[0, 1, 3],
        &[0, 1, 3, 4],
        &[0, 2, 5],
        &[0, 1, 3, 6],
    ];
    for (row, chain) in chains.iter().enumerate() {
        let alone = bits(
            runtime,
            &sequence_outputs(runtime, &gathered(runtime, &inputs, chain)),
        );
        assert_eq!(
            &tree[row * row_width..(row + 1) * row_width],
            &alone[(chain.len() - 1) * row_width..],
            "row {row}"
        );
    }

    let replay_inputs = recurrence_inputs(runtime, 7, 11);
    let replay_kernel = qwen3_5_gated_delta_replay_kernel().expect("the replay kernel declares");
    let sequence_kernel = qwen3_5_gated_delta_kernel().expect("the sequence kernel declares");
    for kept in [vec![0], vec![0, 2, 5], vec![0, 1, 3, 4, 6]] {
        let kept_rows = runtime
            .array_from_i32(&kept, &[kept.len() as i32])
            .expect("kept rows build");
        let replayed = qwen3_5_gated_delta_replay(
            runtime,
            &replay_kernel,
            &replay_inputs.as_gated_delta_inputs(),
            &kept_rows,
        )
        .expect("the replay runs");
        let alone = gathered(runtime, &replay_inputs, &kept);
        let (_outputs, expected_state) = qwen3_5_gated_delta_sequence(
            runtime,
            Some(&sequence_kernel),
            &alone.as_gated_delta_inputs(),
        )
        .expect("the sequence recurrence runs");
        assert_eq!(
            bits(runtime, &replayed),
            bits(runtime, &expected_state),
            "kept rows {kept:?}"
        );
    }
}

#[test]
fn should_pad_every_chain_to_the_longest_and_list_it_from_the_anchor() {
    let chains = TreeRowChains::from_parent_rows(&[None, Some(0), Some(0), Some(1)]);
    // The longest chain (3) is padded to a power of two.
    assert_eq!(chains.maximum_chain, 4);
    assert_eq!(chains.chain_lengths, vec![1, 2, 2, 3]);
    assert_eq!(
        chains.row_chains,
        vec![0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 3, 0]
    );
}

const SHARED_ROW_STEP_START: &str = "current_keys[4];";
const SHARED_ROW_STEP_END: &str = "(remembered_value, 1);";

/// The text of the row step both kernels share, from the key load to the
/// last reduction of what the state remembers.
fn shared_row_step(kernel: &metal_kernel_declarations::MetalKernelSource) -> String {
    let kernel_text = kernel
        .source_text(&[])
        .expect("a gated-delta kernel declares no defines");
    let step_start = kernel_text
        .find(SHARED_ROW_STEP_START)
        .expect("the kernel loads the row's keys");
    let step_end = kernel_text
        .find(SHARED_ROW_STEP_END)
        .expect("the kernel reduces the remembered value");
    kernel_text[step_start..step_end + SHARED_ROW_STEP_END.len()].to_owned()
}

#[test]
fn should_keep_the_row_step_identical_in_the_tree_and_replay_kernels() {
    let tree_step =
        shared_row_step(&crate::metal_kernels::ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_TREE);
    let replay_step =
        shared_row_step(&crate::metal_kernels::ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_REPLAY);

    assert_eq!(tree_step, replay_step);
    // A step that lost its decay would still be identical in both kernels.
    assert!(tree_step.contains("state_fragment[fragment_index] *= current_decay;"));
}

#[test]
fn should_plan_dfs_schedule_with_zero_slots_for_chains_and_minimal_slots_for_trees() {
    let chain = TreeRowChains::from_parent_rows(&[None, Some(0), Some(1), Some(2)]);
    assert_eq!(chain.dfs_schedule.saved_slot_capacity, 0);
    assert_eq!(chain.dfs_schedule.dfs_rows, vec![0, 1, 2, 3]);
    assert_eq!(chain.dfs_schedule.load_slots, vec![-1, -1, -1, -1]);
    assert_eq!(chain.dfs_schedule.save_slots, vec![-1, -1, -1, -1]);

    // Branching 16-node tree: every node appears exactly once in DFS order,
    // and reusable SRAM slots stay bounded well below node count.
    let parents: [Option<usize>; 16] = [
        None,
        Some(0),
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(2),
        Some(3),
        Some(4),
        Some(4),
        Some(5),
        Some(6),
        Some(7),
        Some(9),
        Some(12),
    ];
    let tree = TreeRowChains::from_parent_rows(&parents);
    assert_eq!(tree.dfs_schedule.dfs_rows.len(), 16);
    assert!(
        tree.dfs_schedule.saved_slot_capacity <= 2,
        "heavy-child-last DFS must bound peak SRAM slots logarithmically, got {}",
        tree.dfs_schedule.saved_slot_capacity
    );
    let mut visited = tree.dfs_schedule.dfs_rows.clone();
    visited.sort_unstable();
    assert_eq!(visited, (0..16).collect::<Vec<i32>>());

    // Deep spine with a leaf hanging off every node: heavy-child-last ordering
    // visits each leaf first and frees the slot before descending the spine,
    // keeping peak SRAM to 1 slot instead of growing linearly with depth.
    let mut spine_parents: Vec<Option<usize>> = vec![None];
    let mut spine_tip = 0_usize;
    for _ in 0..20 {
        let next_spine = spine_parents.len();
        spine_parents.push(Some(spine_tip));
        spine_parents.push(Some(spine_tip));
        spine_tip = next_spine;
    }
    let spine = TreeRowChains::from_parent_rows(&spine_parents);
    assert_eq!(spine.dfs_schedule.saved_slot_capacity, 1);

    // Multi-root boundary: second root reloads initial state (-2).
    let forest = TreeRowChains::from_parent_rows(&[None, Some(0), None, Some(2)]);
    assert_eq!(forest.dfs_schedule.dfs_rows, vec![0, 1, 2, 3]);
    assert_eq!(forest.dfs_schedule.load_slots, vec![-1, -1, -2, -1]);
}

fn assert_float16_sixteen_row_branching_tree_parity(runtime: &MlxRuntime) {
    let key = runtime.random_key(79).expect("key");
    let normal_f16 = |shape: &[i32], scale: f32| {
        runtime
            .random_normal(shape, MlxDtype::Float16, 0.0, scale, &key)
            .expect("f16 normal")
    };
    let unit = |shape: &[i32]| {
        runtime
            .random_normal(shape, MlxDtype::Float32, 0.0, 1.0, &key)
            .and_then(|logits| runtime.sigmoid(&logits))
            .expect("unit")
    };
    let inputs = RecurrenceInputs {
        queries: normal_f16(&[1, 16, KEY_HEAD_COUNT, KEY_HEAD_DIMENSION], 0.2),
        keys: normal_f16(&[1, 16, KEY_HEAD_COUNT, KEY_HEAD_DIMENSION], 0.2),
        values: normal_f16(&[1, 16, VALUE_HEAD_COUNT, VALUE_HEAD_DIMENSION], 1.5),
        decays: unit(&[1, 16, VALUE_HEAD_COUNT]),
        update_rates: unit(&[1, 16, VALUE_HEAD_COUNT]),
        recurrent_state: runtime
            .random_normal(
                &[
                    1,
                    VALUE_HEAD_COUNT,
                    VALUE_HEAD_DIMENSION,
                    KEY_HEAD_DIMENSION,
                ],
                MlxDtype::Float32,
                0.0,
                0.5,
                &key,
            )
            .expect("state"),
    };
    let parents: [Option<usize>; 16] = [
        None,
        Some(0),
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(2),
        Some(3),
        Some(4),
        Some(4),
        Some(5),
        Some(6),
        Some(7),
        Some(9),
        Some(12),
    ];
    let tree = bits(runtime, &tree_outputs(runtime, &inputs, &parents));
    let row_width = (VALUE_HEAD_COUNT * VALUE_HEAD_DIMENSION) as usize;
    for (row, chain) in [
        (0_usize, &[0_i32][..]),
        (8, &[0, 3, 8]),
        (11, &[0, 1, 5, 11]),
        (14, &[0, 1, 4, 9, 14]),
        (15, &[0, 2, 6, 12, 15]),
    ] {
        let alone = bits(
            runtime,
            &sequence_outputs(runtime, &gathered(runtime, &inputs, chain)),
        );
        assert_eq!(
            &tree[row * row_width..(row + 1) * row_width],
            &alone[(chain.len() - 1) * row_width..],
            "float16 16-row tree row {row}"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_and_verify_lazy_commit_round(
    runtime: &MlxRuntime,
    round_index: usize,
    chains: &crate::model_math::gated_delta_tree::UploadedTreeRowChains,
    kept_vec: &[i32],
    row_count: i32,
    two_pass_state: &mut MlxArray,
    pending_commit: &mut Option<PendingGatedDeltaRankACommit>,
) {
    let tree_kernel = qwen3_5_gated_delta_tree_kernel().expect("tree kernel");
    let fused_kernel = qwen3_5_gated_delta_tree_fused_commit_kernel().expect("fused kernel");
    let fold_kernel = qwen3_5_gated_delta_fold_deltas_kernel().expect("fold kernel");
    let replay_kernel = qwen3_5_gated_delta_replay_kernel().expect("replay kernel");

    let mut round_inputs =
        recurrence_inputs_of_spread(runtime, row_count, 100 + round_index as u64, 5.0);
    round_inputs.recurrent_state = two_pass_state.retain().expect("retain state");
    let expected_outputs = qwen3_5_gated_delta_tree(
        runtime,
        &tree_kernel,
        &round_inputs.as_gated_delta_inputs(),
        chains,
    )
    .expect("baseline tree");
    let kept_array = runtime
        .array_from_i32(kept_vec, &[kept_vec.len() as i32])
        .expect("kept array");
    let expected_next_state = qwen3_5_gated_delta_replay(
        runtime,
        &replay_kernel,
        &round_inputs.as_gated_delta_inputs(),
        &kept_array,
    )
    .expect("baseline replay");

    let (actual_outputs, round_deltas, base_for_this_round) = match pending_commit.take() {
        None => {
            let (outs, deltas) = qwen3_5_gated_delta_tree_with_deltas(
                runtime,
                &tree_kernel,
                &round_inputs.as_gated_delta_inputs(),
                chains,
            )
            .expect("round 0 tree with deltas");
            (outs, deltas, two_pass_state.retain().unwrap())
        }
        Some(pending) => {
            let (outs, deltas, committed_base) = qwen3_5_gated_delta_tree_fused_commit(
                runtime,
                &fused_kernel,
                &round_inputs.as_gated_delta_inputs(),
                &pending,
                chains,
            )
            .expect("fused prologue tree");
            assert_eq!(
                bits(runtime, &committed_base),
                bits(runtime, two_pass_state),
                "fused prologue committed base state mismatch entering round {round_index}"
            );
            (outs, deltas, committed_base)
        }
    };
    assert_eq!(
        bits(runtime, &actual_outputs),
        bits(runtime, &expected_outputs),
        "outputs mismatch at round {round_index}"
    );

    let next_pending = PendingGatedDeltaRankACommit {
        base_state: base_for_this_round,
        keys: round_inputs.keys,
        decays: round_inputs.decays,
        deltas: round_deltas,
        kept_rows: kept_array,
    };
    let folded_state =
        qwen3_5_gated_delta_fold_deltas(runtime, &fold_kernel, &next_pending).expect("fold deltas");
    assert_eq!(
        bits(runtime, &folded_state),
        bits(runtime, &expected_next_state),
        "fold_deltas mismatch at round {round_index}"
    );
    *pending_commit = Some(next_pending);
    *two_pass_state = expected_next_state;
}

fn assert_multi_round_lazy_commit_and_flush(runtime: &MlxRuntime) {
    let branching_parents = [
        None,
        Some(0),
        Some(0),
        Some(1),
        Some(1),
        Some(2),
        Some(3),
        Some(4),
    ];
    let chain_parents = [
        None,
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        Some(4),
        Some(5),
        Some(6),
    ];
    let multi_root_parents = [None, Some(0), None, Some(2)];
    let schedules = [
        (
            TreeRowChains::from_parent_rows(&branching_parents)
                .upload(runtime)
                .unwrap(),
            vec![0_i32, 1, 3, 6],
            8_i32,
        ),
        (
            TreeRowChains::from_parent_rows(&chain_parents)
                .upload(runtime)
                .unwrap(),
            vec![0_i32, 1, 2, 3, 4, 5, 6, 7],
            8_i32,
        ),
        (
            TreeRowChains::from_parent_rows(&multi_root_parents)
                .upload(runtime)
                .unwrap(),
            vec![2_i32, 3],
            4_i32,
        ),
    ];
    let mut two_pass_state = recurrence_inputs(runtime, 8, 91).recurrent_state;
    let mut pending_commit = None;
    for (round_index, (chains, kept_vec, row_count)) in schedules.iter().enumerate() {
        run_and_verify_lazy_commit_round(
            runtime,
            round_index,
            chains,
            kept_vec,
            *row_count,
            &mut two_pass_state,
            &mut pending_commit,
        );
    }
}

#[test]
#[file_serial]
#[cfg_attr(not(target_os = "macos"), ignore = "needs the Metal GPU of macOS")]
fn should_match_sequence_and_replay_kernels_across_chains_trees_spreads_and_lazy_commits() {
    let runtime = test_runtime();
    assert_chain_and_spread_parity(&runtime);
    assert_branch_row_and_replay_parity(&runtime);
    assert_float16_sixteen_row_branching_tree_parity(&runtime);
    assert_multi_round_lazy_commit_and_flush(&runtime);
}
