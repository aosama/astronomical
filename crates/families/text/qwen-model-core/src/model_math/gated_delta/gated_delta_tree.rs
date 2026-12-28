//! The gated-delta recurrence over the rows of a draft tree: every row starts
//! from its parent's state, not the previous row's. The tree kernel
//! (`metal/astro_family_qwen_model_core_gated_delta_tree.metal`) and the replay kernel
//! (`metal/astro_family_qwen_model_core_gated_delta_replay.metal`) explain the
//! arithmetic; this file launches them and builds the chains they read.

use crate::astro_decoder_state_cache::PendingGatedDeltaRankACommit;
use crate::metal_kernels::{
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_FOLD_DELTAS,
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_REPLAY, ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_TREE,
    ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_TREE_FUSED_COMMIT,
};
use mlx_bridge::{
    MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput, MlxMetalKernelTemplateArgument,
};
use model_primitives::metal_kernel_declaration::declare_metal_kernel;
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::model_math::gated_delta_inputs::GatedDeltaInputs;
use crate::model_math::gated_delta_launch_geometry::{
    THREADGROUP_THREAD_COUNT, TREE_THREADGROUP_THREAD_COUNT, TREE_VALUE_ROW_BLOCK_SIZE,
    VALUE_ROW_BLOCK_SIZE,
};
use crate::model_math::gated_delta_sequence_contract::{
    template_arguments, validate_gated_delta_sequence_shapes,
};

/// The replay kernel, declared once per model beside the tree kernel.
pub fn qwen3_5_gated_delta_replay_kernel() -> Result<MlxMetalKernel, MlxRuntimeError> {
    declare_metal_kernel(&ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_REPLAY, &[])
}

/// The recurrent state after the kept rows (`kept_rows` int32 [n], in
/// order) of a verified tree, from the round's starting state.
pub fn qwen3_5_gated_delta_replay(
    runtime: &MlxRuntime,
    replay_kernel: &MlxMetalKernel,
    inputs: &GatedDeltaInputs<'_>,
    kept_rows: &MlxArray,
) -> Result<MlxArray, MlxRuntimeError> {
    let sequence_shape = validate_gated_delta_sequence_shapes(inputs)?;
    let GatedDeltaInputs {
        queries,
        keys,
        values,
        decays,
        update_rates,
        recurrent_state,
    } = *inputs;
    let mut outputs = runtime.apply_metal_kernel(
        replay_kernel,
        &[
            keys,
            values,
            decays,
            update_rates,
            recurrent_state,
            kept_rows,
        ],
        &[MlxMetalKernelOutput::new(
            recurrent_state.shape(),
            recurrent_state.dtype(),
        )],
        [
            THREADGROUP_THREAD_COUNT as i32
                * (sequence_shape.value_head_dimension / VALUE_ROW_BLOCK_SIZE as i32),
            sequence_shape.value_head_count,
            1,
        ],
        [THREADGROUP_THREAD_COUNT as i32, 1, 1],
        &template_arguments(sequence_shape, queries.dtype(), recurrent_state.dtype()),
    )?;
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "replay the kept rows of the gated-delta recurrence",
            description: "the kernel returned no output".to_owned(),
        })
}

/// The tree kernel, declared once per model.
pub fn qwen3_5_gated_delta_tree_kernel() -> Result<MlxMetalKernel, MlxRuntimeError> {
    declare_metal_kernel(&ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_TREE, &[])
}

/// Prologue-fused lazy rank-`a` commit + DFS tree kernel (`#3573`).
pub fn qwen3_5_gated_delta_tree_fused_commit_kernel() -> Result<MlxMetalKernel, MlxRuntimeError> {
    declare_metal_kernel(
        &ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_TREE_FUSED_COMMIT,
        &[],
    )
}

/// Zero-shuffle rank-`a` delta fold kernel (`#3573`) for non-tree materialization.
pub fn qwen3_5_gated_delta_fold_deltas_kernel() -> Result<MlxMetalKernel, MlxRuntimeError> {
    declare_metal_kernel(&ASTRO_FAMILY_QWEN_MODEL_CORE_GATED_DELTA_FOLD_DELTAS, &[])
}

/// Materializes a pending rank-`a` delta update (`#3573`) without re-reading
/// `values`/`update_rates` or running 8-lane warp shuffle reductions.
pub fn qwen3_5_gated_delta_fold_deltas(
    runtime: &MlxRuntime,
    fold_kernel: &MlxMetalKernel,
    pending: &PendingGatedDeltaRankACommit,
) -> Result<MlxArray, MlxRuntimeError> {
    let key_shape = pending.keys.shape();
    let state_shape = pending.base_state.shape();
    let sequence_shape =
        crate::model_math::gated_delta_sequence_contract::GatedDeltaSequenceShape {
            batch_size: state_shape[0],
            token_count: key_shape[1],
            key_head_count: key_shape[2],
            value_head_count: state_shape[1],
            key_head_dimension: key_shape[3],
            value_head_dimension: state_shape[2],
        };
    let mut outputs = runtime.apply_metal_kernel(
        fold_kernel,
        &[
            &pending.keys,
            &pending.decays,
            &pending.deltas,
            &pending.base_state,
            &pending.kept_rows,
        ],
        &[MlxMetalKernelOutput::new(
            state_shape,
            pending.base_state.dtype(),
        )],
        [
            THREADGROUP_THREAD_COUNT as i32
                * (sequence_shape.value_head_dimension / VALUE_ROW_BLOCK_SIZE as i32),
            sequence_shape.value_head_count,
            1,
        ],
        [THREADGROUP_THREAD_COUNT as i32, 1, 1],
        &template_arguments(
            sequence_shape,
            pending.keys.dtype(),
            pending.base_state.dtype(),
        ),
    )?;
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: "fold rank-a deltas into gated-delta recurrent state",
            description: "the fold_deltas kernel returned no output".to_owned(),
        })
}

/// Maximum threadgroup SRAM slots the DFS draft-tree kernel can allocate
/// within Metal's 32 KiB per-threadgroup memory budget (16 slots x 2 KiB/slot).
pub const MAX_DFS_SAVED_SLOT_CAPACITY: i32 = 16;

/// Host-planned DFS execution schedule for `qwen3_5_gated_delta_tree`: visits
/// each tree row once, saving only branching nodes into reusable SRAM slots.
pub struct DfsTreeSchedule {
    pub dfs_rows: Vec<i32>,
    /// `-1` continues from registers, `-2` reloads the initial state (multi-root),
    /// and `>= 0` restores from that threadgroup SRAM slot.
    pub load_slots: Vec<i32>,
    /// `-1` skips saving (leaf or single-child node); `>= 0` saves into that slot.
    pub save_slots: Vec<i32>,
    /// Template-bucketed slot capacity (`0` or power-of-two) to limit `metal_kernel_cache` variants.
    pub saved_slot_capacity: i32,
}

impl DfsTreeSchedule {
    pub fn from_parent_rows(parent_rows: &[Option<usize>]) -> Self {
        let node_count = parent_rows.len();
        let mut children_by_node: Vec<Vec<usize>> = vec![Vec::new(); node_count];
        let mut roots = Vec::new();
        for (node, parent_row) in parent_rows.iter().enumerate() {
            match parent_row {
                Some(parent) => children_by_node[*parent].push(node),
                None => roots.push(node),
            }
        }
        // Visit the largest subtree last at every branch: `release_after_load`
        // frees the parent's slot before recursing into its last child, bounding
        // peak SRAM slots to `floor(log2(node_count))` instead of tree depth.
        let subtree_sizes = compute_subtree_sizes(&roots, &children_by_node);
        for children in &mut children_by_node {
            if children.len() > 1 {
                children.sort_by_key(|&child| subtree_sizes[child]);
            }
        }
        let mut state = DfsPlanState::with_capacity(node_count);
        for (root_index, &root) in roots.iter().enumerate() {
            let root_load = if root_index == 0 { -1 } else { -2 };
            state.visit(root, root_load, false, &children_by_node);
        }
        let saved_slot_capacity = if state.peak_slots == 0 {
            0
        } else {
            (state.peak_slots as usize).next_power_of_two() as i32
        };
        Self {
            dfs_rows: state.dfs_rows,
            load_slots: state.load_slots,
            save_slots: state.save_slots,
            saved_slot_capacity,
        }
    }
}

fn compute_subtree_sizes(roots: &[usize], children_by_node: &[Vec<usize>]) -> Vec<usize> {
    let mut subtree_sizes = vec![0_usize; children_by_node.len()];
    let mut stack: Vec<(usize, bool)> = roots.iter().map(|&root| (root, false)).collect();
    while let Some((node, children_visited)) = stack.pop() {
        if children_visited {
            subtree_sizes[node] = 1 + children_by_node[node]
                .iter()
                .map(|&child| subtree_sizes[child])
                .sum::<usize>();
        } else {
            stack.push((node, true));
            for &child in &children_by_node[node] {
                stack.push((child, false));
            }
        }
    }
    subtree_sizes
}

struct DfsPlanState {
    dfs_rows: Vec<i32>,
    load_slots: Vec<i32>,
    save_slots: Vec<i32>,
    free_slots: Vec<i32>,
    next_slot: i32,
    peak_slots: i32,
}

impl DfsPlanState {
    fn with_capacity(node_count: usize) -> Self {
        Self {
            dfs_rows: Vec::with_capacity(node_count),
            load_slots: Vec::with_capacity(node_count),
            save_slots: Vec::with_capacity(node_count),
            free_slots: Vec::new(),
            next_slot: 0,
            peak_slots: 0,
        }
    }

    fn visit(
        &mut self,
        node: usize,
        load_slot: i32,
        release_after_load: bool,
        children_by_node: &[Vec<usize>],
    ) {
        if release_after_load && load_slot >= 0 {
            self.free_slots.push(load_slot);
        }
        let children = &children_by_node[node];
        let save_slot = if children.len() > 1 {
            let allocated = self.free_slots.pop().unwrap_or_else(|| {
                let slot = self.next_slot;
                self.next_slot += 1;
                slot
            });
            self.peak_slots = self.peak_slots.max(allocated + 1);
            allocated
        } else {
            -1
        };
        self.dfs_rows.push(node as i32);
        self.load_slots.push(load_slot);
        self.save_slots.push(save_slot);
        for (child_index, &child) in children.iter().enumerate() {
            let is_first = child_index == 0;
            let is_last = child_index + 1 == children.len();
            let child_load = if is_first { -1 } else { save_slot };
            self.visit(child, child_load, !is_first && is_last, children_by_node);
        }
    }
}

/// Each tree row's chain from the anchor, padded to one width (`row_chains` and
/// `chain_lengths` for tree attention), plus the DFS parent-state schedule for
/// the gated-delta tree recurrence.
pub struct TreeRowChains {
    pub row_chains: Vec<i32>,
    pub chain_lengths: Vec<i32>,
    pub maximum_chain: i32,
    pub dfs_schedule: DfsTreeSchedule,
}

impl TreeRowChains {
    /// From each row's parent row (None for the anchor); parents precede
    /// their children.
    pub fn from_parent_rows(parent_rows: &[Option<usize>]) -> Self {
        let mut chains: Vec<Vec<i32>> = Vec::with_capacity(parent_rows.len());
        for (row, parent_row) in parent_rows.iter().enumerate() {
            let mut chain = match parent_row {
                Some(parent_row) => chains[*parent_row].clone(),
                None => Vec::new(),
            };
            chain.push(row as i32);
            chains.push(chain);
        }
        let mut maximum_chain = 1;
        for chain in &chains {
            maximum_chain = maximum_chain.max(chain.len());
        }
        // MLX compiles one kernel per template value; whole powers of two
        // keep that to a handful however deep copies reach.
        let maximum_chain = maximum_chain.next_power_of_two();
        let mut row_chains = Vec::with_capacity(chains.len() * maximum_chain);
        let mut chain_lengths = Vec::with_capacity(chains.len());
        for chain in &chains {
            chain_lengths.push(chain.len() as i32);
            row_chains.extend_from_slice(chain);
            row_chains.resize(row_chains.len() + maximum_chain - chain.len(), 0);
        }
        let dfs_schedule = DfsTreeSchedule::from_parent_rows(parent_rows);
        Self {
            row_chains,
            chain_lengths,
            maximum_chain: maximum_chain as i32,
            dfs_schedule,
        }
    }
}

/// A tree's chains and DFS schedule on the GPU, uploaded once for every layer
/// of a pass.
pub struct UploadedTreeRowChains {
    row_chains: MlxArray,
    chain_lengths: MlxArray,
    dfs_rows: MlxArray,
    dfs_load_slots: MlxArray,
    dfs_save_slots: MlxArray,
    dfs_saved_slot_capacity: i32,
    dfs_has_multi_root: bool,
    /// The same lengths as the GPU array, kept on the host so a verify round
    /// can pick each row's chunk width without reading device memory back.
    host_chain_lengths: Vec<i32>,
    maximum_chain: i32,
    row_count: i32,
}

impl UploadedTreeRowChains {
    /// int32 [rows, maximum chain]: each row's chain from the anchor to itself.
    pub fn row_chains(&self) -> &MlxArray {
        &self.row_chains
    }

    /// int32 [rows]: how many rows each chain holds, the row itself included.
    pub fn chain_lengths(&self) -> &MlxArray {
        &self.chain_lengths
    }

    pub fn maximum_chain(&self) -> i32 {
        self.maximum_chain
    }

    /// How many rows each chain holds, the row itself included.
    pub fn host_chain_lengths(&self) -> &[i32] {
        &self.host_chain_lengths
    }

    pub fn row_count(&self) -> i32 {
        self.row_count
    }
}

impl TreeRowChains {
    pub fn upload(&self, runtime: &MlxRuntime) -> Result<UploadedTreeRowChains, MlxRuntimeError> {
        let row_count = self.chain_lengths.len() as i32;
        Ok(UploadedTreeRowChains {
            row_chains: runtime
                .array_from_i32(&self.row_chains, &[row_count, self.maximum_chain])?,
            chain_lengths: runtime.array_from_i32(&self.chain_lengths, &[row_count])?,
            dfs_rows: runtime.array_from_i32(&self.dfs_schedule.dfs_rows, &[row_count])?,
            dfs_load_slots: runtime.array_from_i32(&self.dfs_schedule.load_slots, &[row_count])?,
            dfs_save_slots: runtime.array_from_i32(&self.dfs_schedule.save_slots, &[row_count])?,
            dfs_saved_slot_capacity: self.dfs_schedule.saved_slot_capacity,
            dfs_has_multi_root: self.dfs_schedule.load_slots.contains(&-2),
            host_chain_lengths: self.chain_lengths.clone(),
            maximum_chain: self.maximum_chain,
            row_count,
        })
    }
}

/// The recurrence's output for every tree row, `[1, rows, Hv, Dv]`.
pub fn qwen3_5_gated_delta_tree(
    runtime: &MlxRuntime,
    tree_kernel: &MlxMetalKernel,
    inputs: &GatedDeltaInputs<'_>,
    row_chains: &UploadedTreeRowChains,
) -> Result<MlxArray, MlxRuntimeError> {
    Ok(qwen3_5_gated_delta_tree_with_deltas(runtime, tree_kernel, inputs, row_chains)?.0)
}

fn validate_tree_slot_capacity(saved_slot_capacity: i32) -> Result<(), MlxRuntimeError> {
    if saved_slot_capacity > MAX_DFS_SAVED_SLOT_CAPACITY {
        return Err(MlxRuntimeError::RuntimeOperation {
            operation: "run the gated-delta recurrence over a draft tree",
            description: format!(
                "draft tree requires {saved_slot_capacity} saved SRAM slots, exceeding the {MAX_DFS_SAVED_SLOT_CAPACITY}-slot Metal threadgroup limit",
            ),
        });
    }
    Ok(())
}

/// Runs DFS tree verification and returns `(outputs, round_deltas)` (`#3573`).
pub fn qwen3_5_gated_delta_tree_with_deltas(
    runtime: &MlxRuntime,
    tree_kernel: &MlxMetalKernel,
    inputs: &GatedDeltaInputs<'_>,
    row_chains: &UploadedTreeRowChains,
) -> Result<(MlxArray, MlxArray), MlxRuntimeError> {
    let sequence_shape = validate_gated_delta_sequence_shapes(inputs)?;
    validate_tree_slot_capacity(row_chains.dfs_saved_slot_capacity)?;
    let GatedDeltaInputs {
        queries,
        keys,
        values,
        decays,
        update_rates,
        recurrent_state,
    } = *inputs;
    let row_output_shape = vec![
        1,
        row_chains.row_count,
        sequence_shape.value_head_count,
        sequence_shape.value_head_dimension,
    ];
    let mut template =
        template_arguments(sequence_shape, queries.dtype(), recurrent_state.dtype()).to_vec();
    template.push(MlxMetalKernelTemplateArgument::Integer {
        name: "SAVED_SLOTS",
        integer_template_argument: row_chains.dfs_saved_slot_capacity,
    });
    let outputs = runtime.apply_metal_kernel(
        tree_kernel,
        &[
            queries,
            keys,
            values,
            decays,
            update_rates,
            recurrent_state,
            &row_chains.dfs_rows,
            &row_chains.dfs_load_slots,
            &row_chains.dfs_save_slots,
        ],
        &[
            MlxMetalKernelOutput::new(row_output_shape.clone(), queries.dtype()),
            MlxMetalKernelOutput::new(row_output_shape, MlxDtype::Float32),
        ],
        [
            TREE_THREADGROUP_THREAD_COUNT as i32
                * (sequence_shape.value_head_dimension / TREE_VALUE_ROW_BLOCK_SIZE as i32),
            sequence_shape.value_head_count,
            1,
        ],
        [TREE_THREADGROUP_THREAD_COUNT as i32, 1, 1],
        &template,
    )?;
    let [tree_outputs, round_deltas]: [MlxArray; 2] =
        outputs
            .try_into()
            .map_err(|_| MlxRuntimeError::RuntimeOperation {
                operation: "run the gated-delta tree recurrence",
                description: "the tree kernel did not return 2 outputs".to_owned(),
            })?;
    Ok((tree_outputs, round_deltas))
}

/// Prologue-fused lazy rank-`a` commit + DFS tree verification (`#3573`),
/// returning `(outputs, round_deltas, committed_base_state)`.
pub fn qwen3_5_gated_delta_tree_fused_commit(
    runtime: &MlxRuntime,
    fused_kernel: &MlxMetalKernel,
    inputs: &GatedDeltaInputs<'_>,
    pending: &PendingGatedDeltaRankACommit,
    row_chains: &UploadedTreeRowChains,
) -> Result<(MlxArray, MlxArray, MlxArray), MlxRuntimeError> {
    let sequence_shape = validate_gated_delta_sequence_shapes(inputs)?;
    validate_tree_slot_capacity(row_chains.dfs_saved_slot_capacity)?;
    let row_output_shape = vec![
        1,
        row_chains.row_count,
        sequence_shape.value_head_count,
        sequence_shape.value_head_dimension,
    ];
    let mut template = template_arguments(
        sequence_shape,
        inputs.queries.dtype(),
        pending.base_state.dtype(),
    )
    .to_vec();
    template.push(MlxMetalKernelTemplateArgument::Integer {
        name: "MULTI_ROOT",
        integer_template_argument: i32::from(row_chains.dfs_has_multi_root),
    });
    template.push(MlxMetalKernelTemplateArgument::Integer {
        name: "SAVED_SLOTS",
        integer_template_argument: row_chains.dfs_saved_slot_capacity,
    });
    let outputs = runtime.apply_metal_kernel(
        fused_kernel,
        &[
            inputs.queries,
            inputs.keys,
            inputs.values,
            inputs.decays,
            inputs.update_rates,
            &pending.base_state,
            &row_chains.dfs_rows,
            &row_chains.dfs_load_slots,
            &row_chains.dfs_save_slots,
            &pending.keys,
            &pending.decays,
            &pending.deltas,
            &pending.kept_rows,
        ],
        &[
            MlxMetalKernelOutput::new(row_output_shape.clone(), inputs.queries.dtype()),
            MlxMetalKernelOutput::new(row_output_shape, MlxDtype::Float32),
            MlxMetalKernelOutput::new(pending.base_state.shape(), pending.base_state.dtype()),
        ],
        [
            TREE_THREADGROUP_THREAD_COUNT as i32
                * (sequence_shape.value_head_dimension / TREE_VALUE_ROW_BLOCK_SIZE as i32),
            sequence_shape.value_head_count,
            1,
        ],
        [TREE_THREADGROUP_THREAD_COUNT as i32, 1, 1],
        &template,
    )?;
    let [tree_outputs, round_deltas, committed_base]: [MlxArray; 3] =
        outputs
            .try_into()
            .map_err(|_| MlxRuntimeError::RuntimeOperation {
                operation: "run prologue-fused gated-delta tree verification",
                description: "the fused tree kernel did not return 3 outputs".to_owned(),
            })?;
    Ok((tree_outputs, round_deltas, committed_base))
}
