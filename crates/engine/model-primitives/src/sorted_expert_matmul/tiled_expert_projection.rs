//! The tiled sorted-expert multiplies a prompt chunk's routed experts take:
//! gate and up with their SwiGLU in one kernel reading the token rows in
//! place, and the down projection over the sorted activations, both with
//! MLX's bits (see `astro_primitive_sorted_expert_tiled_matmul.h` for the
//! schedule and why it is faster).
//!
//! Each multiply first cuts its sorted rows into single-expert row tiles
//! (`astro_primitive_sorted_expert_tile_list`); the multiply then runs one
//! threadgroup per (row tile, 64-column block).
//!
//! The kernels read 2-bit, 4-bit, 5-bit, 6-bit, and 8-bit group-64 stacks — plus
//! 4-bit group-32 stacks — with bf16 scales (including mixed 4/8 and 8/4
//! group-64 gate/up pairs). A stack's width and group size are read from its
//! own shape alongside the activation width, and a width whose kernels were not
//! declared (its probe did not pass) is refused, so the chunk keeps MLX's route.

use std::cell::RefCell;
use std::collections::HashMap;

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::integer;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_2BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_4BIT_8BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_4BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_5BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_6BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_8BIT_4BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_8BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILE_LIST, ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_2BIT,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_4BIT,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_5BIT,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_6BIT,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_8BIT,
};
use metal_kernel_declarations::MetalKernelSource;

use super::sorted_expert_quantized_matmul::{
    ExpertStack, SortedExpertProjectionError, bf16_row_count, last_output, unsupported,
    uploaded_i32_array,
};
use super::tiled_expert_stack_shape::{
    TiledStackShape, activation_input_width, check_tileable, optional_4bit_group_size,
    optional_pair_4bit_group_size, paired_gate_up_shapes, tiled_stack_shape,
    tiled_stack_shape_for_rows,
};
#[cfg(test)]
use super::tiled_expert_stack_shape::{resolve_tiled_stack_shape, supports_width_and_group_size};

/// Output columns a threadgroup computes (two 32-column simdgroups).
pub(super) const TILE_COLUMNS: i32 = 64;
/// Threads of the one threadgroup that builds a tile list.
const TILE_LIST_THREADS: i32 = 1_024;
/// The weight bit widths the tiled kernels read, each with its own kernels.
/// The first schedules were raced at 4 bits. 6-bit stacks took 26.3% less
/// GPU time than MLX's sorted route on those schedules (2,048 tokens). Later
/// 6-bit races kept the down tile at 64 rows and widened gate and up to 128
/// once an expert averages at least 96 rows
/// ([`gate_up_schedule_for_average_rows_per_expert`]). 2-bit uses the same
/// schedules and MLX's 2-bit dequantize. On Ornith 1.5 122B shapes at 4,096
/// tokens, four layers on the 96-row gate schedule took 10.2% less GPU time
/// than MLX's sorted route (12 of 12 rounds).
pub const TILED_WEIGHT_BITS: [i32; 5] = [2, 4, 5, 6, 8];

use super::tiled_expert_schedule::require_launchable_schedule;
pub use super::tiled_expert_schedule::{
    DOWN_SCHEDULE, GATE_UP_SCHEDULE, MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT,
    NARROW_GATE_UP_SCHEDULE, TiledExpertSchedule, WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT,
    WIDE_GATE_UP_SCHEDULE, gate_up_schedule_for_average_rows_per_expert,
};

const KERNEL_SOURCES_BY_WIDTH: [(i32, &MetalKernelSource, &MetalKernelSource); 5] = [
    (
        2,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_2BIT_TOKEN_ROWS,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_2BIT,
    ),
    (
        4,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_4BIT_TOKEN_ROWS,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_4BIT,
    ),
    (
        5,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_5BIT_TOKEN_ROWS,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_5BIT,
    ),
    (
        6,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_6BIT_TOKEN_ROWS,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_6BIT,
    ),
    (
        8,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_8BIT_TOKEN_ROWS,
        &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_8BIT,
    ),
];

/// Declares the mixed 4/8 and 8/4 paired gate/up kernels when both widths are requested.
fn declared_mixed_4_and_8_kernels(
    requested: &[i32],
) -> Result<(Option<MlxMetalKernel>, Option<MlxMetalKernel>), MlxRuntimeError> {
    if !(requested.contains(&4) && requested.contains(&8)) {
        return Ok((None, None));
    }
    Ok((
        Some(declare_metal_kernel(
            &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_4BIT_8BIT_TOKEN_ROWS,
            &[],
        )?),
        Some(declare_metal_kernel(
            &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_8BIT_4BIT_TOKEN_ROWS,
            &[],
        )?),
    ))
}

/// The gate/up and down kernels of one weight bit width.
struct TiledKernelPair {
    gate_up_swiglu: MlxMetalKernel,
    matmul: MlxMetalKernel,
}

impl TiledKernelPair {
    fn declare(
        gate_up_swiglu: &MetalKernelSource,
        matmul: &MetalKernelSource,
    ) -> Result<Self, MlxRuntimeError> {
        Ok(Self {
            gate_up_swiglu: declare_metal_kernel(gate_up_swiglu, &[])?,
            matmul: declare_metal_kernel(matmul, &[])?,
        })
    }
}

/// The tile-list kernel and the kernel pairs of the declared bit widths,
/// declared once and shared by every expert layer.
pub struct TiledExpertKernels {
    tile_list: MlxMetalKernel,
    pairs_by_bits: Vec<(i32, TiledKernelPair)>,
    gate_up_4bit_8bit: Option<MlxMetalKernel>,
    gate_up_8bit_4bit: Option<MlxMetalKernel>,
    /// `[rows, max tiles]` int32 arrays already uploaded: a chunk makes the
    /// same lists every layer, and each upload is a host round the GPU waits on.
    bounds_arrays: RefCell<HashMap<(i32, i32), MlxArray>>,
}

impl std::fmt::Debug for TiledExpertKernels {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("TiledExpertKernels")
    }
}

impl TiledExpertKernels {
    /// Declares the kernels of every width in `TILED_WEIGHT_BITS`. MLX
    /// compiles a custom kernel on its first evaluation, so serving proves
    /// each width first through its probe and declares only those
    /// (`declare_for_weight_bits`).
    pub fn declare() -> Result<Self, MlxRuntimeError> {
        Self::declare_for_weight_bits(&TILED_WEIGHT_BITS)
    }

    /// Declares the kernels of the widths in `weight_bits` only; a stack of
    /// any other width is refused. Widths outside `TILED_WEIGHT_BITS` are
    /// ignored.
    pub fn declare_for_weight_bits(weight_bits: &[i32]) -> Result<Self, MlxRuntimeError> {
        let mut pairs_by_bits = Vec::new();
        for (width, gate_up_source, matmul_source) in KERNEL_SOURCES_BY_WIDTH {
            if weight_bits.contains(&width) {
                pairs_by_bits.push((
                    width,
                    TiledKernelPair::declare(gate_up_source, matmul_source)?,
                ));
            }
        }
        let (gate_up_4bit_8bit, gate_up_8bit_4bit) = declared_mixed_4_and_8_kernels(weight_bits)?;
        Ok(Self {
            tile_list: declare_metal_kernel(&ASTRO_PRIMITIVE_SORTED_EXPERT_TILE_LIST, &[])?,
            pairs_by_bits,
            gate_up_4bit_8bit,
            gate_up_8bit_4bit,
            bounds_arrays: RefCell::default(),
        })
    }

    /// The bit widths these kernels read, in `TILED_WEIGHT_BITS` order.
    #[must_use]
    pub fn weight_bits(&self) -> Vec<i32> {
        self.pairs_by_bits
            .iter()
            .map(|&(weight_bits, _)| weight_bits)
            .collect()
    }

    /// The kernel pair of `weight_bits`, or a refusal when that width was
    /// not declared.
    fn kernel_pair(
        &self,
        weight_bits: i32,
    ) -> Result<&TiledKernelPair, SortedExpertProjectionError> {
        self.pairs_by_bits
            .iter()
            .find_map(|(declared_bits, kernel_pair)| {
                (*declared_bits == weight_bits).then_some(kernel_pair)
            })
            .ok_or_else(|| {
                unsupported(format!(
                    "{weight_bits}-bit stacks: these tiled kernels were declared for widths {:?}",
                    self.weight_bits()
                ))
            })
    }

    /// The paired gate/up SwiGLU kernel for `(gate_bits, up_bits)`, supporting
    /// uniform widths and mixed 4/8 or 8/4 pairs when both widths were declared.
    fn gate_up_kernel(
        &self,
        gate_bits: i32,
        up_bits: i32,
    ) -> Result<&MlxMetalKernel, SortedExpertProjectionError> {
        if gate_bits == up_bits {
            return Ok(&self.kernel_pair(gate_bits)?.gate_up_swiglu);
        }
        let mixed_kernel = match (gate_bits, up_bits) {
            (4, 8) => self.gate_up_4bit_8bit.as_ref(),
            (8, 4) => self.gate_up_8bit_4bit.as_ref(),
            _ => None,
        };
        mixed_kernel.ok_or_else(|| {
            unsupported(format!(
                "mixed {gate_bits}-bit gate / {up_bits}-bit up stacks: these tiled kernels were declared for widths {:?}",
                self.weight_bits()
            ))
        })
    }

    fn bounds_array(
        &self,
        runtime: &MlxRuntime,
        row_count: i32,
        maximum_tile_count: i32,
    ) -> Result<MlxArray, MlxRuntimeError> {
        uploaded_i32_array(
            &self.bounds_arrays,
            runtime,
            (row_count, maximum_tile_count),
            &[row_count, maximum_tile_count],
        )
    }
}

/// A multiply's row tiles: the list, its length, and the most it can hold.
struct RowTiles {
    tiles: MlxArray,
    tile_count: MlxArray,
    maximum_tile_count: i32,
}

/// `token_rows` [tokens, ..., input] bf16 projected through `gate` and `up`
/// for every one of `sorted_order`'s assignments, each by its expert in
/// `sorted_expert_ids`, and joined as MLX's compiled
/// `gate * sigmoid(gate) * up`: [assignments, 1, output] bf16 in sorted
/// order, the bits of MLX's two sorted `gather_qmm`s on the sorted copy of
/// the rows followed by the compiled SwiGLU.
pub fn sorted_expert_swiglu_from_token_rows(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    routing: (&MlxArray, &MlxArray, &MlxArray),
    experts_per_token: i32,
    stacks: (&ExpertStack<'_>, &ExpertStack<'_>),
) -> Result<MlxArray, SortedExpertProjectionError> {
    let input_width = activation_input_width(routing.0, "token rows")?;
    let gate_shape = tiled_stack_shape(stacks.0, input_width)?;
    let (_, token_count) = bf16_row_count(routing.0, gate_shape.input_width, "token rows")?;
    let assignment_count = token_count * experts_per_token;
    let average_rows_per_expert = if gate_shape.expert_count > 0 {
        assignment_count / gate_shape.expert_count
    } else {
        0
    };
    sorted_expert_swiglu_from_token_rows_with_schedule(
        runtime,
        kernels,
        routing,
        experts_per_token,
        stacks,
        gate_up_schedule_for_average_rows_per_expert(average_rows_per_expert),
    )
}

/// The same multiply as [`sorted_expert_swiglu_from_token_rows`] on `schedule`.
/// The served path picks through [`gate_up_schedule_for_average_rows_per_expert`];
/// a race passes an explicit schedule so those constants stay measurable.
pub fn sorted_expert_swiglu_from_token_rows_with_schedule(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    (token_rows, sorted_order, sorted_expert_ids): (&MlxArray, &MlxArray, &MlxArray),
    experts_per_token: i32,
    (gate, up): (&ExpertStack<'_>, &ExpertStack<'_>),
    schedule: TiledExpertSchedule,
) -> Result<MlxArray, SortedExpertProjectionError> {
    require_launchable_schedule(schedule)?;
    let (gate_shape, up_shape) = paired_gate_up_shapes(gate, up, token_rows)?;
    let TiledStackShape {
        expert_count,
        output_width,
        input_width,
        weight_bits: gate_bits,
        group_size,
    } = gate_shape;
    let gate_up_kernel = kernels.gate_up_kernel(gate_bits, up_shape.weight_bits)?;
    check_tileable(output_width * 2, input_width)?;
    let (_, token_count) = bf16_row_count(token_rows, input_width, "token rows")?;
    let row_count = token_count * experts_per_token;
    let flat_tokens = runtime.reshape(token_rows, &[token_count, input_width])?;
    let row_tiles = row_tiles(
        runtime,
        kernels,
        sorted_expert_ids,
        (row_count, expert_count),
        schedule,
    )?;
    let activated = run_tiled_kernel(
        runtime,
        gate_up_kernel,
        &[
            &flat_tokens,
            gate.packed_weight,
            gate.scales,
            gate.biases,
            up.packed_weight,
            up.scales,
            up.biases,
            &row_tiles.tiles,
            &row_tiles.tile_count,
            sorted_order,
        ],
        &TiledLaunch {
            schedule,
            row_count,
            output_width,
            input_width,
            column_blocks: output_width * 2 / TILE_COLUMNS,
            maximum_tile_count: row_tiles.maximum_tile_count,
            experts_per_token: Some(experts_per_token),
            quantization_group_size: optional_pair_4bit_group_size(
                gate_bits,
                up_shape.weight_bits,
                group_size,
            ),
        },
    )?;
    Ok(runtime.reshape(&activated, &[row_count, 1, output_width])?)
}

/// `rows` [..., input] bf16, sorted by `sorted_expert_ids`, times each row's
/// expert in `experts`, transposed: [..., output] bf16 with the bits of
/// MLX's sorted `gather_qmm`.
pub fn tiled_sorted_expert_matmul(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    rows: &MlxArray,
    experts: &ExpertStack<'_>,
    sorted_expert_ids: &MlxArray,
) -> Result<MlxArray, SortedExpertProjectionError> {
    tiled_sorted_expert_matmul_with_schedule(
        runtime,
        kernels,
        rows,
        experts,
        sorted_expert_ids,
        DOWN_SCHEDULE,
    )
}

/// The same multiply as [`tiled_sorted_expert_matmul`] on `schedule`.
/// The served path passes [`DOWN_SCHEDULE`].
pub fn tiled_sorted_expert_matmul_with_schedule(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    rows: &MlxArray,
    experts: &ExpertStack<'_>,
    sorted_expert_ids: &MlxArray,
    schedule: TiledExpertSchedule,
) -> Result<MlxArray, SortedExpertProjectionError> {
    require_launchable_schedule(schedule)?;
    let TiledStackShape {
        expert_count,
        output_width,
        input_width,
        weight_bits,
        group_size,
    } = tiled_stack_shape_for_rows(experts, rows)?;
    let kernel_pair = kernels.kernel_pair(weight_bits)?;
    check_tileable(output_width, input_width)?;
    let (rows_shape, row_count) = bf16_row_count(rows, input_width, "rows")?;
    let flat_rows = runtime.reshape(rows, &[row_count, input_width])?;
    let row_tiles = row_tiles(
        runtime,
        kernels,
        sorted_expert_ids,
        (row_count, expert_count),
        schedule,
    )?;
    let down_inputs = [
        &flat_rows,
        experts.packed_weight,
        experts.scales,
        experts.biases,
        &row_tiles.tiles,
        &row_tiles.tile_count,
    ];
    let projected = run_tiled_kernel(
        runtime,
        &kernel_pair.matmul,
        &down_inputs,
        &TiledLaunch {
            schedule,
            row_count,
            output_width,
            input_width,
            column_blocks: output_width / TILE_COLUMNS,
            maximum_tile_count: row_tiles.maximum_tile_count,
            experts_per_token: None,
            quantization_group_size: optional_4bit_group_size(weight_bits, group_size),
        },
    )?;
    let mut output_shape = rows_shape;
    *output_shape.last_mut().expect("rows have a width") = output_width;
    Ok(runtime.reshape(&projected, &output_shape)?)
}

/// The row tiles of `row_count` rows sorted over `expert_count` experts:
/// at most one partial tile an expert, so `ceil(rows / BM) + min(E, rows)`
/// bounds the list.
fn row_tiles(
    runtime: &MlxRuntime,
    kernels: &TiledExpertKernels,
    sorted_expert_ids: &MlxArray,
    (row_count, expert_count): (i32, i32),
    schedule: TiledExpertSchedule,
) -> Result<RowTiles, SortedExpertProjectionError> {
    if row_count <= 0 || expert_count <= 0 {
        return Err(unsupported(format!(
            "{row_count} rows over {expert_count} experts: both must be positive"
        )));
    }
    let maximum_tile_count = (row_count + schedule.rows_per_tile - 1) / schedule.rows_per_tile
        + expert_count.min(row_count);
    let bounds = kernels.bounds_array(runtime, row_count, maximum_tile_count)?;
    let mut outputs = runtime.apply_metal_kernel(
        &kernels.tile_list,
        &[sorted_expert_ids, &bounds],
        &[
            MlxMetalKernelOutput::new(vec![maximum_tile_count * 4], MlxDtype::UInt32),
            MlxMetalKernelOutput::new(vec![1], MlxDtype::UInt32),
        ],
        [TILE_LIST_THREADS, 1, 1],
        [TILE_LIST_THREADS, 1, 1],
        &[
            integer("BM", schedule.rows_per_tile),
            integer("E", expert_count),
        ],
    )?;
    let tile_count = last_output(&mut outputs)?;
    let tiles = last_output(&mut outputs)?;
    Ok(RowTiles {
        tiles,
        tile_count,
        maximum_tile_count,
    })
}

/// One launch of a tiled multiply.
struct TiledLaunch {
    schedule: TiledExpertSchedule,
    row_count: i32,
    output_width: i32,
    input_width: i32,
    column_blocks: i32,
    maximum_tile_count: i32,
    /// The token-row kernel's experts a token; `None` for sorted rows.
    experts_per_token: Option<i32>,
    /// Quantization group size (`32` or `64`) passed as `GS` only to the
    /// uniform 4-bit kernels whose signatures declare `@template GS int`.
    quantization_group_size: Option<i32>,
}

impl TiledLaunch {
    /// Threadgroups (32 lanes x 2 column simdgroups x one row simdgroup a
    /// 32 rows) over every (tile, column block); tiles past the list's
    /// length return at once.
    fn grid_and_threadgroup(&self) -> ([i32; 3], [i32; 3]) {
        let (row_simdgroups, group) = (
            self.schedule.rows_per_tile / 32,
            self.schedule.tiles_per_grid_group,
        );
        let (threadgroups_across, threadgroups_down) = if group > 0 {
            (
                group,
                (self.maximum_tile_count + group - 1) / group * self.column_blocks,
            )
        } else {
            (self.column_blocks, self.maximum_tile_count)
        };
        let grid = [
            threadgroups_across * 32,
            threadgroups_down * 2,
            row_simdgroups,
        ];
        (grid, [32, 2, row_simdgroups])
    }
}

fn run_tiled_kernel(
    runtime: &MlxRuntime,
    kernel: &MlxMetalKernel,
    inputs: &[&MlxArray],
    launch: &TiledLaunch,
) -> Result<MlxArray, SortedExpertProjectionError> {
    let mut template_arguments = vec![
        integer("N", launch.output_width),
        integer("K", launch.input_width),
        integer("GX", launch.schedule.tiles_per_grid_group),
    ];
    if let Some(experts_per_token) = launch.experts_per_token {
        template_arguments.push(integer("TOPK", experts_per_token));
    }
    if let Some(group_size) = launch.quantization_group_size {
        template_arguments.push(integer("GS", group_size));
    }
    let (grid, threadgroup) = launch.grid_and_threadgroup();
    let mut outputs = runtime.apply_metal_kernel(
        kernel,
        inputs,
        &[MlxMetalKernelOutput::new(
            vec![launch.row_count, launch.output_width],
            MlxDtype::BFloat16,
        )],
        grid,
        threadgroup,
        &template_arguments,
    )?;
    last_output(&mut outputs)
}

#[cfg(test)]
#[path = "tiled_expert_projection_tests.rs"]
mod tiled_expert_projection_tests;
