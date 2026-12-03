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
//! The kernels read 2-bit, 4-bit and 6-bit group-64 stacks with bf16 scales,
//! one kernel pair a width. A stack's width is read from its own shape, and a
//! width whose kernels were not declared (its probe did not pass) is refused,
//! so the chunk keeps MLX's route.

use std::cell::RefCell;
use std::collections::HashMap;

use mlx_bridge::{MlxArray, MlxDtype, MlxMetalKernel, MlxMetalKernelOutput};
use runtime_integration::{MlxRuntime, MlxRuntimeError};

use crate::metal_kernel_declaration::declare_metal_kernel;
use crate::metal_kernel_template::integer;
use crate::metal_kernels::{
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_2BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_4BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_6BIT_TOKEN_ROWS,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILE_LIST, ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_2BIT,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_4BIT,
    ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_6BIT,
};
use metal_kernel_declarations::MetalKernelSource;

use super::sorted_expert_quantized_matmul::{
    ExpertStack, SortedExpertProjectionError, bf16_row_count, last_output, unsupported,
    uploaded_i32_array,
};

/// Output columns a threadgroup computes (two 32-column simdgroups).
const TILE_COLUMNS: i32 = 64;
/// Threads of the one threadgroup that builds a tile list.
const TILE_LIST_THREADS: i32 = 1_024;
/// Weight steps are one 64-value quantization group deep.
const STEP_DEPTH: i32 = 64;
/// The weight bit widths the tiled kernels read, each with its own kernels.
/// The first schedules were raced at 4 bits. 6-bit stacks took 26.3% less
/// GPU time than MLX's sorted route on those schedules (2,048 tokens). Later
/// 6-bit races kept the down tile at 64 rows and widened gate and up to 128
/// once an expert averages at least 96 rows
/// ([`gate_up_schedule_for_average_rows_per_expert`]). 2-bit uses the same
/// schedules and MLX's 2-bit dequantize. On Ornith 1.5 122B shapes at 4,096
/// tokens, four layers on the 96-row gate schedule took 10.2% less GPU time
/// than MLX's sorted route (12 of 12 rounds).
pub const TILED_WEIGHT_BITS: [i32; 3] = [2, 4, 6];

/// How a multiply's rows are tiled and its threadgroups laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledExpertSchedule {
    /// Rows of one expert a tile holds. A positive multiple of 32, one row
    /// simdgroup. The served down tile stays 64. The served gate and up tile
    /// is 96 below [`WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT`] average rows and
    /// 128 at or above it. At Ornith 1.5 122B shapes and 4,096 tokens,
    /// 128-row tiles on both multiplies stayed within GPU spread and 64-row
    /// tiles on both were slower. An earlier 35B prompt was also slower with
    /// 128-row tiles on both multiplies as one global constant; the 128-row
    /// gate tile is only the wide-band schedule, with down left at 64.
    pub rows_per_tile: i32,
    /// 0: grid (column block, tile). Otherwise the tile on the grid's x
    /// axis in groups of this many tiles, so a row tile's column blocks run
    /// next to each other and reuse the rows they just read.
    pub tiles_per_grid_group: i32,
}

/// Gate and up over a 2,048-token chunk of a 35B-A3B layer (64 rows an
/// expert, K 2,048): 96-row tiles on the grid's x axis, the configuration
/// oMLX's planner picks at 48-95 rows an expert and K of 1,024 or more.
/// The served path uses this when the average rows an expert are below
/// [`WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT`]; at or above that band it uses
/// [`WIDE_GATE_UP_SCHEDULE`].
pub const GATE_UP_SCHEDULE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 96,
    tiles_per_grid_group: 32,
};

/// Gate and up at 128-row tiles. On 6-bit 35B-A3B shapes (Tiel oQ6e) with
/// 128 rows an expert (Automatic's 4,096-token MoE chunk on M5), this beat
/// [`GATE_UP_SCHEDULE`] by 2.5% wall / 2.4% GPU with identical bits, faster
/// in 12 of 12 rounds (`cargo measure-tiel-6bit-tile-rows`, gate128_down64).
/// At 64 rows an expert (2,048 tokens) the same schedule was within spread
/// to slower, so the served path only picks it from
/// [`gate_up_schedule_for_average_rows_per_expert`]. That race was 6-bit;
/// the selector applies the same grid to 2-bit and 4-bit because the tile
/// shape is rows and columns, not the weight width.
pub const WIDE_GATE_UP_SCHEDULE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 128,
    tiles_per_grid_group: 32,
};

/// Average sorted rows an expert at which [`WIDE_GATE_UP_SCHEDULE`] replaces
/// [`GATE_UP_SCHEDULE`]. Matches the top of oMLX's 48-95 band for the 96-row
/// tile; at Automatic's 4,096-token MoE chunk the average is 128.
pub const WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT: i32 = 96;

/// Picks the gate/up tile from the average sorted rows an expert
/// (`assignments / expert_count`). That mean does not change when the rows
/// are spread unevenly; a hot expert can be fuller than this average.
#[must_use]
pub const fn gate_up_schedule_for_average_rows_per_expert(
    average_rows_per_expert: i32,
) -> TiledExpertSchedule {
    if average_rows_per_expert >= WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT {
        WIDE_GATE_UP_SCHEDULE
    } else {
        GATE_UP_SCHEDULE
    }
}

/// The down projection (K 512): 64-row tiles on the grid's x axis. Raced
/// against oMLX's kernels in one process on an M5 Pro (2026-11-27, same
/// bits), a 35B-A3B layer's routed experts took 6.16 ms against 6.43 ms with
/// the plain layout at 2,048 tokens, and 19.31 against 20.02 ms at 8,192
/// (`tools/tiled_vs_omlx_race.py` in the performance-parity repository).
/// Keeping down at 64 while widening gate/up at 4,096 tokens beat widening
/// both to 128 (−2.5% against −1.8%).
pub const DOWN_SCHEDULE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 64,
    tiles_per_grid_group: 32,
};

/// Refuses a schedule the grid cannot cover. The row simdgroups are
/// `rows_per_tile / 32`, so any other count leaves rows of a full tile with
/// no simdgroup and would change bits.
fn require_launchable_schedule(
    schedule: TiledExpertSchedule,
) -> Result<(), SortedExpertProjectionError> {
    if schedule.rows_per_tile <= 0 || schedule.rows_per_tile % 32 != 0 {
        return Err(unsupported(format!(
            "{} rows a tile: the tiled kernels need a positive multiple of 32",
            schedule.rows_per_tile
        )));
    }
    if schedule.tiles_per_grid_group < 0 {
        return Err(unsupported(format!(
            "{} tiles a grid group: zero is the plain layout, and a group is positive",
            schedule.tiles_per_grid_group
        )));
    }
    Ok(())
}

/// The gate/up and down kernels of `width`, when `requested` asks for it.
fn declared_width(
    requested: &[i32],
    width: i32,
    gate_up_swiglu: &MetalKernelSource,
    matmul: &MetalKernelSource,
) -> Result<Option<TiledKernelPair>, MlxRuntimeError> {
    if !requested.contains(&width) {
        return Ok(None);
    }
    Ok(Some(TiledKernelPair::declare(gate_up_swiglu, matmul)?))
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
    two_bit: Option<TiledKernelPair>,
    four_bit: Option<TiledKernelPair>,
    six_bit: Option<TiledKernelPair>,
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
        Ok(Self {
            tile_list: declare_metal_kernel(&ASTRO_PRIMITIVE_SORTED_EXPERT_TILE_LIST, &[])?,
            two_bit: declared_width(
                weight_bits,
                2,
                &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_2BIT_TOKEN_ROWS,
                &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_2BIT,
            )?,
            four_bit: declared_width(
                weight_bits,
                4,
                &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_4BIT_TOKEN_ROWS,
                &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_4BIT,
            )?,
            six_bit: declared_width(
                weight_bits,
                6,
                &ASTRO_PRIMITIVE_SORTED_EXPERT_GATE_UP_SWIGLU_6BIT_TOKEN_ROWS,
                &ASTRO_PRIMITIVE_SORTED_EXPERT_TILED_MATMUL_6BIT,
            )?,
            bounds_arrays: RefCell::default(),
        })
    }

    /// The bit widths these kernels read, in `TILED_WEIGHT_BITS` order.
    #[must_use]
    pub fn weight_bits(&self) -> Vec<i32> {
        let mut weight_bits = Vec::new();
        if self.two_bit.is_some() {
            weight_bits.push(2);
        }
        if self.four_bit.is_some() {
            weight_bits.push(4);
        }
        if self.six_bit.is_some() {
            weight_bits.push(6);
        }
        weight_bits
    }

    /// The kernel pair of `weight_bits`, or a refusal when that width was
    /// not declared.
    fn kernel_pair(
        &self,
        weight_bits: i32,
    ) -> Result<&TiledKernelPair, SortedExpertProjectionError> {
        let kernel_pair = match weight_bits {
            2 => self.two_bit.as_ref(),
            4 => self.four_bit.as_ref(),
            6 => self.six_bit.as_ref(),
            _ => None,
        };
        kernel_pair.ok_or_else(|| {
            unsupported(format!(
                "{weight_bits}-bit stacks: these tiled kernels were declared for widths {:?}",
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
    let gate_shape = tiled_stack_shape(stacks.0)?;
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
    let gate_shape = tiled_stack_shape(gate)?;
    if tiled_stack_shape(up)? != gate_shape {
        return Err(unsupported(
            "the gate and up stacks differ in shape or bits".to_owned(),
        ));
    }
    let TiledStackShape {
        expert_count,
        output_width,
        input_width,
        weight_bits,
    } = gate_shape;
    let kernel_pair = kernels.kernel_pair(weight_bits)?;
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
        &kernel_pair.gate_up_swiglu,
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
    } = tiled_stack_shape(experts)?;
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
        },
    )?;
    let mut output_shape = rows_shape;
    *output_shape.last_mut().expect("rows have a width") = output_width;
    Ok(runtime.reshape(&projected, &output_shape)?)
}

/// The shape and bit width of an expert stack the tiled kernels read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TiledStackShape {
    expert_count: i32,
    output_width: i32,
    input_width: i32,
    weight_bits: i32,
}

/// Reads a group-64 stack's shape and bit width: the input width from the
/// scales (one a 64-value group), the bits from the packed words a row
/// (input x bits / 32). A width outside `TILED_WEIGHT_BITS`, a word count
/// that matches no width, or any dtype but uint32 words with bf16 scales and
/// biases is refused rather than misread.
fn tiled_stack_shape(
    experts: &ExpertStack<'_>,
) -> Result<TiledStackShape, SortedExpertProjectionError> {
    let weight_shape = experts.packed_weight.shape();
    let scale_shape = experts.scales.shape();
    let (&[expert_count, output_width, packed_words], &[scale_experts, scale_rows, groups]) =
        (&weight_shape[..], &scale_shape[..])
    else {
        return Err(unsupported(format!(
            "weight {weight_shape:?} and scales {scale_shape:?}: expected [experts, output, words] and [experts, output, groups]"
        )));
    };
    let input_width = groups * STEP_DEPTH;
    let dtypes_match = experts.packed_weight.dtype() == MlxDtype::UInt32
        && experts.scales.dtype() == MlxDtype::BFloat16
        && experts.biases.dtype() == MlxDtype::BFloat16;
    let weight_bits = TILED_WEIGHT_BITS
        .into_iter()
        .find(|weight_bits| packed_words * 32 == input_width * weight_bits);
    let (true, Some(weight_bits)) = (
        dtypes_match
            && (scale_experts, scale_rows) == (expert_count, output_width)
            && experts.biases.shape() == scale_shape,
        weight_bits,
    ) else {
        return Err(unsupported(format!(
            "weight {weight_shape:?} {:?}, scales {scale_shape:?} {:?}: the tiled kernels read group-64 stacks of widths {TILED_WEIGHT_BITS:?} with bf16 scales",
            experts.packed_weight.dtype(),
            experts.scales.dtype()
        )));
    };
    Ok(TiledStackShape {
        expert_count,
        output_width,
        input_width,
        weight_bits,
    })
}

/// Refuses widths the tiles cannot cover exactly: `weight_rows` (2 x output
/// for a paired gate/up) a multiple of 64 and the input a positive multiple
/// of the 64-deep step.
fn check_tileable(weight_rows: i32, input_width: i32) -> Result<(), SortedExpertProjectionError> {
    if weight_rows <= 0
        || weight_rows % TILE_COLUMNS != 0
        || input_width <= 0
        || input_width % STEP_DEPTH != 0
    {
        return Err(unsupported(format!(
            "{weight_rows} weight rows and {input_width} inputs: the tiled kernels need multiples of 64"
        )));
    }
    Ok(())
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
}

impl TiledLaunch {
    /// Threadgroups (32 lanes x 2 column simdgroups x one row simdgroup a
    /// 32 rows) over every (tile, column block); tiles past the list's
    /// length return at once.
    fn grid_and_threadgroup(&self) -> ([i32; 3], [i32; 3]) {
        let row_simdgroups = self.schedule.rows_per_tile / 32;
        let group = self.schedule.tiles_per_grid_group;
        let (threadgroups_across, threadgroups_down) = if group > 0 {
            (
                group,
                (self.maximum_tile_count + group - 1) / group * self.column_blocks,
            )
        } else {
            (self.column_blocks, self.maximum_tile_count)
        };
        (
            [
                threadgroups_across * 32,
                threadgroups_down * 2,
                row_simdgroups,
            ],
            [32, 2, row_simdgroups],
        )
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
mod tiled_expert_schedule_tests {
    use super::{
        DOWN_SCHEDULE, GATE_UP_SCHEDULE, WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT,
        WIDE_GATE_UP_SCHEDULE, TiledExpertSchedule, gate_up_schedule_for_average_rows_per_expert,
        require_launchable_schedule,
    };

    #[test]
    fn should_refuse_a_row_tile_the_grid_cannot_cover() {
        let off_multiple = TiledExpertSchedule {
            rows_per_tile: 100,
            tiles_per_grid_group: 32,
        };
        let negative_rows = TiledExpertSchedule {
            rows_per_tile: -32,
            tiles_per_grid_group: 32,
        };
        let negative_group = TiledExpertSchedule {
            rows_per_tile: 64,
            tiles_per_grid_group: -1,
        };
        assert!(require_launchable_schedule(off_multiple).is_err());
        assert!(require_launchable_schedule(negative_rows).is_err());
        assert!(require_launchable_schedule(negative_group).is_err());
    }

    #[test]
    fn should_refuse_a_zero_row_tile() {
        let zero_rows = TiledExpertSchedule {
            rows_per_tile: 0,
            tiles_per_grid_group: 0,
        };
        assert!(require_launchable_schedule(zero_rows).is_err());
    }

    #[test]
    fn should_accept_the_served_schedules_and_one_simdgroup() {
        let one_simdgroup = TiledExpertSchedule {
            rows_per_tile: 32,
            tiles_per_grid_group: 0,
        };
        assert!(require_launchable_schedule(GATE_UP_SCHEDULE).is_ok());
        assert!(require_launchable_schedule(DOWN_SCHEDULE).is_ok());
        assert!(require_launchable_schedule(WIDE_GATE_UP_SCHEDULE).is_ok());
        assert!(require_launchable_schedule(one_simdgroup).is_ok());
    }

    #[test]
    fn should_keep_96_row_gate_tiles_when_the_average_is_not_positive() {
        assert_eq!(
            gate_up_schedule_for_average_rows_per_expert(0),
            GATE_UP_SCHEDULE
        );
        assert_eq!(
            gate_up_schedule_for_average_rows_per_expert(-1),
            GATE_UP_SCHEDULE
        );
    }

    #[test]
    fn should_keep_96_row_gate_tiles_below_the_wide_band() {
        assert_eq!(
            gate_up_schedule_for_average_rows_per_expert(64),
            GATE_UP_SCHEDULE
        );
        assert_eq!(
            gate_up_schedule_for_average_rows_per_expert(WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT - 1),
            GATE_UP_SCHEDULE
        );
    }

    #[test]
    fn should_widen_gate_tiles_at_and_above_the_wide_band() {
        assert_eq!(
            gate_up_schedule_for_average_rows_per_expert(WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT),
            WIDE_GATE_UP_SCHEDULE
        );
        assert_eq!(
            gate_up_schedule_for_average_rows_per_expert(128),
            WIDE_GATE_UP_SCHEDULE
        );
    }
}
