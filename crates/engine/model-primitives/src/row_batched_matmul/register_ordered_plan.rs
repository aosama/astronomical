//! How one register-ordered projection call is laid out on the GPU: pure
//! arithmetic, unit-tested without a GPU.

use super::dispatch_plan::{
    OUTPUT_COLUMNS_PER_SIMDGROUP, QUANTIZATION_GROUP_SIZE, RowBatchedDispatchRefusal,
    check_weight_shape_for_group_size, input_slice_count, input_slice_count_for_group_size,
};

/// Which affine quantization packing a register-ordered weight uses. Both
/// packings store one 32-column tile and one quantization group in 256 uint32
/// words, so the register block size is identical while group size and code
/// width differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegisterOrderedFormat {
    FourBitGroup64,
    TwoBitGroup128,
}

impl RegisterOrderedFormat {
    #[must_use]
    pub const fn bits(self) -> i32 {
        match self {
            Self::FourBitGroup64 => 4,
            Self::TwoBitGroup128 => 2,
        }
    }

    #[must_use]
    pub const fn group_size(self) -> i32 {
        match self {
            Self::FourBitGroup64 => QUANTIZATION_GROUP_SIZE,
            Self::TwoBitGroup128 => 128,
        }
    }

    #[must_use]
    pub const fn values_per_word(self) -> i32 {
        32 / self.bits()
    }

    #[must_use]
    pub const fn from_quantization(bits: i32, group_size: i32) -> Option<Self> {
        match (bits, group_size) {
            (4, 64) => Some(Self::FourBitGroup64),
            (2, 128) => Some(Self::TwoBitGroup128),
            _ => None,
        }
    }
}

/// Rows one dispatch takes: eight 16-row blocks on the grid's second axis.
/// TensorFold's figure (`reg_rows`); a prompt chunk with more rows takes
/// the direct register-ordered prefill GEMM or MLX's restored GEMM per
/// [`uses_direct_prefill_matmul`].
pub const REGISTER_ORDERED_ROWS_PER_DISPATCH: i32 = 128;

/// Smallest row count at which restoring MLX layout for a narrow-output long-K
/// projection can amortize the weight restore over the GEMM.
pub const DIRECT_PREFILL_MINIMUM_RESTORE_ROWS: i32 = 256;

/// Largest row count where direct 4-bit group-64 register-ordered prefill GEMM
/// beats or matches MLX's restored double-buffered NAX GEMM.
pub const DIRECT_PREFILL_MAXIMUM_ROWS_4BIT: i32 = 512;

/// Largest row count where direct 2-bit group-128 register-ordered prefill GEMM
/// beats MLX's restored double-buffered NAX GEMM.
pub const DIRECT_PREFILL_MAXIMUM_ROWS_2BIT: i32 = 256;

/// Smallest input width (`K`) at which a narrow/square projection (`N <= K`)
/// benefits from MLX's restored GEMM instead of the direct register-ordered
/// prefill kernel (avoiding wide-input `group_sums` + long serial K loops).
pub const DIRECT_PREFILL_MINIMUM_RESTORE_INPUT_WIDTH: i32 = 4096;

/// Whether a multi-row pass (`row_count > REGISTER_ORDERED_ROWS_PER_DISPATCH`)
/// should run through the direct register-ordered prefill GEMM without
/// restoring a transient MLX-layout weight copy (`#3177`).
///
/// 12-round interleaved `mlx-performance-profiler` verdicts across wide fused
/// shapes (`34816x5120`, `16512x5120`, `14336x5120`) on Apple Silicon:
/// - `FourBitGroup64` (BF16): direct wins `-7.2%` to `-10.5%` at `M = 256`
///   (12/12) and `-2.3%` to parity at `M = 512`, then loses `+2.4%` to `+6.3%`
///   at `M = 1024` and `+7.1%` to `+8.0%` at `M = 2048` (0/12) to MLX's
///   double-buffered NAX GEMM; large narrow-output long-K (`5120x17408 M=512`)
///   loses `+11%`.
/// - `TwoBitGroup128` (FP16): direct wins `-3.3%` to `-3.5%` at `M = 256`
///   (12/12) on wide shapes, then loses `+0.8%` to `+2.5%` at `M = 512`,
///   `+4.6%` to `+6.0%` at `M = 1024`, and `+3.6%` to `+6.6%` at `M = 2048`
///   (0/12). Both formats apply the same narrow-output long-K (`N <= K &&
///   K >= 4096`) exclusion at `M >= 256`.
#[must_use]
pub const fn uses_direct_prefill_matmul(
    row_count: i32,
    output_width: i32,
    input_width: i32,
    format: RegisterOrderedFormat,
) -> bool {
    if row_count <= 0 || output_width <= 0 || input_width <= 0 {
        return false;
    }
    let format_maximum_rows = match format {
        RegisterOrderedFormat::FourBitGroup64 => DIRECT_PREFILL_MAXIMUM_ROWS_4BIT,
        RegisterOrderedFormat::TwoBitGroup128 => DIRECT_PREFILL_MAXIMUM_ROWS_2BIT,
    };
    if row_count > format_maximum_rows {
        return false;
    }
    output_width > input_width
        || row_count < DIRECT_PREFILL_MINIMUM_RESTORE_ROWS
        || input_width < DIRECT_PREFILL_MINIMUM_RESTORE_INPUT_WIDTH
}

const ROW_BLOCK_HEIGHT: i32 = 16;
const SIMDGROUP_WIDTH: i32 = 32;
/// Words of register-ordered codes per 32-column tile and 64-value group.
pub const REGISTER_BLOCK_WORDS: i32 = 256;

/// Input slices TensorFold measured fastest on an M5 for the Qwen 27B's
/// projection shapes `(output, input)`, streamed over every layer. Shapes not
/// listed take `input_slice_count`. Fused shapes are listed by their fused
/// width: 6,240 is the DeltaNet z | b | a stack and 2,048 attention's k | v.
/// Every shape was measured again at a verify pass's 16 rows and at one by
/// `cargo measure register-order-slice-verdict` (#2601); the counts that
/// changed won all or nearly all of twelve interleaved rounds at both: gate
/// and up 4 (4% faster than 2), down 8 (12% faster than 4 at 16 rows),
/// 12,288 wide 8 (6% faster than 2), 6,144 wide 1 and 1,024 wide 4 (5%
/// faster than the default 8).
/// Fused dense 27B shapes (`34816x5120` = `[gate; up]`, `16512x5120` =
/// `[qkv; z; b; a]`, `14336x5120` = `[q; k; v]`) were swept across `SK = 1,2,4,8`
/// in `mlx-performance-profiler` (#3177): `SK = 8` beat default splits in 12/12
/// rounds on all three (`-8.9%` at M=16 / `-4.0%` at M=1 on `34816x5120`,
/// `-3.9%` / `-4.4%` on `16512x5120`, `-0.5%` at M=16 on `14336x5120`).
const MEASURED_SLICE_COUNTS: [(i32, i32, i32); 12] = [
    (10240, 5120, 2),
    (6240, 5120, 4),
    (5120, 6144, 4),
    (12288, 5120, 8),
    (2048, 5120, 8),
    (17408, 5120, 4),
    (5120, 17408, 8),
    (6144, 5120, 1),
    (1024, 5120, 4),
    (34816, 5120, 8),
    (16512, 5120, 8),
    (14336, 5120, 8),
];

/// The input slices a 4-bit register-ordered weight of this shape always takes.
/// It depends on the shape only, so a row's bits are the same at every row
/// count, one-row decode steps included.
pub fn register_ordered_slice_count(output_width: i32, input_width: i32) -> i32 {
    for (measured_output, measured_input, slice_count) in MEASURED_SLICE_COUNTS {
        if measured_output == output_width && measured_input == input_width {
            return slice_count;
        }
    }
    input_slice_count(output_width, input_width)
}

/// Input slices measured fastest in `mlx-performance-profiler` (12 interleaved
/// rounds over rotated weight copies) for fused 2-bit group-128 dense 27B
/// shapes:
/// - `34816x5120` (`[gate; up]`): `SK = 4` beat `SK = 1` by `-5.8%` (10/12 at
///   M=16, 9/12 at M=8) while avoiding `SK = 8`'s higher threadgroup SRAM.
/// - `16384x5120` (`[qkv; z]`): `SK = 5` beat `SK = 2` by `-5.5%` (10/12 at
///   M=16, parity at M=8).
/// - `14336x5120` (`[q; k; v]`): `SK = 2` beat `SK = 4` by `-2.8%` (12/12 at
///   M=8, `-1.2%` at M=16).
/// - `5120x6144` (`o_proj` / `out_proj`): `SK = 3` beat `SK = 4` by `-7.3%`
///   at M=8 (12/12 rounds, 16 groups/slice with 4 KiB SRAM for higher TG
///   occupancy) while staying at parity at M=16 (`1.91 vs 1.93 ms`) and M=1.
/// - `248320x5120` (`lm_head`): `SK = 2` beat `SK = 1` by `-6.5%` at M=16 and
///   `-6.9%` at M=8 (`SK >= 4` regressed `+20%..+70%`).
///   (`5120x17408` stays at `SK = 8`, which beat `SK in {2, 4, 6, 12, 16}` by
///   `+4.1%..+41.6%` across M=16, M=8, and M=1.)
const MEASURED_SLICE_COUNTS_2BIT: [(i32, i32, i32); 5] = [
    (34816, 5120, 4),
    (16384, 5120, 5),
    (14336, 5120, 2),
    (5120, 6144, 3),
    (248320, 5120, 2),
];

/// Minimum group count at which an unlisted wide 2-bit projection (such as a
/// narrowed ~41K-row draft-vocabulary head) takes at least two slices so each
/// threadgroup keeps two simdgroups in flight rather than dropping to `SK = 1`.
const TWO_BIT_MINIMUM_TWO_SLICE_GROUPS: i32 = 16;

/// The input slices a register-ordered weight of `format` and shape always
/// takes. 2-bit group-128 has half as many groups per input width as 4-bit
/// group-64; listed fused 27B shapes use their profiler-measured splits, while
/// other shapes fall back to `input_slice_count_for_group_size` (with at least
/// `SK = 2` when `K / 128 >= 16` so wide output heads keep two simdgroups per
/// threadgroup).
pub fn register_ordered_slice_count_for_format(
    output_width: i32,
    input_width: i32,
    format: RegisterOrderedFormat,
) -> i32 {
    match format {
        RegisterOrderedFormat::FourBitGroup64 => {
            register_ordered_slice_count(output_width, input_width)
        }
        RegisterOrderedFormat::TwoBitGroup128 => {
            for (measured_output, measured_input, slice_count) in MEASURED_SLICE_COUNTS_2BIT {
                if measured_output == output_width && measured_input == input_width {
                    return slice_count;
                }
            }
            let base =
                input_slice_count_for_group_size(output_width, input_width, format.group_size());
            let group_count = input_width / format.group_size();
            if base == 1 && group_count >= TWO_BIT_MINIMUM_TWO_SLICE_GROUPS {
                2
            } else {
                base
            }
        }
    }
}

/// Everything one dispatch needs, from the shape, the slices and the rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegisterOrderedDispatchPlan {
    /// Rows rounded up to whole 16-row blocks; the group sums are this tall.
    pub padded_row_count: i32,
    pub grid: [i32; 3],
    pub threadgroup: [i32; 3],
    pub group_sum_grid: [i32; 3],
    pub group_sum_threadgroup: [i32; 3],
}

impl RegisterOrderedDispatchPlan {
    pub fn plan(
        row_count: i32,
        output_width: i32,
        input_width: i32,
        input_slice_count: i32,
    ) -> Result<Self, RowBatchedDispatchRefusal> {
        Self::plan_for_format(
            row_count,
            output_width,
            input_width,
            input_slice_count,
            RegisterOrderedFormat::FourBitGroup64,
        )
    }

    pub fn plan_for_format(
        row_count: i32,
        output_width: i32,
        input_width: i32,
        input_slice_count: i32,
        format: RegisterOrderedFormat,
    ) -> Result<Self, RowBatchedDispatchRefusal> {
        if !(1..=REGISTER_ORDERED_ROWS_PER_DISPATCH).contains(&row_count) {
            return Err(RowBatchedDispatchRefusal::RowCount { row_count });
        }
        check_weight_shape_for_group_size(output_width, input_width, format.group_size())?;
        let row_block_count = (row_count + ROW_BLOCK_HEIGHT - 1) / ROW_BLOCK_HEIGHT;
        let column_tile_count = output_width / OUTPUT_COLUMNS_PER_SIMDGROUP;
        let group_count = input_width / format.group_size();
        Ok(Self {
            padded_row_count: row_block_count * ROW_BLOCK_HEIGHT,
            grid: [
                column_tile_count * SIMDGROUP_WIDTH * input_slice_count,
                row_block_count,
                1,
            ],
            threadgroup: [SIMDGROUP_WIDTH * input_slice_count, 1, 1],
            group_sum_grid: [group_count, row_block_count * ROW_BLOCK_HEIGHT, 1],
            group_sum_threadgroup: [group_count.min(256), 1, 1],
        })
    }
}

/// The conversion's grid for 4-bit group-64: one 256-thread threadgroup per
/// tile and group.
pub fn register_order_conversion_grid(output_width: i32, input_width: i32) -> ([i32; 3], [i32; 3]) {
    register_order_conversion_grid_for_format(
        output_width,
        input_width,
        RegisterOrderedFormat::FourBitGroup64,
    )
}

/// The conversion's grid for `format`: one 256-thread threadgroup per tile
/// and quantization group.
pub fn register_order_conversion_grid_for_format(
    output_width: i32,
    input_width: i32,
    format: RegisterOrderedFormat,
) -> ([i32; 3], [i32; 3]) {
    let block_count =
        (output_width / OUTPUT_COLUMNS_PER_SIMDGROUP) * (input_width / format.group_size());
    (
        [block_count * REGISTER_BLOCK_WORDS, 1, 1],
        [REGISTER_BLOCK_WORDS, 1, 1],
    )
}
