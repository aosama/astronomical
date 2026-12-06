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
/// several dispatches, each reading the weight once for its 128 rows.
pub const REGISTER_ORDERED_ROWS_PER_DISPATCH: i32 = 128;
/// The fewest rows for which a pass restores MLX's layout for itself and
/// multiplies with MLX's own kernel (`restored_layout_matmul`).
///
/// A prompt chunk's bits need not match a reply token's, so a chunk is free
/// to take whichever kernel is fastest, and for many rows that is MLX's on
/// MLX's layout. Restoring costs one read and one write of the projection,
/// the same whatever the rows, so it pays once the rows are many. Dense 27B
/// shapes on MLX 0.32.5, against MLX's layout
/// (`cargo measure register-order-verdict`, twelve interleaved rounds):
///
/// | Rows  | Register-ordered kernel | Restored for the pass |
/// |-------|-------------------------|-----------------------|
/// | 256   | +13 to +29%             | +16 to +22%           |
/// | 512   | +13 to +33%             | +7 to +11%            |
/// | 1,024 | +12 to +38%             | +4 to +7%             |
/// | 2,048 | +11 to +38%             | +1 to +4%             |
pub const FEWEST_ROWS_A_PASS_RESTORES_MLX_LAYOUT_FOR: i32 = 512;

/// Whether a pass of `row_count` rows restores MLX's layout for itself.
#[must_use]
pub const fn pass_restores_mlx_layout(row_count: i32) -> bool {
    row_count >= FEWEST_ROWS_A_PASS_RESTORES_MLX_LAYOUT_FOR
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
const MEASURED_SLICE_COUNTS: [(i32, i32, i32); 9] = [
    (10240, 5120, 2),
    (6240, 5120, 4),
    (5120, 6144, 4),
    (12288, 5120, 8),
    (2048, 5120, 8),
    (17408, 5120, 4),
    (5120, 17408, 8),
    (6144, 5120, 1),
    (1024, 5120, 4),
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

/// The input slices a register-ordered weight of `format` and shape always
/// takes. 2-bit group-128 has half as many groups per input width as 4-bit
/// group-64, so `input_slice_count_for_group_size` already selects the fastest
/// measured splits on M5 Pro across all seven dense 27B shapes (`17408x5120 -> 2`,
/// `5120x17408 -> 8`, `10240x5120 -> 4`, `6144x5120 -> 4`, `5120x6144 -> 4`,
/// `12288x5120 -> 4`, `1024x5120 -> 4`).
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
            input_slice_count_for_group_size(output_width, input_width, format.group_size())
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
