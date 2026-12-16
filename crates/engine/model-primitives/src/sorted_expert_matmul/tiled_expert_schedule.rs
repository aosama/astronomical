//! Tile-shape schedules for the tiled sorted-expert prefill multiplies.

use super::sorted_expert_quantized_matmul::{SortedExpertProjectionError, unsupported};

/// How a multiply's rows are tiled and its threadgroups laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TiledExpertSchedule {
    /// Rows of one expert a tile holds. A positive multiple of 32, one row
    /// simdgroup. The served down tile stays 64. The served gate and up tile
    /// is 64 below [`MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT`] average rows
    /// (matching `kLoaderThreads = 128` with zero idle simdgroups, #3174), 96
    /// from there up to [`WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT`], and 128 at
    /// or above it. At Ornith 1.5 122B shapes and 4,096 tokens, 128-row tiles
    /// on both multiplies stayed within GPU spread and 64-row tiles on both
    /// were slower. An earlier 35B prompt was also slower with 128-row tiles
    /// on both multiplies as one global constant; the 128-row gate tile is
    /// only the wide-band schedule, with down left at 64.
    pub rows_per_tile: i32,
    /// 0: grid (column block, tile). Otherwise the tile on the grid's x
    /// axis in groups of this many tiles, so a row tile's column blocks run
    /// next to each other and reuse the rows they just read.
    pub tiles_per_grid_group: i32,
}

/// Gate and up at 64-row tiles for narrow/medium chunks (`1..63` average rows
/// per expert, e.g. 128–1,536-token prompts and prefill tail chunks on a
/// 256-expert / top-8 model, #3174). Four simdgroups (128 threads) match
/// `kLoaderThreads = 128` without leaving extra simdgroups idle at K-step
/// barriers. Measured on 4-bit 35B-A3B layers with `mlx-performance-profiler`
/// against [`GATE_UP_SCHEDULE`] (`96`-row tiles), 0 mismatched bits:
/// - 256 tokens (8 rows/expert): -8.4% wall / -8.4% GPU (12 of 12 rounds)
/// - 512 tokens (16 rows/expert): -7.6% wall / -7.9% GPU (12 of 12 rounds)
/// - 1,024 tokens (32 rows/expert): -3.9% wall / -3.6% GPU (12 of 12 wall)
/// - 1,536 tokens (48 rows/expert): -2.9% wall / -2.7% GPU (11 of 12 wall)
///
/// At 2,048 tokens (64 rows/expert), `96`-row tiles win by 2.4% wall / 4.0% GPU.
pub const NARROW_GATE_UP_SCHEDULE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 64,
    tiles_per_grid_group: 32,
};

/// Average sorted rows an expert at which [`GATE_UP_SCHEDULE`] (96-row tiles)
/// replaces [`NARROW_GATE_UP_SCHEDULE`] (64-row tiles) (#3174).
pub const MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT: i32 = 64;

/// Gate and up over a 2,048-token chunk of a 35B-A3B layer (64 rows an
/// expert, K 2,048): 96-row tiles on the grid's x axis. The served path uses
/// this for `[MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT, WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT)`;
/// below that band it uses [`NARROW_GATE_UP_SCHEDULE`] and at or above
/// [`WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT`] it uses [`WIDE_GATE_UP_SCHEDULE`].
pub const GATE_UP_SCHEDULE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 96,
    tiles_per_grid_group: 32,
};

/// Gate and up at 128-row tiles. On 6-bit 35B-A3B shapes (Tiel oQ6e) with
/// 128 rows an expert (Automatic's 4,096-token MoE chunk on M5), this beat
/// [`GATE_UP_SCHEDULE`] by 2.5% wall / 2.4% GPU with identical bits, faster
/// in 12 of 12 rounds (`cargo measure tiel-6bit-tile-rows`, gate128_down64).
/// At 64 rows an expert (2,048 tokens) the same schedule was within spread
/// to slower, so the served path only picks it from
/// [`gate_up_schedule_for_average_rows_per_expert`]. That race was 6-bit;
/// the selector applies the same grid to 2-bit, 4-bit, and 8-bit because the
/// tile shape is rows and columns, not the weight width.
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
    } else if average_rows_per_expert > 0
        && average_rows_per_expert < MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT
    {
        NARROW_GATE_UP_SCHEDULE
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
pub(super) fn require_launchable_schedule(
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

#[cfg(test)]
#[path = "tiled_expert_schedule_tests.rs"]
mod tiled_expert_schedule_tests;
