//! Tile-schedule races for the tiled sorted-expert kernels at the 6-bit
//! 35B-A3B's shapes (Tiel oQ6e): other row tiles and grid groups against the
//! fixed 96-row gate and 64-row down reference, same bits required. The
//! served schedule's constants cite these races
//! (`model_primitives::sorted_expert_matmul::tiled_expert_schedule`), so run
//! them again when a tiled kernel or its grid changes:
//! `cargo measure tiel-6bit-tile-rows`. No model; about a minute.

use model_serving::sorted_expert_matmul::{
    DOWN_SCHEDULE, TiledExpertSchedule, WIDE_GATE_UP_SCHEDULE,
};
use serial_test::serial;

use super::sorted_expert_tiled_layer_verdict::{
    EXPERT_WIDTH, ExpertRoute, HIDDEN_WIDTH, TiledVerdictCase, run_tile_row_verdict,
};

/// 128-row tiles for both multiplies. At 4,096 tokens this model averages
/// 128 rows an expert, outside the 48-95 band the 96-row gate tile was chosen for.
const WIDE_ROW_TILE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 128,
    tiles_per_grid_group: 32,
};

const fn wide_row_tiles() -> ExpertRoute {
    ExpertRoute::Tiled {
        gate_up: WIDE_ROW_TILE,
        down: WIDE_ROW_TILE,
    }
}

/// 64-row tiles for both multiplies. The served down tile is already 64;
/// this asks whether the gate and up tile should match it at these widths.
const NARROW_ROW_TILE: TiledExpertSchedule = TiledExpertSchedule {
    rows_per_tile: 64,
    tiles_per_grid_group: 32,
};

const fn narrow_row_tiles() -> ExpertRoute {
    ExpertRoute::Tiled {
        gate_up: NARROW_ROW_TILE,
        down: NARROW_ROW_TILE,
    }
}

/// 6-bit 35B-A3B (Tiel oQ6e shapes): race tile schedules against the fixed
/// 96/64 reference. Prefill breakdown on Tiel put gate/up and down well below
/// both ceilings (`limited_by: neither`), so schedule races are the first
/// lever before writing new Metal.
#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_64_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: 64-row tiles against the 96/64 reference at 2048 tokens",
        ),
        narrow_row_tiles(),
        "rows64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_128_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: 128-row tiles against the 96/64 reference at 2048 tokens",
        ),
        wide_row_tiles(),
        "rows128",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_64_at_4096_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            4_096,
            "6-bit 35B-A3B routed experts: 64-row tiles against the 96/64 reference at 4096 tokens",
        ),
        narrow_row_tiles(),
        "rows64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_rows_of_128_at_4096_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            4_096,
            "6-bit 35B-A3B routed experts: 128-row tiles against the 96/64 reference at 4096 tokens",
        ),
        wide_row_tiles(),
        "rows128",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_grid_group_16_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: tiles_per_grid_group 16 against served 32 at 2048 tokens",
        ),
        ExpertRoute::Tiled {
            gate_up: TiledExpertSchedule {
                rows_per_tile: 96,
                tiles_per_grid_group: 16,
            },
            down: TiledExpertSchedule {
                rows_per_tile: 64,
                tiles_per_grid_group: 16,
            },
        },
        "grid16",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_tile_grid_group_64_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B routed experts: tiles_per_grid_group 64 against served 32 at 2048 tokens",
        ),
        ExpertRoute::Tiled {
            gate_up: TiledExpertSchedule {
                rows_per_tile: 96,
                tiles_per_grid_group: 64,
            },
            down: TiledExpertSchedule {
                rows_per_tile: 64,
                tiles_per_grid_group: 64,
            },
        },
        "grid64",
    );
}

fn six_bit_35b_case(prompt_tokens: i32, report_title: &'static str) -> TiledVerdictCase {
    TiledVerdictCase {
        baseline_route: ExpertRoute::MlxSorted,
        baseline_name: "mlx",
        weight_bits: 6,
        prompt_tokens,
        seed: 2_730,
        report_title,
        hidden_width: HIDDEN_WIDTH,
        expert_width: EXPERT_WIDTH,
    }
}

/// Gate and up at 128 rows (fills at 4,096 tokens / 128 rows an expert) with
/// the served 64-row down tile kept — the schedule
/// `gate_up_schedule_for_average_rows_per_expert` selects from 96 rows up.
const fn wide_gate_served_down() -> ExpertRoute {
    ExpertRoute::Tiled {
        gate_up: WIDE_GATE_UP_SCHEDULE,
        down: DOWN_SCHEDULE,
    }
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_wide_gate_served_down_at_4096_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            4_096,
            "6-bit 35B-A3B: 128-row gate/up with served 64-row down at 4096 tokens",
        ),
        wide_gate_served_down(),
        "gate128_down64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_wide_gate_served_down_at_2048_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            2_048,
            "6-bit 35B-A3B: 128-row gate/up with served 64-row down at 2048 tokens",
        ),
        wide_gate_served_down(),
        "gate128_down64",
    );
}

#[test]
#[ignore = "performance measurement on the GPU; run through cargo measure tiel-6bit-tile-rows"]
#[serial]
fn should_give_a_verdict_on_the_6bit_35b_wide_gate_served_down_at_8192_tokens() {
    run_tile_row_verdict(
        &six_bit_35b_case(
            8_192,
            "6-bit 35B-A3B: 128-row gate/up with served 64-row down at 8192 tokens",
        ),
        wide_gate_served_down(),
        "gate128_down64",
    );
}
