use super::{
    DOWN_SCHEDULE, GATE_UP_SCHEDULE, MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT,
    NARROW_GATE_UP_SCHEDULE, TiledExpertSchedule, WIDE_GATE_UP_AVERAGE_ROWS_PER_EXPERT,
    WIDE_GATE_UP_SCHEDULE, gate_up_schedule_for_average_rows_per_expert,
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
    assert!(require_launchable_schedule(NARROW_GATE_UP_SCHEDULE).is_ok());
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
fn should_select_64_row_gate_tiles_in_the_narrow_band() {
    assert_eq!(
        gate_up_schedule_for_average_rows_per_expert(1),
        NARROW_GATE_UP_SCHEDULE
    );
    assert_eq!(
        gate_up_schedule_for_average_rows_per_expert(16),
        NARROW_GATE_UP_SCHEDULE
    );
    assert_eq!(
        gate_up_schedule_for_average_rows_per_expert(MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT - 1),
        NARROW_GATE_UP_SCHEDULE
    );
}

#[test]
fn should_keep_96_row_gate_tiles_between_medium_and_wide_bands() {
    assert_eq!(
        gate_up_schedule_for_average_rows_per_expert(MEDIUM_GATE_UP_AVERAGE_ROWS_PER_EXPERT),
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
