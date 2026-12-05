use super::{reference_cases_without_a_figure, speed_at_a_glance};
use crate::measure_speed::reference_set::ReferenceCase;
use crate::release_speed::speed_ledger::speed_ledger_tests::{ledger, measurement, spread};
use crate::release_speed::speed_ledger::{
    MacosFileCache, MeasuringMachine, SpeedMeasurement, WeightsPlacement,
};

fn long_prompt_row(model_id: &str, memory_gb: Option<u64>, reply_median: f64) -> SpeedMeasurement {
    let mut row = measurement(model_id, "code_long_prompt", reply_median);
    row.maximum_mlx_memory_gb = memory_gb;
    row.figures.reply_tokens_per_second = spread(reply_median, reply_median, reply_median);
    row
}

#[test]
fn should_lay_out_models_as_rows_and_memory_limits_from_the_tightest_up() {
    let current = ledger(
        "0.2.143",
        vec![
            long_prompt_row("Model-A", None, 73.3),
            long_prompt_row("Model-A", Some(16), 40.1),
            long_prompt_row("Model-A", Some(8), 21.6),
            long_prompt_row("Model-B", None, 90.0),
            measurement("Model-A", "code_short_prompt", 99.0),
        ],
    );

    let grid_text = speed_at_a_glance(&ledger("0.2.142", Vec::new()), &current, &[]);

    let grid_lines: Vec<&str> = grid_text.lines().collect();
    assert_eq!(
        grid_lines[0],
        "| Model | 8 GB (tok/s) | 16 GB (tok/s) | No memory limit (tok/s) |"
    );
    assert_eq!(grid_lines[1], "|---|---:|---:|---:|");
    assert_eq!(
        grid_lines[2],
        "| Model-A | 22 tok/s | 40 tok/s | 73 tok/s |"
    );
    assert_eq!(
        grid_lines[3],
        "| Model-B | not measured | not measured | 90 tok/s |"
    );
    assert!(!grid_text.contains("99"), "the short-prompt task stays out");
}

#[test]
fn should_mark_only_moves_outside_the_spread_on_the_same_mac() {
    let previous = ledger(
        "0.2.142",
        vec![
            long_prompt_row("Model-A", Some(8), 20.0),
            long_prompt_row("Model-A", Some(16), 50.0),
            long_prompt_row("Model-A", None, 70.0),
        ],
    );
    let current = ledger(
        "0.2.143",
        vec![
            long_prompt_row("Model-A", Some(8), 30.0),
            long_prompt_row("Model-A", Some(16), 40.0),
            long_prompt_row("Model-A", None, 71.0),
        ],
    );

    let grid_text = speed_at_a_glance(&previous, &current, &[]);
    assert!(
        grid_text.contains("| Model-A | 30 tok/s ↑ | 40 tok/s ↓ | 71 tok/s |"),
        "{grid_text}"
    );

    let mut other_mac = current.clone();
    other_mac.machine = MeasuringMachine {
        chip: "M3".to_owned(),
        memory_bytes: 16 * 1_073_741_824,
    };
    let other_mac_text = speed_at_a_glance(&previous, &other_mac, &[]);
    assert!(
        other_mac_text.contains("| Model-A | 30 tok/s | 40 tok/s | 71 tok/s |"),
        "{other_mac_text}"
    );
}

#[test]
fn should_say_when_limited_cases_ran_with_the_file_cache_cold() {
    let mut cold_row = long_prompt_row("Model-A", Some(8), 21.6);
    cold_row.macos_file_cache = MacosFileCache::Cold;
    let cold_text = speed_at_a_glance(
        &ledger("0.2.142", Vec::new()),
        &ledger("0.2.143", vec![cold_row.clone()]),
        &[],
    );
    assert!(
        cold_text.contains("500 tokens at temperature 0.7"),
        "{cold_text}"
    );
    assert!(
        cold_text.contains("kept out of macOS's file cache"),
        "{cold_text}"
    );

    cold_row.macos_file_cache = MacosFileCache::Warm;
    let warm_text = speed_at_a_glance(
        &ledger("0.2.142", Vec::new()),
        &ledger("0.2.143", vec![cold_row]),
        &[],
    );
    assert!(!warm_text.contains("file cache"), "{warm_text}");
}

#[test]
fn should_print_nothing_when_no_long_prompt_was_measured() {
    let current = ledger(
        "0.2.143",
        vec![measurement("Model-A", "code_short_prompt", 99.0)],
    );
    assert_eq!(
        speed_at_a_glance(&ledger("0.2.142", Vec::new()), &current, &[]),
        ""
    );
}

fn reference_case(model_id: &str, maximum_mlx_memory_gb: Option<u64>) -> ReferenceCase {
    ReferenceCase {
        model_id: model_id.to_owned(),
        maximum_mlx_memory_gb,
        long_prompt_tokens: None,
        why: "a reference case".to_owned(),
    }
}

fn whole_in_memory(mut row: SpeedMeasurement) -> SpeedMeasurement {
    row.weights_placement = WeightsPlacement::InMemory;
    row
}

#[test]
fn should_say_not_reported_below_a_models_smallest_limit_and_for_the_macs_own_memory() {
    let reference_cases = [
        reference_case("Model-A", Some(8)),
        reference_case("Model-A", Some(24)),
        reference_case("Model-B", Some(24)),
    ];
    let current = ledger(
        "0.2.143",
        vec![
            long_prompt_row("Model-A", Some(8), 21.6),
            long_prompt_row("Model-A", Some(24), 40.1),
            long_prompt_row("Model-B", Some(24), 12.0),
            long_prompt_row("Model-B", None, 30.0),
        ],
    );

    let grid_text = speed_at_a_glance(&ledger("0.2.142", Vec::new()), &current, &reference_cases);

    assert!(
        grid_text.contains(
            "| Model-A | 22 tok/s | 40 tok/s | not reported |\n| Model-B | not reported | 12 tok/s | 30 tok/s |"
        ),
        "{grid_text}"
    );
    assert!(
        grid_text.contains("Not reported: the model is too slow under that limit"),
        "{grid_text}"
    );
    assert!(!grid_text.contains("not measured"), "{grid_text}");
    assert!(!grid_text.contains("Same as"), "{grid_text}");
}

#[test]
fn should_point_the_limits_above_the_one_that_held_the_whole_model_at_that_limit() {
    let reference_cases = [
        reference_case("Model-A", Some(8)),
        reference_case("Model-A", Some(16)),
        reference_case("Model-A", Some(24)),
        reference_case("Model-A", Some(32)),
        reference_case("Model-B", Some(8)),
        reference_case("Model-B", Some(16)),
        reference_case("Model-B", Some(24)),
        reference_case("Model-B", Some(32)),
    ];
    let current = ledger(
        "0.2.143",
        vec![
            long_prompt_row("Model-A", Some(8), 21.6),
            whole_in_memory(long_prompt_row("Model-A", Some(16), 40.1)),
            long_prompt_row("Model-B", Some(8), 5.0),
            long_prompt_row("Model-B", Some(16), 6.0),
            long_prompt_row("Model-B", Some(24), 7.0),
            long_prompt_row("Model-B", Some(32), 8.0),
        ],
    );

    let grid_text = speed_at_a_glance(&ledger("0.2.142", Vec::new()), &current, &reference_cases);

    assert!(
        grid_text.contains(
            "| Model-A | 22 tok/s | 40 tok/s | same as 16 GB | same as 16 GB |\n| Model-B | 5 tok/s | 6 tok/s | 7 tok/s | 8 tok/s |"
        ),
        "{grid_text}"
    );
    assert!(
        grid_text.contains("Same as N GB: the whole model is already in memory under N GB"),
        "{grid_text}"
    );
    assert!(
        reference_cases_without_a_figure(&current, &reference_cases).is_empty(),
        "nothing above the whole model is still to measure"
    );
}

#[test]
fn should_say_not_measured_for_a_case_still_to_measure_and_name_it() {
    let reference_cases = [
        reference_case("Model-A", Some(8)),
        reference_case("Model-A", Some(16)),
        reference_case("Model-B", Some(8)),
        reference_case("Model-B", Some(16)),
        reference_case("Model-C", Some(16)),
        reference_case("Model-D", Some(8)),
    ];
    let current = ledger(
        "0.2.143",
        vec![
            long_prompt_row("Model-A", Some(8), 21.6),
            whole_in_memory(long_prompt_row("Model-B", Some(16), 12.0)),
            measurement("Model-C", "code_short_prompt", 99.0),
        ],
    );

    let grid_text = speed_at_a_glance(&ledger("0.2.142", Vec::new()), &current, &reference_cases);

    assert!(
        grid_text.contains(
            "| Model-A | 22 tok/s | not measured |\n| Model-B | not measured | 12 tok/s |"
        ),
        "{grid_text}"
    );
    assert_eq!(
        reference_cases_without_a_figure(&current, &reference_cases),
        vec!["Model-A at 16 GB".to_owned(), "Model-B at 8 GB".to_owned()],
        "a limit above a streamed one and a limit below the whole model are still to measure; Model-C and Model-D have no row in the grid, so this release left them alone"
    );
}

#[test]
fn should_name_no_missing_case_when_every_listed_case_has_a_figure() {
    let reference_cases = [reference_case("Model-A", Some(8))];
    let current = ledger("0.2.143", vec![long_prompt_row("Model-A", Some(8), 21.6)]);

    assert!(reference_cases_without_a_figure(&current, &reference_cases).is_empty());
    assert!(reference_cases_without_a_figure(&current, &[]).is_empty());
}
