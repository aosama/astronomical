use super::speed_at_a_glance;
use crate::release_speed::speed_ledger::speed_ledger_tests::{ledger, measurement, spread};
use crate::release_speed::speed_ledger::{MacosFileCache, MeasuringMachine, SpeedMeasurement};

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

    let grid_text = speed_at_a_glance(&ledger("0.2.142", Vec::new()), &current);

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

    let grid_text = speed_at_a_glance(&previous, &current);
    assert!(
        grid_text.contains("| Model-A | 30 tok/s ↑ | 40 tok/s ↓ | 71 tok/s |"),
        "{grid_text}"
    );

    let mut other_mac = current.clone();
    other_mac.machine = MeasuringMachine {
        chip: "M3".to_owned(),
        memory_bytes: 16 * 1_073_741_824,
    };
    let other_mac_text = speed_at_a_glance(&previous, &other_mac);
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
        speed_at_a_glance(&ledger("0.2.142", Vec::new()), &current),
        ""
    );
}
