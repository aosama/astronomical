use super::release_speed_section;
use crate::release_speed::speed_ledger::speed_ledger_tests::{ledger, measurement, spread};
use crate::release_speed::speed_ledger::{DrafterInUse, SpeedMeasurement};

fn row_for<'section>(section_text: &'section str, model_id: &str) -> &'section str {
    section_text
        .lines()
        .find(|line| line.starts_with(&format!("| {model_id},")))
        .unwrap_or_else(|| panic!("a row for {model_id} in:\n{section_text}"))
}

fn measurement_with_peak(reply_median: f64, peak_gb: f64) -> SpeedMeasurement {
    const BYTES_PER_GB: f64 = 1_073_741_824.0;
    let mut measured = measurement("Model-A", "code_long_prompt", reply_median);
    measured.figures.peak_mlx_memory_bytes = Some(spread(
        peak_gb * BYTES_PER_GB,
        (peak_gb - 0.1) * BYTES_PER_GB,
        (peak_gb + 0.1) * BYTES_PER_GB,
    ));
    measured
}

#[test]
fn should_format_faster_slower_unchanged_and_cross_machine_speed_sections() {
    let base_55 = ledger(
        "0.2.134",
        vec![measurement("Model-A", "code_long_prompt", 55.0)],
    );
    let faster_65 = ledger(
        "0.2.135",
        vec![measurement("Model-A", "code_long_prompt", 65.0)],
    );
    let faster_text = release_speed_section(&base_55, &faster_65, &[]);

    assert!(faster_text.starts_with(
        "## Speed\n\n| Model | 16 GB (tok/s) |\n|---|---:|\n| Model-A | 65 tok/s ↑ |\n"
    ));
    assert!(faster_text.contains(
        "<details><summary>Every workload since 0.2.134, with prompt reading, first token and peak memory</summary>\n\n> 0.2.135 against 0.2.134, measured on a Mac with an M5 Pro and 48 GB."
    ));
    assert!(
        faster_text
            .contains("Replies of 500 tokens, code at temperature 0.7, 3 interleaved rounds")
    );
    assert!(faster_text.trim_end().ends_with("</details>"));
    assert_eq!(
        row_for(&faster_text, "Model-A"),
        "| Model-A, 16 GB limit, streamed from the SSD, writing code after a 10,000-token prompt, DFlash drafter | 2,400 (unchanged) | 4.2 s (unchanged) | 55 → 65 (+18%) | – |"
    );

    let slower_text = release_speed_section(
        &ledger(
            "0.2.134",
            vec![measurement("Model-A", "code_long_prompt", 65.0)],
        ),
        &ledger(
            "0.2.135",
            vec![measurement("Model-A", "code_long_prompt", 55.0)],
        ),
        &[],
    );
    assert!(row_for(&slower_text, "Model-A").ends_with("| 65 → 55 (-15%) | – |"));

    let within_spread_text = release_speed_section(
        &base_55,
        &ledger(
            "0.2.135",
            vec![measurement("Model-A", "code_long_prompt", 57.0)],
        ),
        &[],
    );
    assert!(row_for(&within_spread_text, "Model-A").ends_with("| 57 (unchanged) | – |"));

    let mut different_mac = faster_65;
    different_mac.machine.chip = "M4".to_owned();
    let cross_machine_text = release_speed_section(&base_55, &different_mac, &[]);
    assert!(cross_machine_text.contains(
        "The previous figures were taken on a Mac with an M5 Pro and 48 GB, so no change is stated."
    ));
    assert!(row_for(&cross_machine_text, "Model-A").ends_with("| 55 → 65 | – |"));
}

#[test]
fn should_isolate_new_retired_repackaged_and_prompt_length_shifted_workloads() {
    let swapped_text = release_speed_section(
        &ledger(
            "0.2.134",
            vec![measurement("Model-Old", "code_long_prompt", 30.0)],
        ),
        &ledger(
            "0.2.135",
            vec![measurement("Model-New", "code_long_prompt", 40.0)],
        ),
        &[],
    );
    assert!(row_for(&swapped_text, "Model-New").ends_with("| 40 (new) | – |"));
    assert!(swapped_text.contains(
        "Not measured in this release: Model-Old, 16 GB limit, writing code after a 10,000-token prompt."
    ));

    let base_40 = ledger(
        "0.2.134",
        vec![measurement("Model-A", "code_long_prompt", 40.0)],
    );
    let mut repackaged = measurement("Model-A", "code_long_prompt", 50.0);
    repackaged.model_revision = Some("revision-b".to_owned());
    let mut host_limit = measurement("Model-A", "code_long_prompt", 50.0);
    host_limit.maximum_mlx_memory_gb = None;
    let repackaged_text = release_speed_section(
        &base_40,
        &ledger("0.2.135", vec![repackaged, host_limit]),
        &[],
    );
    assert_eq!(
        repackaged_text
            .lines()
            .filter(|line| line.ends_with("(new) | – |"))
            .count(),
        2
    );
    assert!(repackaged_text.contains("Not measured in this release: Model-A, 16 GB limit"));
    assert!(
        repackaged_text.contains("Model-A, this Mac's own memory limit, streamed from the SSD")
    );

    let mut within_tenth = measurement("Model-A", "code_long_prompt", 60.0);
    within_tenth.figures.prompt_tokens = 9_108;
    let within_tenth_text =
        release_speed_section(&base_40, &ledger("0.2.135", vec![within_tenth]), &[]);
    assert!(row_for(&within_tenth_text, "Model-A").ends_with("| 40 → 60 (+50%) | – |"));

    for non_comparable_prompt_tokens in [9_107, 5_096, 499] {
        let mut shifted_prompt = measurement("Model-A", "code_long_prompt", 60.0);
        shifted_prompt.figures.prompt_tokens = non_comparable_prompt_tokens;
        let shifted_text =
            release_speed_section(&base_40, &ledger("0.2.135", vec![shifted_prompt]), &[]);
        assert!(row_for(&shifted_text, "Model-A").ends_with("| 60 (new) | – |"));
    }
}

#[test]
fn should_report_drafter_transitions_short_prompts_single_rounds_and_empty_ledgers() {
    let mut plain_before = measurement("Model-Starts", "code_long_prompt", 20.0);
    plain_before.drafter = DrafterInUse::None;
    let mut drafting_before = measurement("Model-Stops", "code_long_prompt", 20.0);
    drafting_before.drafter = DrafterInUse::Dflash2;
    let mut drafting_now = measurement("Model-Starts", "code_long_prompt", 40.0);
    drafting_now.drafter = DrafterInUse::Dflash2;
    let mut plain_now = measurement("Model-Stops", "code_long_prompt", 20.0);
    plain_now.drafter = DrafterInUse::None;

    let drafter_text = release_speed_section(
        &ledger("0.2.134", vec![plain_before, drafting_before]),
        &ledger("0.2.135", vec![drafting_now, plain_now]),
        &[],
    );
    assert!(row_for(&drafter_text, "Model-Starts").contains("prompt, now drafting with DFlash2 |"));
    assert!(row_for(&drafter_text, "Model-Stops").contains("prompt, no longer drafting |"));

    let mut short_prompt = measurement("Model-A", "code_short_prompt", 60.0);
    short_prompt.figures.prompt_tokens = 42;
    short_prompt.figures.seconds_to_first_token = spread(0.31, 0.3, 0.33);
    let short_text = release_speed_section(
        &ledger("0.2.134", vec![short_prompt.clone()]),
        &ledger("0.2.135", vec![short_prompt]),
        &[],
    );
    assert!(
        row_for(&short_text, "Model-A").contains(
            "writing code after a short prompt, DFlash drafter | – | 0.3 s (unchanged) |"
        )
    );

    let base_55 = ledger(
        "0.2.134",
        vec![measurement("Model-A", "code_long_prompt", 55.0)],
    );
    let mut single_round = measurement("Model-A", "code_long_prompt", 65.0);
    single_round.figures.round_count = 1;
    let single_round_text =
        release_speed_section(&base_55, &ledger("0.2.135", vec![single_round]), &[]);
    assert!(single_round_text.contains("code at temperature 0.7, one reply a task. A change"));
    assert!(!single_round_text.contains("median shown"));

    let empty_text = release_speed_section(&base_55, &ledger("0.2.135", Vec::new()), &[]);
    assert!(empty_text.contains("Replies of 0 tokens, code, "));
    assert!(!empty_text.contains("essay"));
}

#[test]
fn should_compare_peak_memory_in_binary_gigabytes_and_handle_newly_recorded_peaks() {
    let peak_16 = ledger("0.2.134", vec![measurement_with_peak(55.0, 16.0)]);
    let lowered_peak_text = release_speed_section(
        &peak_16,
        &ledger("0.2.135", vec![measurement_with_peak(55.0, 12.0)]),
        &[],
    );
    assert!(row_for(&lowered_peak_text, "Model-A").ends_with("| 16.0 GB → 12.0 GB (-25%) |"));

    let unchanged_peak_text = release_speed_section(
        &peak_16,
        &ledger("0.2.135", vec![measurement_with_peak(55.0, 16.05)]),
        &[],
    );
    assert!(row_for(&unchanged_peak_text, "Model-A").ends_with("GB (unchanged) |"));

    // The workload row itself existed before, so a newly added peak column must not say "(new)".
    let unmeasured_before_text = release_speed_section(
        &ledger(
            "0.2.134",
            vec![measurement("Model-A", "code_long_prompt", 55.0)],
        ),
        &ledger("0.2.135", vec![measurement_with_peak(55.0, 12.0)]),
        &[],
    );
    assert!(row_for(&unmeasured_before_text, "Model-A").ends_with("| 12.0 GB |"));
}
