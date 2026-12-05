//! Whether Ornith's DFlash-2 drafter, placed beside a heavier target of the
//! same shape, still pays when writing code at 0.7. The code cell runs plain
//! and as the 3-node tree a mixture-of-experts target serves, then again in
//! the other order after a rest, so a gain has to beat the gap between the
//! two orders before it counts.

use std::thread;
use std::time::{Duration, Instant};

use serial_test::serial;
use test_harness::test_run::TestRunContext;

use super::dflash2_draft_tree_support::CODE_CELL;
use super::dflash2_kept_per_round::{Cell, load_pair_within_active_memory};
use super::dflash2_tree_rounds::{MeasuredDecode, measure_plain_decode, measure_tree_decode};

/// Active-memory cap for this sitting. The shared 30 GiB cap holds the
/// lighter pairs; this target's weights plus the drafter and one verify
/// step do not fit in it. 40 GiB leaves several GB of a larger machine
/// outside MLX. The sitting refuses to load when the machine is no bigger
/// than the cap.
const SITTING_ACTIVE_MEMORY_LIMIT_BYTES: usize = 40 * 1024 * 1024 * 1024;
const REST_BETWEEN_PASSES: Duration = Duration::from_secs(30);
/// Nodes past the anchor. This is the budget a mixture-of-experts target
/// serves with (`MIXTURE_OF_EXPERTS_NODE_BUDGET`).
const MIXTURE_OF_EXPERTS_TREE_NODES: usize = 3;

struct CodePass {
    plain_tokens_per_second: f64,
    drafted_tokens_per_second: f64,
    kept_per_round: f64,
}

/// What the two flipped passes say about drafting this target.
#[derive(Debug, PartialEq, Eq)]
enum DraftingVerdict {
    /// Both orders drafted faster by more than the gap between the orders.
    Faster,
    /// Both orders drafted slower by more than that gap.
    Slower,
    /// The change is no bigger than the run-to-run gap.
    InsideTheSpread,
}

#[test]
#[ignore = "loads the configured target and its drafter; run through cargo measure tiel-dflash2-transfer"]
#[serial]
fn should_compare_plain_decode_with_a_three_node_draft_tree_on_the_configured_target() {
    assert!(
        TestRunContext::current()
            .configuration
            .model_directory
            .is_some(),
        "pass --configuration whose model_directory is the staged target"
    );
    assert_the_machine_can_hold_the_sitting();
    let sitting_started_at = Instant::now();
    eprintln!(
        "[tiel-dflash2] one load, then the code cell plain then drafted. A flipped pass follows on that same load after a {} s rest. ETA unknown until the first pass finishes.",
        REST_BETWEEN_PASSES.as_secs()
    );
    // One runtime per process: a second initialize does not find the
    // metallib after the first runtime has loaded this pack.
    let mut pair = load_pair_within_active_memory(SITTING_ACTIVE_MEMORY_LIMIT_BYTES);
    let plain_then_drafted = code_pass(&mut pair, false);
    let first_pass_seconds = sitting_started_at.elapsed().as_secs();
    eprintln!(
        "[tiel-dflash2] resting {} s. Flipped pass ETA well under {first_pass_seconds} s.",
        REST_BETWEEN_PASSES.as_secs()
    );
    thread::sleep(REST_BETWEEN_PASSES);
    let drafted_then_plain = code_pass(&mut pair, true);
    report_code_passes(&plain_then_drafted, &drafted_then_plain);
    eprintln!(
        "[tiel-dflash2] verdict: {:?}",
        drafting_verdict(&plain_then_drafted, &drafted_then_plain)
    );
}

#[test]
fn should_call_drafting_slower_when_both_orders_lose_more_than_their_spread() {
    let slower = code_pass_at(40.0, 30.0);
    assert_eq!(drafting_verdict(&slower, &slower), DraftingVerdict::Slower);
}

#[test]
fn should_call_drafting_faster_when_both_orders_gain_more_than_their_spread() {
    let first = code_pass_at(40.0, 52.0);
    let second = code_pass_at(41.0, 53.0);
    assert_eq!(drafting_verdict(&first, &second), DraftingVerdict::Faster);
}

#[test]
fn should_keep_a_gain_inside_the_spread_when_the_orders_disagree() {
    let first = code_pass_at(40.0, 39.0);
    let second = code_pass_at(42.0, 43.0);
    assert_eq!(
        drafting_verdict(&first, &second),
        DraftingVerdict::InsideTheSpread
    );
}

#[test]
fn should_keep_a_gain_exactly_the_size_of_the_spread_inside_it() {
    let first = code_pass_at(40.0, 42.0);
    let second = code_pass_at(42.0, 44.0);
    assert_eq!(
        drafting_verdict(&first, &second),
        DraftingVerdict::InsideTheSpread
    );
}

fn code_pass_at(plain_tokens_per_second: f64, drafted_tokens_per_second: f64) -> CodePass {
    CodePass {
        plain_tokens_per_second,
        drafted_tokens_per_second,
        kept_per_round: 2.0,
    }
}

/// The spread is the larger gap between the two orders' plain or drafted
/// figures: a change no bigger than that is the Mac, not the drafter.
fn drafting_verdict(first: &CodePass, second: &CodePass) -> DraftingVerdict {
    let spread = (first.plain_tokens_per_second - second.plain_tokens_per_second)
        .abs()
        .max((first.drafted_tokens_per_second - second.drafted_tokens_per_second).abs());
    let first_gain = first.drafted_tokens_per_second - first.plain_tokens_per_second;
    let second_gain = second.drafted_tokens_per_second - second.plain_tokens_per_second;
    if first_gain > spread && second_gain > spread {
        DraftingVerdict::Faster
    } else if first_gain < -spread && second_gain < -spread {
        DraftingVerdict::Slower
    } else {
        DraftingVerdict::InsideTheSpread
    }
}

fn report_code_passes(first: &CodePass, second: &CodePass) {
    eprintln!(
        "[tiel-dflash2] code plain-then-drafted: plain {:.1} tok/s, drafted {:.1} tok/s, {:.2} kept",
        first.plain_tokens_per_second, first.drafted_tokens_per_second, first.kept_per_round
    );
    eprintln!(
        "[tiel-dflash2] code drafted-then-plain: plain {:.1} tok/s, drafted {:.1} tok/s, {:.2} kept",
        second.plain_tokens_per_second, second.drafted_tokens_per_second, second.kept_per_round
    );
}

fn code_pass(pair: &mut super::dflash2_kept_per_round::JourneyPair, tree_first: bool) -> CodePass {
    let cell = three_node_code_cell();
    let (plain, drafted) = if tree_first {
        pair.target
            .enable_draft_tree_verification()
            .expect("the tree kernel declares");
        let drafted = measure_tree_decode(&pair, &cell);
        print_pace("code drafted", &drafted);
        let plain = measure_plain_decode(&pair, &cell);
        print_pace("code plain", &plain);
        (plain, drafted)
    } else {
        let plain = measure_plain_decode(&pair, &cell);
        print_pace("code plain", &plain);
        pair.target
            .enable_draft_tree_verification()
            .expect("the tree kernel declares");
        let drafted = measure_tree_decode(&pair, &cell);
        print_pace("code drafted", &drafted);
        (plain, drafted)
    };
    CodePass {
        plain_tokens_per_second: plain.tokens_per_second,
        drafted_tokens_per_second: drafted.tokens_per_second,
        kept_per_round: drafted.kept_per_round,
    }
}

fn print_pace(label: &str, pace: &MeasuredDecode) {
    eprintln!(
        "[tiel-dflash2] {label}: {:.1} tok/s, {:.2} kept per round, {:.1} ms a round",
        pace.tokens_per_second, pace.kept_per_round, pace.milliseconds_per_round
    );
}

fn three_node_code_cell() -> Cell {
    Cell {
        label: "code completion 0.7, 3-node tree",
        node_budget: MIXTURE_OF_EXPERTS_TREE_NODES,
        ..CODE_CELL
    }
}

fn assert_the_machine_can_hold_the_sitting() {
    let machine_memory_bytes = machine_memory_bytes();
    assert!(
        machine_memory_bytes > SITTING_ACTIVE_MEMORY_LIMIT_BYTES,
        "this sitting's {SITTING_ACTIVE_MEMORY_LIMIT_BYTES} byte cap needs a larger machine than {machine_memory_bytes} bytes"
    );
}

fn machine_memory_bytes() -> usize {
    let memsize = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .expect("sysctl hw.memsize runs");
    assert!(memsize.status.success(), "sysctl hw.memsize failed");
    let text = String::from_utf8(memsize.stdout).expect("hw.memsize is text");
    text.trim().parse().expect("hw.memsize is a byte count")
}
