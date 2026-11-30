//! Whether Ornith's DFlash-2 drafter, placed beside a heavier target of the
//! same shape, still pays. The code cell runs plain and as the 3-node tree a
//! mixture-of-experts target serves, then again in the other order after a
//! rest. The story runs only when that code cell is not plainly slower and
//! the drafter keeps at least one and a half tokens a round.
//!
//! The story here is the short Romeo and Juliet excerpt (about 2,000
//! tokens). `story_cell` lengthens that excerpt to about 10,000 tokens for a
//! mixture-of-experts target, which this sitting does not spend.

use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use serial_test::serial;
use test_harness::test_run::TestRunContext;

use super::dflash2_journey_support::STORY_INSTRUCTION;
use super::dflash2_kept_per_round::{Cell, load_pair_within_active_memory};
use super::dflash2_tree_oracle::CODE_CELL;
use super::dflash2_tree_rounds::{MeasuredDecode, measure_plain_decode, measure_tree_decode};

/// Active-memory cap for this sitting. The shared 30 GiB cap holds the
/// lighter pairs; this target's weights plus the drafter and one verify
/// step do not fit in it. 40 GiB leaves several GB of a larger machine
/// outside MLX. The sitting refuses to load when the machine is no bigger
/// than the cap.
const SITTING_ACTIVE_MEMORY_LIMIT_BYTES: usize = 40 * 1024 * 1024 * 1024;
/// Below this, the drafter is not tracking the target's hidden states
/// closely enough for the story to add anything.
const STORY_KEPT_PER_ROUND_FLOOR: f64 = 1.5;
/// The dense story's word count: about 2,000 tokens with the instruction.
const SHORT_STORY_WORD_COUNT: usize = 1_480;
const REST_BETWEEN_PASSES: Duration = Duration::from_secs(30);
/// Nodes past the anchor. This is the budget a mixture-of-experts target
/// serves with (`MIXTURE_OF_EXPERTS_NODE_BUDGET`).
const MIXTURE_OF_EXPERTS_TREE_NODES: usize = 3;

struct CodePass {
    plain_tokens_per_second: f64,
    drafted_tokens_per_second: f64,
    kept_per_round: f64,
}

#[test]
#[ignore = "loads the configured target and its drafter; run through cargo measure-tiel-dflash2-transfer"]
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
        "[tiel-dflash2] resting {} s. Flipped pass ETA well under {first_pass_seconds} s, then the story only if this cell earns it.",
        REST_BETWEEN_PASSES.as_secs()
    );
    thread::sleep(REST_BETWEEN_PASSES);
    let drafted_then_plain = code_pass(&mut pair, true);
    report_code_gate(&plain_then_drafted, &drafted_then_plain);
    if !code_cell_warrants_the_story(&plain_then_drafted, &drafted_then_plain) {
        eprintln!("[tiel-dflash2] story skipped");
        return;
    }
    eprintln!("[tiel-dflash2] short story at 1.0, plain then 3-node tree");
    let story = story_pass(&mut pair);
    eprintln!(
        "[tiel-dflash2] story plain {:.1} tok/s, drafted {:.1} tok/s, {:.2} kept per round, {:.1} ms a round",
        story.plain_tokens_per_second,
        story.drafted_tokens_per_second,
        story.kept_per_round,
        story.milliseconds_per_round
    );
}

#[test]
fn should_skip_the_story_when_both_code_orders_are_slower_than_their_spread() {
    let slower = CodePass {
        plain_tokens_per_second: 40.0,
        drafted_tokens_per_second: 30.0,
        kept_per_round: 2.4,
    };
    assert!(!code_cell_warrants_the_story(&slower, &slower));
}

#[test]
fn should_skip_the_story_when_a_code_pass_keeps_under_one_and_a_half_tokens() {
    let fast_but_unkept = CodePass {
        plain_tokens_per_second: 40.0,
        drafted_tokens_per_second: 55.0,
        kept_per_round: 1.4,
    };
    assert!(!code_cell_warrants_the_story(
        &fast_but_unkept,
        &fast_but_unkept
    ));
}

#[test]
fn should_run_the_story_when_both_code_orders_are_faster_and_kept() {
    let faster = CodePass {
        plain_tokens_per_second: 40.0,
        drafted_tokens_per_second: 52.0,
        kept_per_round: 2.2,
    };
    assert!(code_cell_warrants_the_story(&faster, &faster));
}

#[test]
fn should_run_the_story_when_the_code_gains_stay_inside_the_pass_spread() {
    let first = CodePass {
        plain_tokens_per_second: 40.0,
        drafted_tokens_per_second: 39.0,
        kept_per_round: 2.0,
    };
    let second = CodePass {
        plain_tokens_per_second: 42.0,
        drafted_tokens_per_second: 43.0,
        kept_per_round: 2.1,
    };
    assert!(code_cell_warrants_the_story(&first, &second));
}

fn code_cell_warrants_the_story(first: &CodePass, second: &CodePass) -> bool {
    if first.kept_per_round < STORY_KEPT_PER_ROUND_FLOOR
        || second.kept_per_round < STORY_KEPT_PER_ROUND_FLOOR
    {
        return false;
    }
    let spread = (first.plain_tokens_per_second - second.plain_tokens_per_second)
        .abs()
        .max((first.drafted_tokens_per_second - second.drafted_tokens_per_second).abs());
    let first_gain = first.drafted_tokens_per_second - first.plain_tokens_per_second;
    let second_gain = second.drafted_tokens_per_second - second.plain_tokens_per_second;
    first_gain >= -spread || second_gain >= -spread
}

fn report_code_gate(first: &CodePass, second: &CodePass) {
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

struct StoryPass {
    plain_tokens_per_second: f64,
    drafted_tokens_per_second: f64,
    kept_per_round: f64,
    milliseconds_per_round: f64,
}

fn story_pass(pair: &mut super::dflash2_kept_per_round::JourneyPair) -> StoryPass {
    let cell = short_story_cell();
    let plain = measure_plain_decode(&pair, &cell);
    pair.target
        .enable_draft_tree_verification()
        .expect("the tree kernel declares");
    let drafted = measure_tree_decode(&pair, &cell);
    StoryPass {
        plain_tokens_per_second: plain.tokens_per_second,
        drafted_tokens_per_second: drafted.tokens_per_second,
        kept_per_round: drafted.kept_per_round,
        milliseconds_per_round: drafted.milliseconds_per_round,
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

fn short_story_cell() -> Cell {
    Cell {
        label: "story 1.0, about 2000 tokens, 3-node tree",
        prompt: short_story_prompt(),
        is_raw_completion: false,
        temperature_thousandths: 1_000,
        minimum_kept_per_round: 0.0,
        node_budget: MIXTURE_OF_EXPERTS_TREE_NODES,
        ..CODE_CELL
    }
}

fn short_story_prompt() -> &'static str {
    static PROMPT: OnceLock<String> = OnceLock::new();
    PROMPT.get_or_init(build_short_story_prompt).as_str()
}

fn build_short_story_prompt() -> String {
    let words: Vec<&str> =
        include_str!("../../../fixtures/model_metrics_10000_romeo_and_juliet_words.txt")
            .split_whitespace()
            .take(SHORT_STORY_WORD_COUNT)
            .collect();
    format!("{}\n\n{STORY_INSTRUCTION}", words.join(" "))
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
