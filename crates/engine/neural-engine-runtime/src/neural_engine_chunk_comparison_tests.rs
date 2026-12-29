use std::time::{Duration, Instant};

use super::{ChunkComparison, ChunkComparisonVerdict, ChunkEngines};

const CHUNK_TOKENS: usize = 2_048;

/// Real chunk milliseconds from the `neural_engine_chunk_comparison` journey, one prompt
/// per row, each starting on the GPU as a cold prompt does.
const SMALLEST_MODEL_PROMPTS: [[u64; 12]; 4] = [
    [154, 202, 173, 217, 200, 266, 229, 297, 257, 319, 281, 319],
    [140, 175, 169, 202, 198, 233, 228, 262, 254, 293, 285, 321],
    [143, 177, 169, 201, 196, 230, 226, 260, 257, 296, 286, 327],
    [164, 313, 167, 209, 199, 235, 226, 261, 258, 300, 284, 316],
];
const TWO_BILLION_MODEL_PROMPTS: [[u64; 12]; 4] = [
    [329, 377, 330, 369, 358, 408, 388, 437, 413, 462, 442, 455],
    [306, 311, 334, 337, 356, 372, 385, 372, 413, 404, 441, 423],
    [301, 286, 332, 319, 365, 346, 383, 368, 410, 401, 438, 422],
    [331, 482, 329, 368, 354, 403, 383, 404, 407, 398, 437, 419],
];
const NINE_BILLION_MODEL_PROMPTS: [[u64; 12]; 4] = [
    [
        1497, 1279, 1486, 1224, 1553, 1573, 1616, 1392, 1694, 1503, 1811, 1760,
    ],
    [
        1516, 1314, 1604, 1377, 1675, 1467, 1758, 1512, 1848, 1624, 1918, 1692,
    ],
    [
        1550, 1315, 1613, 1429, 1677, 1433, 1749, 1495, 1842, 1592, 1888, 1732,
    ],
    [
        1432, 1486, 1515, 1356, 1554, 1442, 1636, 1487, 1729, 1559, 1808, 1603,
    ],
];

/// Runs prompts through the comparison as serving does, a minute apart so each is cold,
/// and returns the verdict once one exists.
fn verdict_after(
    prompts: &[[u64; 12]],
    chunks_per_prompt: usize,
) -> Option<ChunkComparisonVerdict> {
    let mut comparison = ChunkComparison::new(CHUNK_TOKENS);
    let mut now = Instant::now();
    for chunk_millis in prompts {
        now += Duration::from_secs(60);
        for (chunk_index, milliseconds) in chunk_millis.iter().take(chunks_per_prompt).enumerate() {
            comparison.choose_engines(now);
            now += Duration::from_millis(*milliseconds);
            comparison.note_finished_chunk(
                chunk_index * CHUNK_TOKENS,
                CHUNK_TOKENS,
                Duration::from_millis(*milliseconds),
                now,
            );
        }
    }
    comparison.verdict()
}

#[test]
fn should_decide_worthwhile_or_not_from_real_prompt_timings_and_gain_boundaries() {
    let slow_verdict = verdict_after(&SMALLEST_MODEL_PROMPTS, 12).expect("enough chunks ran");
    assert!(matches!(
        slow_verdict,
        ChunkComparisonVerdict::NotWorthwhile { .. }
    ));
    assert!((0.85..0.95).contains(&slow_verdict.gain()));

    let ten_k_prompts = [SMALLEST_MODEL_PROMPTS, SMALLEST_MODEL_PROMPTS].concat();
    assert!(matches!(
        verdict_after(&ten_k_prompts, 4),
        Some(ChunkComparisonVerdict::NotWorthwhile { .. })
    ));

    let fast_verdict = verdict_after(&NINE_BILLION_MODEL_PROMPTS, 12).expect("enough chunks ran");
    assert!(matches!(
        fast_verdict,
        ChunkComparisonVerdict::Worthwhile { .. }
    ));
    assert!(fast_verdict.gain() > 1.1);

    let warm_two_b = [
        TWO_BILLION_MODEL_PROMPTS[1],
        TWO_BILLION_MODEL_PROMPTS[2],
        TWO_BILLION_MODEL_PROMPTS[1],
        TWO_BILLION_MODEL_PROMPTS[2],
    ];
    assert!(matches!(
        verdict_after(&warm_two_b, 12),
        Some(ChunkComparisonVerdict::Worthwhile { .. })
    ));
    // Cold starts consume a marginal gain, so cold-only traffic turns the programs off.
    let cold_two_b = verdict_after(&TWO_BILLION_MODEL_PROMPTS, 12).expect("enough chunks ran");
    assert!(matches!(
        cold_two_b,
        ChunkComparisonVerdict::NotWorthwhile { .. }
    ));
    assert!((0.95..1.02).contains(&cold_two_b.gain()));

    assert!(matches!(
        ChunkComparisonVerdict::from_gain(1.02),
        ChunkComparisonVerdict::Worthwhile { .. }
    ));
    for sub_threshold_gain in [1.019, 0.98] {
        assert!(matches!(
            ChunkComparisonVerdict::from_gain(sub_threshold_gain),
            ChunkComparisonVerdict::NotWorthwhile { .. }
        ));
    }
    assert_eq!(
        ChunkComparisonVerdict::Worthwhile { gain: 1.0649 }.speed_percent(),
        106
    );
    assert_eq!(
        ChunkComparisonVerdict::NotWorthwhile { gain: 0.905 }.speed_percent(),
        91
    );
    let refusal_reason = super::not_worthwhile_reason(1.015);
    assert!(refusal_reason.contains("short of the 1.02"));
}

#[test]
fn should_withhold_verdict_when_sample_count_or_timings_are_insufficient() {
    assert_eq!(verdict_after(&SMALLEST_MODEL_PROMPTS[..1], 12), None);
    assert_eq!(verdict_after(&SMALLEST_MODEL_PROMPTS, 2), None);

    let mut zero_timing_comparison = ChunkComparison::new(CHUNK_TOKENS);
    let now = Instant::now();
    for chunk_index in 0..40 {
        zero_timing_comparison.choose_engines(now);
        zero_timing_comparison.note_finished_chunk(
            chunk_index * CHUNK_TOKENS,
            CHUNK_TOKENS,
            Duration::ZERO,
            now,
        );
    }
    assert_eq!(zero_timing_comparison.verdict(), None);

    // One continuous prompt interrupted by 512-token tails still counts as a single prompt.
    let mut single_broken_prompt = ChunkComparison::new(CHUNK_TOKENS);
    let chunk_time = Duration::from_millis(100);
    let mut start_token = 0;
    for _ in 0..40 {
        for _ in 0..3 {
            single_broken_prompt.choose_engines(now);
            single_broken_prompt.note_finished_chunk(start_token, CHUNK_TOKENS, chunk_time, now);
            start_token += CHUNK_TOKENS;
        }
        single_broken_prompt.note_finished_chunk(start_token, 512, chunk_time, now);
        start_token += 512;
    }
    assert_eq!(single_broken_prompt.verdict(), None);
}

#[test]
fn should_refuse_comparisons_across_short_chunks_gaps_or_uncomparable_spans() {
    let chunk_time = Duration::from_millis(100);

    let mut short_chunk_comparison = ChunkComparison::new(CHUNK_TOKENS);
    let mut gapped_comparison = ChunkComparison::new(CHUNK_TOKENS);
    let mut uncomparable_comparison = ChunkComparison::new(CHUNK_TOKENS);
    let mut now = Instant::now();

    for chunk_index in 0..40 {
        short_chunk_comparison.choose_engines(now);
        gapped_comparison.choose_engines(now);
        uncomparable_comparison.choose_engines(now);
        now += chunk_time;

        let contiguous_offset = chunk_index * CHUNK_TOKENS;
        short_chunk_comparison.note_finished_chunk(
            contiguous_offset,
            CHUNK_TOKENS,
            chunk_time,
            now,
        );
        short_chunk_comparison.note_finished_chunk(0, 512, chunk_time, now);

        gapped_comparison.note_finished_chunk(
            chunk_index * 2 * CHUNK_TOKENS,
            CHUNK_TOKENS,
            chunk_time,
            now,
        );

        uncomparable_comparison.note_finished_chunk(
            contiguous_offset,
            CHUNK_TOKENS,
            chunk_time,
            now,
        );
        uncomparable_comparison.note_uncomparable_chunk(contiguous_offset, CHUNK_TOKENS);
    }

    assert_eq!(short_chunk_comparison.verdict(), None);
    assert_eq!(gapped_comparison.verdict(), None);
    assert_eq!(uncomparable_comparison.verdict(), None);
}

#[test]
fn should_route_cold_leads_to_gpu_alone_then_both_engines_and_keep_rejected_models_on_gpu() {
    let mut worthwhile = ChunkComparison::already_decided(
        CHUNK_TOKENS,
        ChunkComparisonVerdict::Worthwhile { gain: 1.2 },
    );
    let mut now = Instant::now();
    assert_eq!(worthwhile.choose_engines(now), ChunkEngines::GpuAlone);
    now += Duration::from_secs(1);
    worthwhile.note_finished_chunk(0, CHUNK_TOKENS, Duration::from_secs(1), now);
    assert_eq!(worthwhile.choose_engines(now), ChunkEngines::Both);
    now += Duration::from_secs(1);
    worthwhile.note_finished_chunk(CHUNK_TOKENS, CHUNK_TOKENS, Duration::from_secs(1), now);
    now += Duration::from_secs(9);
    assert_eq!(worthwhile.choose_engines(now), ChunkEngines::Both);
    now += Duration::from_secs(1);
    worthwhile.note_finished_chunk(0, CHUNK_TOKENS, Duration::from_secs(1), now);
    now += Duration::from_secs(10);
    assert_eq!(worthwhile.choose_engines(now), ChunkEngines::GpuAlone);

    let mut rejected = ChunkComparison::already_decided(
        CHUNK_TOKENS,
        ChunkComparisonVerdict::NotWorthwhile { gain: 0.9 },
    );
    assert_eq!(rejected.choose_engines(now), ChunkEngines::GpuAlone);
    assert_eq!(rejected.choose_engines(now), ChunkEngines::GpuAlone);

    // Chunks slower than the 10s cold limit must still advance to Both and reach a verdict.
    let mut slow_comparison = ChunkComparison::new(CHUNK_TOKENS);
    let slow_chunk = Duration::from_secs(12);
    for _ in 0..6 {
        now += Duration::from_secs(60);
        for chunk_index in 0..12 {
            let chosen = slow_comparison.choose_engines(now);
            if chunk_index == 1 && slow_comparison.verdict().is_none() {
                assert_eq!(chosen, ChunkEngines::Both);
            }
            now += slow_chunk;
            slow_comparison.note_finished_chunk(
                chunk_index * CHUNK_TOKENS,
                CHUNK_TOKENS,
                slow_chunk,
                now,
            );
        }
    }
    assert!(slow_comparison.verdict().is_some());
}

#[test]
fn should_track_cold_and_warm_prompt_transitions_across_uncomparable_chunks_and_idle_spells() {
    let mut comparison = ChunkComparison::already_decided(
        CHUNK_TOKENS,
        ChunkComparisonVerdict::Worthwhile { gain: 1.2 },
    );
    let mut now = Instant::now();
    let chunk_time = Duration::from_millis(100);

    comparison.choose_engines(now);
    assert!(comparison.did_lead_this_chunk());
    comparison.note_finished_chunk(0, CHUNK_TOKENS, chunk_time, now);
    assert!(!comparison.is_prompt_warm());

    comparison.note_uncomparable_chunk(CHUNK_TOKENS, CHUNK_TOKENS);
    now += chunk_time;
    comparison.choose_engines(now);
    assert!(!comparison.did_lead_this_chunk());
    comparison.note_finished_chunk(2 * CHUNK_TOKENS, CHUNK_TOKENS, chunk_time, now);
    assert!(!comparison.is_prompt_warm());
    comparison.note_finished_chunk(3 * CHUNK_TOKENS, 512, chunk_time, now);

    now += Duration::from_secs(1);
    comparison.choose_engines(now);
    comparison.note_finished_chunk(0, CHUNK_TOKENS, chunk_time, now);
    assert!(comparison.is_prompt_warm());

    now += Duration::from_secs(30);
    comparison.choose_engines(now);
    assert!(comparison.did_lead_this_chunk());
    assert!(!comparison.is_prompt_warm());
}
