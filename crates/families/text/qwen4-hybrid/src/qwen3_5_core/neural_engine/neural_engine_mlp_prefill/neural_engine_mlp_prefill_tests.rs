use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

use ipc_protocol::NeuralEngineChunkPlacement;

use super::{ChunkFitDecision, NeuralEngineMlpPrefill, neural_engine_tokens_for_chunk};
use crate::qwen3_5_core::neural_engine::neural_engine_chunk_comparison::{
    ChunkComparison, ChunkComparisonVerdict,
};

/// A prefill whose programs have proven worthwhile and already led with the GPU, so only
/// memory decides its next chunk.
fn prefill_for_chunk(chunk_token_count: u32) -> NeuralEngineMlpPrefill {
    let mut chunk_comparison = ChunkComparison::already_decided(
        chunk_token_count as usize,
        ChunkComparisonVerdict::Worthwhile { gain: 1.2 },
    );
    let now = Instant::now();
    chunk_comparison.choose_engines(now);
    chunk_comparison.note_finished_chunk(0, chunk_token_count as usize, Duration::ZERO, now);
    NeuralEngineMlpPrefill {
        layer_programs: RefCell::new(Vec::new()),
        chunk_token_count,
        neural_engine_token_count: 896,
        measured_program_bytes: 13,
        surface_bytes: 1,
        has_failed: Cell::new(false),
        is_paused: Cell::new(false),
        does_chunk_fit_memory: Cell::new(true),
        does_chunk_use_programs: Cell::new(true),
        chunk_comparison: RefCell::new(chunk_comparison),
        speed_record: None,
        has_reported_verdict: Cell::new(true),
    }
}

fn decide_full_chunk(
    prefill: &NeuralEngineMlpPrefill,
    projected_chunk_peak_bytes: u64,
    active_memory_ceiling_bytes: u64,
) -> ChunkFitDecision {
    prefill.decide_chunk(
        prefill.chunk_token_count as usize,
        projected_chunk_peak_bytes,
        active_memory_ceiling_bytes,
        Instant::now(),
    )
}

#[test]
fn should_compute_neural_engine_token_shares_and_gate_handled_chunk_lengths() {
    for (chunk_tokens, expected_share) in [
        (2048, Some(960)),
        (1000, Some(448)),
        (137, Some(64)),
        (136, None),
        (1, None),
        (0, None),
    ] {
        assert_eq!(neural_engine_tokens_for_chunk(chunk_tokens), expected_share);
    }
    assert!(neural_engine_tokens_for_chunk(u32::MAX).is_some());

    let prefill = prefill_for_chunk(2048);
    assert!(prefill.handles(2048));
    for non_matching_chunk in [2047, 2049, 1, -2048] {
        assert!(!prefill.handles(non_matching_chunk));
    }

    prefill.does_chunk_use_programs.set(false);
    assert!(!prefill.handles(2048));
    prefill.does_chunk_use_programs.set(true);
    assert!(prefill.handles(2048));

    prefill.decide_chunk(512, 6, 32, Instant::now());
    assert!(!prefill.does_chunk_use_programs.get());

    let failed_prefill = prefill_for_chunk(2048);
    failed_prefill.has_failed.set(true);
    assert!(!failed_prefill.handles(2048));
}

#[test]
fn should_adapt_chunk_placement_across_memory_ceilings_and_cold_program_wakeups() {
    let prefill = prefill_for_chunk(2048);
    assert_eq!(
        decide_full_chunk(&prefill, 19, 32),
        ChunkFitDecision {
            does_chunk_fit_memory: true,
            has_changed: false,
        }
    );
    assert!(prefill.handles(2048));

    assert_eq!(
        decide_full_chunk(&prefill, 20, 32),
        ChunkFitDecision {
            does_chunk_fit_memory: false,
            has_changed: true,
        }
    );
    assert!(!prefill.handles(2048));
    assert!(!decide_full_chunk(&prefill, 21, 32).has_changed);

    assert!(decide_full_chunk(&prefill, 6, 32).has_changed);
    assert!(prefill.handles(2048));

    decide_full_chunk(&prefill, 20, 32);
    assert!(decide_full_chunk(&prefill, 20, 33).does_chunk_fit_memory);

    let cold_prefill = prefill_for_chunk(2048);
    cold_prefill
        .chunk_comparison
        .replace(ChunkComparison::already_decided(
            2048,
            ChunkComparisonVerdict::Worthwhile { gain: 1.2 },
        ));
    decide_full_chunk(&cold_prefill, 6, 32);
    assert!(!cold_prefill.handles(2048));
    cold_prefill.note_finished_chunk(0, 2048, Duration::from_millis(1), Instant::now());
    decide_full_chunk(&cold_prefill, 6, 32);
    assert!(cold_prefill.handles(2048));
}

#[test]
fn should_accumulate_comparison_verdicts_only_from_chunks_that_fit_memory() {
    let chunk_duration = Duration::from_millis(100);

    let tight_prefill = prefill_for_chunk(2048);
    tight_prefill
        .chunk_comparison
        .replace(ChunkComparison::new(2048));
    for chunk_index in 0..40_usize {
        decide_full_chunk(&tight_prefill, 20, 32);
        tight_prefill.note_finished_chunk(chunk_index * 2048, 2048, chunk_duration, Instant::now());
    }
    assert_eq!(tight_prefill.chunk_comparison.borrow().verdict(), None);

    let fitting_prefill = prefill_for_chunk(2048);
    fitting_prefill
        .chunk_comparison
        .replace(ChunkComparison::new(2048));
    for chunk_index in 0..40_usize {
        // Every eighth chunk starts another prompt.
        decide_full_chunk(&fitting_prefill, 6, 32);
        fitting_prefill.note_finished_chunk(
            (chunk_index % 8) * 2048,
            2048,
            chunk_duration,
            Instant::now(),
        );
    }
    assert_eq!(
        fitting_prefill.chunk_comparison.borrow().verdict(),
        Some(ChunkComparisonVerdict::NotWorthwhile { gain: 1.0 })
    );
}

#[test]
fn should_report_warm_cold_and_comparing_chunk_placements() {
    let warm_prefill = prefill_for_chunk(2048);
    decide_full_chunk(&warm_prefill, 6, 32);
    let warm_report =
        warm_prefill.note_finished_chunk(0, 2048, Duration::from_millis(350), Instant::now());
    assert_eq!(
        warm_report.placement,
        NeuralEngineChunkPlacement::BothEngines
    );
    assert_eq!(warm_report.chunk_token_count, 2048);
    assert_eq!(warm_report.neural_engine_token_count, 896);
    assert_eq!(warm_report.elapsed_millis, 350);

    let cold_prefill = prefill_for_chunk(2048);
    cold_prefill
        .chunk_comparison
        .replace(ChunkComparison::already_decided(
            2048,
            ChunkComparisonVerdict::Worthwhile { gain: 1.2 },
        ));
    decide_full_chunk(&cold_prefill, 6, 32);
    let cold_report =
        cold_prefill.note_finished_chunk(0, 2048, Duration::from_millis(1), Instant::now());
    assert_eq!(
        cold_report.placement,
        NeuralEngineChunkPlacement::GpuWakingPrograms
    );
    assert_eq!(cold_report.neural_engine_token_count, 0);
    assert!(!cold_report.is_prompt_warm);

    let comparing_prefill = prefill_for_chunk(2048);
    comparing_prefill
        .chunk_comparison
        .replace(ChunkComparison::new(2048));
    decide_full_chunk(&comparing_prefill, 6, 32);
    comparing_prefill.note_finished_chunk(0, 2048, Duration::from_millis(1), Instant::now());
    decide_full_chunk(&comparing_prefill, 6, 32);
    let both_report =
        comparing_prefill.note_finished_chunk(2048, 2048, Duration::from_millis(1), Instant::now());
    decide_full_chunk(&comparing_prefill, 6, 32);
    let gpu_turn_report =
        comparing_prefill.note_finished_chunk(4096, 2048, Duration::from_millis(1), Instant::now());
    assert_eq!(
        both_report.placement,
        NeuralEngineChunkPlacement::BothEngines
    );
    assert_eq!(
        gpu_turn_report.placement,
        NeuralEngineChunkPlacement::GpuWhileComparing
    );
}

#[test]
fn should_report_memory_tight_short_chunk_and_program_failure_precedence() {
    let tight_prefill = prefill_for_chunk(2048);
    decide_full_chunk(&tight_prefill, 20, 32);
    let tight_report =
        tight_prefill.note_finished_chunk(0, 2048, Duration::from_millis(1), Instant::now());
    assert_eq!(
        tight_report.placement,
        NeuralEngineChunkPlacement::GpuMemoryTight
    );
    assert_eq!(tight_report.neural_engine_token_count, 0);

    let short_prefill = prefill_for_chunk(2048);
    short_prefill.decide_chunk(512, 6, 32, Instant::now());
    let short_report =
        short_prefill.note_finished_chunk(0, 512, Duration::from_millis(1), Instant::now());
    assert_eq!(
        short_report.placement,
        NeuralEngineChunkPlacement::GpuChunkNotFull
    );
    assert_eq!(short_report.chunk_token_count, 512);

    let failed_prefill = prefill_for_chunk(2048);
    decide_full_chunk(&failed_prefill, 6, 32);
    failed_prefill.has_failed.set(true);
    let failed_report =
        failed_prefill.note_finished_chunk(0, 2048, Duration::from_millis(1), Instant::now());
    assert_eq!(
        failed_report.placement,
        NeuralEngineChunkPlacement::GpuProgramFailed
    );
    assert_eq!(failed_report.neural_engine_token_count, 0);
}
