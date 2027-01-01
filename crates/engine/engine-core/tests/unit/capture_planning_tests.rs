//! Unit coverage for the shared capture-planning units: boundary window
//! derivation, causal-input selection, publication workspace decision, and
//! allocator-clearing accounting — positive, boundary, and negative cases.

use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;
use engine_core::astro_ssd_prompt_cache::capture_planning::{
    BlockCausalInputSelection, CaptureBoundaryRejection, CaptureCausalInputRejection,
    PUBLICATION_COMFORT_HEADROOM_BYTES, allocator_bytes_cleared, capture_block_window,
    publication_workspace_decision, select_block_causal_input,
};

#[test]
fn should_derive_capture_block_windows_and_reject_overflowing_misaligned_or_underflowing_boundaries()
 {
    let interior_window =
        capture_block_window(128, 64, 64, 200).expect("aligned interior boundary captures");
    assert_eq!(
        (
            interior_window.block_start,
            interior_window.block_end,
            interior_window.block_index
        ),
        (128, 192, 2)
    );

    let span_end_window =
        capture_block_window(0, 128, 64, 128).expect("exact span-end boundary captures");
    assert_eq!(
        (
            span_end_window.block_start,
            span_end_window.block_end,
            span_end_window.block_index
        ),
        (64, 128, 1)
    );

    let overflow_rejection = capture_block_window(usize::MAX, 1, 64, usize::MAX)
        .expect_err("overflowing boundary must fail");
    assert_eq!(
        overflow_rejection,
        CaptureBoundaryRejection::PositionOverflowed
    );
    assert_eq!(
        overflow_rejection.description(),
        "astro-ssd-prompt-cache boundary position overflowed"
    );

    for (prefill_start, local_offset, successful_end) in [(100, 63, 200), (100, 128, 150)] {
        let invalid_rejection =
            capture_block_window(prefill_start, local_offset, 64, successful_end)
                .expect_err("misaligned or out-of-span boundary must fail");
        assert_eq!(invalid_rejection, CaptureBoundaryRejection::PositionInvalid);
        assert_eq!(
            invalid_rejection.description(),
            "astro-ssd-prompt-cache boundary position is invalid"
        );
    }

    let underflow_rejection =
        capture_block_window(0, 0, 64, 0).expect_err("zero-position window must fail");
    assert_eq!(
        underflow_rejection,
        CaptureBoundaryRejection::BlockStartUnderflowed
    );
    assert_eq!(
        underflow_rejection.description(),
        "astro-ssd-prompt-cache block start underflowed"
    );
}

#[test]
fn should_select_planned_or_empty_causal_inputs_and_reject_uncovered_blocks() {
    assert_eq!(
        select_block_causal_input(&[], 0).expect("empty plan uses empty input"),
        BlockCausalInputSelection::Empty
    );

    let planned_inputs = [
        AstroSsdPromptCacheBlockCausalInput::empty(),
        AstroSsdPromptCacheBlockCausalInput::empty(),
    ];
    assert_eq!(
        select_block_causal_input(&planned_inputs, 1).expect("covered block resolves"),
        BlockCausalInputSelection::FromPlan(&planned_inputs[1])
    );

    let uncovered_rejection = select_block_causal_input(&planned_inputs[..1], 5)
        .expect_err("partial plan must reject uncovered block");
    assert_eq!(
        uncovered_rejection,
        CaptureCausalInputRejection::PlanDoesNotCoverBlock
    );
    assert_eq!(
        uncovered_rejection.description(),
        "astro-ssd-prompt-cache causal input plan does not cover captured block"
    );
}

#[test]
fn should_decide_publication_workspace_cleanup_and_count_cleared_allocator_bytes() {
    let ceiling_bytes = 20 * 1024 * 1024 * 1024;
    assert!(!publication_workspace_decision(
        Some(ceiling_bytes - PUBLICATION_COMFORT_HEADROOM_BYTES - 1),
        Some(ceiling_bytes),
    ));
    assert!(!publication_workspace_decision(
        Some(ceiling_bytes - PUBLICATION_COMFORT_HEADROOM_BYTES),
        Some(ceiling_bytes),
    ));
    assert!(publication_workspace_decision(
        Some(ceiling_bytes - PUBLICATION_COMFORT_HEADROOM_BYTES + 1),
        Some(ceiling_bytes),
    ));

    for (snapshot_bytes, limit_bytes) in
        [(None, Some(ceiling_bytes)), (Some(0), None), (None, None)]
    {
        assert!(publication_workspace_decision(snapshot_bytes, limit_bytes));
    }

    assert_eq!(
        allocator_bytes_cleared(Some(512 * 1024 * 1024), Some(64 * 1024 * 1024)),
        448 * 1024 * 1024
    );
    assert_eq!(allocator_bytes_cleared(None, Some(512)), 0);
    assert_eq!(allocator_bytes_cleared(Some(64), None), 64);
    assert_eq!(allocator_bytes_cleared(None, None), 0);
}
