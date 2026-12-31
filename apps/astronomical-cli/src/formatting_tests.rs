use ipc_protocol::{
    DraftModelGeneration, DraftModelLocation, DraftModelStatus, DraftingSkipReason,
    NeuralEnginePrefillStatus, RequestDraftingStatistics,
};

use super::{render_draft_model, render_neural_engine_prefill, render_reply_drafting};

fn preparing(
    completed_program_count: u32,
    estimated_remaining_ms: Option<u64>,
) -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::Preparing {
        completed_program_count,
        total_program_count: 56,
        elapsed_ms: 1_000,
        estimated_remaining_ms,
        is_waiting_to_measure: false,
    }
}

#[test]
fn should_render_neural_engine_prefill_off_and_preparation_estimates() {
    assert_eq!(
        render_neural_engine_prefill(&NeuralEnginePrefillStatus::Off),
        None
    );

    for (prefill_status, expected_line) in [
        (
            preparing(0, None),
            "preparing, 0/56 programs; prefill on the GPU until ready",
        ),
        (
            preparing(55, Some(100)),
            "preparing, 55/56 programs; prefill on the GPU until ready (about 1 s left)",
        ),
        (
            preparing(8, Some(160_000)),
            "preparing, 8/56 programs; prefill on the GPU until ready (about 2 min 40 s left)",
        ),
        (
            preparing(56, Some(0)),
            "preparing, 56/56 programs; prefill on the GPU until ready",
        ),
        (
            NeuralEnginePrefillStatus::Preparing {
                completed_program_count: 56,
                total_program_count: 56,
                elapsed_ms: 1_000,
                estimated_remaining_ms: None,
                is_waiting_to_measure: true,
            },
            "56 programs built, measuring their memory at the next pause in requests; prefill on the GPU until then",
        ),
    ] {
        assert_eq!(
            render_neural_engine_prefill(&prefill_status).as_deref(),
            Some(expected_line)
        );
    }
}

fn thermal_offload_status(
    offloaded_tokens_count: u64,
    total_ane_predict_ms: u64,
) -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::ThermalOffload {
        slice_name: "mixer_out".to_owned(),
        layer_count: 40,
        loaded_layer_count: 40,
        tile_token_count: 512,
        weight_encoding: "pre_scaled_w8a8".to_owned(),
        prefill_flops_share_percent: 12,
        weight_payload_bytes: 335_544_320,
        offloaded_tokens_count,
        total_ane_predict_ms,
    }
}

fn concurrent_overlap_status(
    offloaded_tokens_count: u64,
    total_ane_predict_ms: u64,
) -> NeuralEnginePrefillStatus {
    NeuralEnginePrefillStatus::ConcurrentOverlap {
        slice_name: "shared_expert".to_owned(),
        layer_count: 40,
        loaded_layer_count: 40,
        tile_token_count: 512,
        weight_encoding: "fp16".to_owned(),
        prefill_flops_share_percent: 4,
        weight_payload_bytes: 251_658_240,
        offloaded_tokens_count,
        total_ane_predict_ms,
    }
}

#[test]
fn should_render_active_and_unavailable_neural_engine_prefill_states() {
    for (prefill_status, expected_line) in [
        (
            NeuralEnginePrefillStatus::Active {
                layer_program_count: 32,
                neural_engine_tokens_per_chunk: 960,
                chunk_token_count: 2_048,
                measured_memory_bytes: 1,
                measured_speed_percent: None,
            },
            "engaged, 32 layer programs; comparing with the GPU alone during long prompts",
        ),
        (
            NeuralEnginePrefillStatus::Active {
                layer_program_count: 32,
                neural_engine_tokens_per_chunk: 960,
                chunk_token_count: 2_048,
                measured_memory_bytes: 1,
                measured_speed_percent: Some(118),
            },
            "engaged, 32 layer programs, measured 1.18x the GPU alone",
        ),
        (
            thermal_offload_status(0, 0),
            "thermal offload, 40 layers (12% prompt math, 0.31 GB at 512-token tiles); ready for prompts of 512+ tokens",
        ),
        (
            thermal_offload_status(4_608, 158),
            "thermal offload, 40 layers (12% prompt math, 0.31 GB at 512-token tiles); 4608 tokens on Neural Engine (158 ms)",
        ),
        (
            concurrent_overlap_status(0, 0),
            "concurrent overlap, 40 layers (4% prompt math, 0.23 GB at 512-token tiles); ready for prompts of 512+ tokens",
        ),
        (
            concurrent_overlap_status(8_192, 165),
            "concurrent overlap, 40 layers (4% prompt math, 0.23 GB at 512-token tiles); 8192 tokens on Neural Engine (165 ms)",
        ),
        (
            NeuralEnginePrefillStatus::Unavailable {
                reason: "the chunk is too small".to_owned(),
            },
            "unavailable, prefill stays on the GPU: the chunk is too small",
        ),
    ] {
        assert_eq!(
            render_neural_engine_prefill(&prefill_status).as_deref(),
            Some(expected_line)
        );
    }
}

#[test]
fn should_format_ordinal_places_including_zero_teens_and_hundreds() {
    let spoken_places: Vec<String> = [0, 1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 101, 111]
        .into_iter()
        .map(super::ordinal_place)
        .collect();

    assert_eq!(
        spoken_places,
        [
            "0th", "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd",
            "101st", "111th"
        ]
    );
}

#[test]
fn should_render_draft_model_status_and_last_reply_drafting_statistics() {
    assert_eq!(render_draft_model(&DraftModelStatus::None), "none");
    assert_eq!(
        render_draft_model(&DraftModelStatus::Drafting {
            generation: DraftModelGeneration::Dflash,
            location: DraftModelLocation::Bundled,
            tree_node_budget: 3,
        }),
        "drafting with DFlash, the model's own drafter; up to 3 guessed words checked per step"
    );
    assert_eq!(
        render_draft_model(&DraftModelStatus::Unavailable {
            reason: "this Mac's GPU cannot run the kernels drafting needs".to_owned(),
        }),
        "not in use: this Mac's GPU cannot run the kernels drafting needs"
    );

    assert_eq!(
        render_reply_drafting(&RequestDraftingStatistics {
            round_count: 200,
            drafted_token_count: 600,
            accepted_token_count: 300,
            skip_reason: None,
        }),
        "last reply kept 300 of 600 guessed words (50%) over 200 steps"
    );
    assert_eq!(
        render_reply_drafting(&RequestDraftingStatistics::skipped(
            DraftingSkipReason::NoPromptTaps
        )),
        "last reply did not draft: no prompt hidden states were available for the draft model"
    );
    assert_eq!(
        render_reply_drafting(&RequestDraftingStatistics {
            round_count: 16,
            drafted_token_count: 48,
            accepted_token_count: 18,
            skip_reason: Some(DraftingSkipReason::PayoffStop),
        }),
        "last reply kept 18 of 48 guessed words (37%) over 16 steps (paused: draft rounds fell below break-even and switched to plain decoding)"
    );
    assert!(
        render_reply_drafting(&RequestDraftingStatistics {
            round_count: 1,
            drafted_token_count: 0,
            accepted_token_count: 0,
            skip_reason: None,
        })
        .contains("(0%)")
    );
}
