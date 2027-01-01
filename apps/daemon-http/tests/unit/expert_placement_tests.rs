//! Sentence contract for the shared expert placement copy.

use ipc_protocol::{ExpertLayerSeatingCounts, ExpertMemoryMode};

use daemon_http::rest::control::expert_placement::{
    ExpertPlacementCopy, MAXIMUM_STOCK_LABEL_CHARACTERS, expert_placement, expert_residency_json,
};
use daemon_http::{ExpertResidencySnapshot, WorkerActivity};

const APPLE_GIGABYTE_BYTES: u64 = 1_073_741_824;

fn measured_residency(
    total_layer_count: u32,
    resident_expert_payload_bytes: u64,
    complete_expert_payload_byte_count: u64,
) -> ExpertResidencySnapshot {
    ExpertResidencySnapshot {
        dense_layers: None,
        total_layer_count,
        resident_expert_count: 0,
        resident_expert_payload_bytes,
        complete_expert_payload_byte_count,
        expert_capacity: 256,
        layer_seating: ExpertLayerSeatingCounts::default(),
    }
}

fn dense_model_residency() -> ExpertResidencySnapshot {
    ExpertResidencySnapshot {
        dense_layers: None,
        expert_capacity: 0,
        ..measured_residency(0, 0, 0)
    }
}

fn streaming_dense_residency(
    kept_layer_count: u32,
    streamed_layer_payload_bytes: u64,
) -> ExpertResidencySnapshot {
    ExpertResidencySnapshot {
        dense_layers: Some(ipc_protocol::WorkerDenseLayerResidency {
            decoder_layer_count: 32,
            kept_layer_count,
            streamed_layer_payload_bytes,
        }),
        ..dense_model_residency()
    }
}

fn dense_placement(residency: ExpertResidencySnapshot) -> ExpertPlacementCopy {
    expert_placement(
        Some("Ornith-1.5-9B-MLX-6bit-vision"),
        WorkerActivity::Idle,
        Some(ExpertMemoryMode::Resident),
        Some(residency),
    )
}

fn stock_label(
    ready_model_id: Option<&str>,
    expert_memory_mode: Option<ExpertMemoryMode>,
    expert_residency: Option<ExpertResidencySnapshot>,
) -> String {
    expert_placement(
        ready_model_id,
        WorkerActivity::Idle,
        expert_memory_mode,
        expert_residency,
    )
    .stock_sentence
}

#[test]
fn should_report_no_model_loaded_for_absent_or_blank_model_even_with_stale_residency() {
    let full_residency = measured_residency(40, APPLE_GIGABYTE_BYTES, APPLE_GIGABYTE_BYTES);
    let unloaded_cases = [
        (
            None,
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Hybrid),
            Some(full_residency),
        ),
        (
            Some(""),
            WorkerActivity::Generating,
            Some(ExpertMemoryMode::Paged),
            None,
        ),
        (
            None,
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Resident),
            Some(dense_model_residency()),
        ),
        (
            None,
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Resident),
            Some(streaming_dense_residency(7, 4_437_000_000)),
        ),
    ];

    for (model_id, activity, memory_mode, residency) in unloaded_cases {
        let placement = expert_placement(model_id, activity, memory_mode, residency);
        assert_eq!(placement.stock_sentence, "No model loaded");
        assert_eq!(placement.reply_sentence, "");
    }
}

#[test]
fn should_format_sparse_and_non_sparse_stock_sentences_across_residency_states() {
    let zero_layer_resident = measured_residency(0, APPLE_GIGABYTE_BYTES, APPLE_GIGABYTE_BYTES);
    let all_resident = measured_residency(40, 2 * APPLE_GIGABYTE_BYTES, 2 * APPLE_GIGABYTE_BYTES);
    let partial_resident = measured_residency(40, APPLE_GIGABYTE_BYTES, 3 * APPLE_GIGABYTE_BYTES);
    let stock_cases = [
        (
            Some("Ornith"),
            Some(ExpertMemoryMode::Hybrid),
            None,
            "Size not measured",
        ),
        (
            Some("Ornith"),
            Some(ExpertMemoryMode::Paged),
            Some(measured_residency(40, 0, 0)),
            "Size not measured",
        ),
        (Some("fictional/flux-model"), None, None, "All in RAM"),
        (
            Some("dense"),
            Some(ExpertMemoryMode::Resident),
            Some(measured_residency(0, 0, 0)),
            "All in RAM",
        ),
        (
            Some("Ornith"),
            Some(ExpertMemoryMode::Resident),
            Some(zero_layer_resident),
            "All in RAM",
        ),
        (
            Some("Ornith"),
            Some(ExpertMemoryMode::Hybrid),
            Some(all_resident),
            "40 layers in RAM",
        ),
        (
            Some("Ornith"),
            Some(ExpertMemoryMode::Paged),
            Some(measured_residency(40, 0, 4 * APPLE_GIGABYTE_BYTES)),
            "All on SSD",
        ),
        (
            Some("Ornith"),
            Some(ExpertMemoryMode::Hybrid),
            Some(partial_resident),
            "2.00 GB on SSD",
        ),
    ];

    for (model_id, memory_mode, residency, expected_stock) in stock_cases {
        assert_eq!(
            stock_label(model_id, memory_mode, residency),
            expected_stock
        );
    }
}

#[test]
fn should_format_active_sparse_reply_sentences_while_reply_runs() {
    let full_residency = measured_residency(40, APPLE_GIGABYTE_BYTES, APPLE_GIGABYTE_BYTES);
    let two_gb_residency =
        measured_residency(40, 2 * APPLE_GIGABYTE_BYTES, 2 * APPLE_GIGABYTE_BYTES);
    let active_reply_cases = [
        (
            WorkerActivity::Generating,
            Some(ExpertMemoryMode::Hybrid),
            Some(two_gb_residency),
            "This reply has read experts from the SSD.",
        ),
        (
            WorkerActivity::PromptProcessing,
            Some(ExpertMemoryMode::Resident),
            Some(full_residency),
            "This reply is reading experts from RAM.",
        ),
        (
            WorkerActivity::GenerationPreparation,
            Some(ExpertMemoryMode::Resident),
            None,
            "This reply is reading experts from RAM.",
        ),
        (
            WorkerActivity::Generating,
            Some(ExpertMemoryMode::Paged),
            None,
            "This reply is streaming experts from the SSD.",
        ),
        (WorkerActivity::Generating, None, None, ""),
    ];

    for (activity, memory_mode, residency, expected_reply) in active_reply_cases {
        let placement = expert_placement(Some("Ornith"), activity, memory_mode, residency);
        assert_eq!(placement.reply_sentence, expected_reply);
    }
}

#[test]
fn should_format_idle_and_non_chat_sparse_reply_sentences() {
    let full_residency = measured_residency(40, APPLE_GIGABYTE_BYTES, APPLE_GIGABYTE_BYTES);
    let sparse_without_named_capacity = ExpertResidencySnapshot {
        expert_capacity: 0,
        ..measured_residency(40, 0, 2 * APPLE_GIGABYTE_BYTES)
    };
    let idle_reply_cases = [
        (
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Hybrid),
            Some(full_residency),
            "The last reply read experts from the SSD.",
        ),
        (
            WorkerActivity::ImageGeneration,
            Some(ExpertMemoryMode::Hybrid),
            None,
            "The last reply read experts from the SSD.",
        ),
        (
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Paged),
            None,
            "Experts stream from the SSD when a reply needs them.",
        ),
        (
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Resident),
            Some(full_residency),
            "Experts are being served from RAM.",
        ),
        (
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Resident),
            None,
            "Experts are being served from RAM.",
        ),
        (
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Resident),
            Some(measured_residency(0, 0, 0)),
            "Experts are being served from RAM.",
        ),
        (
            WorkerActivity::Idle,
            Some(ExpertMemoryMode::Resident),
            Some(sparse_without_named_capacity),
            "Experts are being served from RAM.",
        ),
    ];

    for (activity, memory_mode, residency, expected_reply) in idle_reply_cases {
        let placement = expert_placement(Some("Ornith"), activity, memory_mode, residency);
        assert_eq!(placement.reply_sentence, expected_reply);
    }
}

#[test]
fn should_describe_dense_models_without_streaming_layers() {
    for activity in [WorkerActivity::Idle, WorkerActivity::Generating] {
        let placement = expert_placement(
            Some("Qwen3.5-0.8B"),
            activity,
            Some(ExpertMemoryMode::Resident),
            Some(dense_model_residency()),
        );
        assert_eq!(placement.stock_sentence, "All in RAM");
        assert_eq!(placement.reply_sentence, "Dense model, no experts.");
    }

    let empty_dense_layers = ExpertResidencySnapshot {
        dense_layers: Some(ipc_protocol::WorkerDenseLayerResidency::default()),
        ..dense_model_residency()
    };
    let empty_placement = dense_placement(empty_dense_layers);
    assert_eq!(empty_placement.stock_sentence, "All in RAM");
    assert_eq!(empty_placement.reply_sentence, "Dense model, no experts.");
}

#[test]
fn should_describe_streaming_dense_layer_placement_across_kept_counts_and_activities() {
    let partial_placement = dense_placement(streaming_dense_residency(7, 4_437_000_000));
    assert_eq!(partial_placement.stock_sentence, "4.13 GB on SSD");
    assert_eq!(
        partial_placement.reply_sentence,
        "Dense model: 7 of 32 layers in RAM, 25 read from the SSD."
    );

    let without_mode = expert_placement(
        Some("Ornith-1.5-9B-MLX-6bit-vision"),
        WorkerActivity::Idle,
        None,
        Some(streaming_dense_residency(7, 4_437_000_000)),
    );
    assert_eq!(
        without_mode.reply_sentence,
        partial_placement.reply_sentence
    );

    let generating_dense = expert_placement(
        Some("Ornith-1.5-9B-MLX-6bit-vision"),
        WorkerActivity::Generating,
        Some(ExpertMemoryMode::Resident),
        Some(streaming_dense_residency(7, 4_437_000_000)),
    );
    assert_eq!(
        generating_dense.reply_sentence,
        partial_placement.reply_sentence
    );

    let all_streamed = dense_placement(streaming_dense_residency(0, 5_680_000_000));
    assert_eq!(all_streamed.stock_sentence, "5.29 GB on SSD");
    assert_eq!(
        all_streamed.reply_sentence,
        "Dense model: all 32 layers read from the SSD."
    );

    let all_resident = dense_placement(streaming_dense_residency(32, 0));
    assert_eq!(all_resident.stock_sentence, "32 layers in RAM");
    assert_eq!(
        all_resident.reply_sentence,
        "Dense model: all 32 layers in RAM."
    );

    let over_reported_kept = dense_placement(streaming_dense_residency(40, 0));
    assert_eq!(
        over_reported_kept.reply_sentence,
        "Dense model: all 32 layers in RAM."
    );
}

#[test]
fn should_keep_every_sparse_and_dense_stock_label_within_menu_cell_width() {
    let hundreds_of_gigabytes = 999 * APPLE_GIGABYTE_BYTES;
    let widest_labels = [
        stock_label(None, Some(ExpertMemoryMode::Hybrid), None),
        stock_label(Some("qwen"), Some(ExpertMemoryMode::Paged), None),
        stock_label(Some("qwen"), Some(ExpertMemoryMode::Resident), None),
        stock_label(
            Some("qwen"),
            Some(ExpertMemoryMode::Hybrid),
            Some(measured_residency(
                999,
                hundreds_of_gigabytes,
                hundreds_of_gigabytes,
            )),
        ),
        stock_label(
            Some("qwen"),
            Some(ExpertMemoryMode::Hybrid),
            Some(measured_residency(
                0,
                hundreds_of_gigabytes,
                hundreds_of_gigabytes,
            )),
        ),
        stock_label(
            Some("qwen"),
            Some(ExpertMemoryMode::Hybrid),
            Some(measured_residency(999, 0, hundreds_of_gigabytes)),
        ),
        stock_label(
            Some("qwen"),
            Some(ExpertMemoryMode::Hybrid),
            Some(measured_residency(999, 1, hundreds_of_gigabytes)),
        ),
        dense_placement(streaming_dense_residency(1, 987_000_000_000)).stock_sentence,
    ];

    for widest_label in widest_labels {
        assert!(
            widest_label.chars().count() <= MAXIMUM_STOCK_LABEL_CHARACTERS,
            "{widest_label:?} is too long for one line"
        );
    }
}

#[test]
fn should_serialize_residency_json_and_convert_worker_dense_snapshots() {
    assert!(expert_residency_json(None).is_null());

    let uncounted_sparse_json = expert_residency_json(Some(measured_residency(40, 1, 2)));
    assert!(
        uncounted_sparse_json
            .get("retained_expert_counts")
            .is_none()
    );
    assert!(uncounted_sparse_json.get("dense_layers").is_none());

    let mut seated_sparse = measured_residency(2, 1, 2);
    seated_sparse.layer_seating = ExpertLayerSeatingCounts::from_retained_counts(&[0, 256]);
    let seated_sparse_json = expert_residency_json(Some(seated_sparse));
    assert_eq!(
        seated_sparse_json["retained_expert_counts"],
        serde_json::json!([0, 256])
    );

    let dense_json = expert_residency_json(Some(streaming_dense_residency(7, 4_437_000_000)));
    assert_eq!(dense_json["dense_layers"]["decoder_layer_count"], 32);
    assert_eq!(dense_json["dense_layers"]["kept_layer_count"], 7);
    assert_eq!(
        dense_json["dense_layers"]["streamed_layer_payload_bytes"],
        4_437_000_000_u64
    );

    let worker_residency = ipc_protocol::WorkerExpertResidencySnapshot {
        dense_layers: Some(ipc_protocol::WorkerDenseLayerResidency {
            decoder_layer_count: 32,
            kept_layer_count: 7,
            streamed_layer_payload_bytes: 4_437_000_000,
        }),
        total_layer_count: 0,
        resident_expert_count: 0,
        resident_expert_payload_bytes: 0,
        complete_expert_payload_byte_count: 0,
        expert_capacity: 0,
        layer_seating: ExpertLayerSeatingCounts::default(),
    };
    let daemon_residency = ExpertResidencySnapshot::from(worker_residency);
    assert_eq!(daemon_residency.dense_layers, worker_residency.dense_layers);
}
