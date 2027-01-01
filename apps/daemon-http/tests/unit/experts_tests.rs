//! Unit contract for the observatory expert stats document assembly.

use ipc_protocol::{
    ExpertMemoryMode, WorkerExpertLayerTopology, WorkerExpertResidencySnapshot,
    WorkerExpertStreamingStats,
};
use serde_json::json;

use daemon_http::rest::control::experts::{
    estimate_storage_time_saved_nanoseconds, expert_payload_left_on_ssd_bytes,
    expert_stats_document, measured_storage_read_bytes_per_second, resident_route_hit_rate,
};
use daemon_http::worker::health::expert_streaming::ExpertStreamingObservatory;

fn populated_stats_snapshot() -> WorkerExpertStreamingStats {
    WorkerExpertStreamingStats {
        model_id: Some(String::from("qwen35-122b-moe")),
        expert_memory_mode: ExpertMemoryMode::Hybrid,
        expert_residency: WorkerExpertResidencySnapshot {
            dense_layers: None,
            total_layer_count: 60,
            resident_expert_count: 3_200,
            resident_expert_payload_bytes: 38_000_000_000,
            complete_expert_payload_byte_count: 120_000_000_000,
            expert_capacity: 256,
            layer_seating: ipc_protocol::ExpertLayerSeatingCounts::default(),
        },
        layer_topology: vec![
            WorkerExpertLayerTopology {
                layer_index: 4,
                retained_expert_ids: vec![7, 19, 200],
                retained_payload_bytes: 12_000_000,
                is_complete_layer: false,
                covered_demand: 410,
            },
            WorkerExpertLayerTopology {
                layer_index: 9,
                retained_expert_ids: (0..256).collect(),
                retained_payload_bytes: 1_000_000_000,
                is_complete_layer: true,
                covered_demand: 9_000,
            },
        ],
        retained_route_assignment_count: 3_000,
        storage_route_assignment_count: 1_000,
        hot_route_fully_covered_layer_token_count: 700,
        hot_route_partially_covered_layer_token_count: 200,
        hot_route_missed_layer_token_count: 100,
        expert_source_read_call_count: 2_400,
        expert_source_read_byte_count: 96_000_000_000,
        expert_source_read_elapsed_nanoseconds: 8_000_000_000,
        prefill_source_read_elapsed_nanoseconds: 7_000_000_000,
        decode_source_read_elapsed_nanoseconds: 1_000_000_000,
        expert_source_physical_disk_read_bytes: Some(64_000_000_000),
        avoided_complete_layer_source_bytes: 120_000_000_000,
        mandatory_prefill_source_bytes: 80_000_000_000,
        mandatory_decode_source_bytes: 9_000_000_000,
        prompt_token_count: 5_000,
        generated_token_count: 600,
        last_reply_memory_record: None,
    }
}

#[test]
fn should_compute_decode_saved_time_hit_rate_read_speed_and_ssd_bytes_across_boundaries() {
    // Decode-only on both sides: prefill read time must not enter the division (issue #1715).
    assert_eq!(
        estimate_storage_time_saved_nanoseconds(2_000, 500, 2_000_000_000),
        Some(8_000_000_000)
    );
    assert_eq!(
        estimate_storage_time_saved_nanoseconds(1_000, 0, 5_000_000_000),
        None
    );
    assert_eq!(
        estimate_storage_time_saved_nanoseconds(0, 500, 5_000_000_000),
        None
    );
    assert_eq!(
        estimate_storage_time_saved_nanoseconds(1, 1, 4_000_000_000),
        Some(4_000_000_000)
    );
    assert_eq!(
        estimate_storage_time_saved_nanoseconds(u64::MAX, 1, 1),
        Some(u64::MAX)
    );

    assert_eq!(resident_route_hit_rate(4_000, 0), 1.0);
    assert_eq!(resident_route_hit_rate(0, 4_000), 0.0);
    assert_eq!(resident_route_hit_rate(0, 0), 0.0);
    assert_eq!(resident_route_hit_rate(3_000, 1_000), 0.75);

    assert_eq!(measured_storage_read_bytes_per_second(1_000, 0), 0);
    assert_eq!(expert_payload_left_on_ssd_bytes(10, 4), 6);
    assert_eq!(expert_payload_left_on_ssd_bytes(10, 10), 0);
    assert_eq!(expert_payload_left_on_ssd_bytes(10, 11), 0);
    assert_eq!(expert_payload_left_on_ssd_bytes(0, 5), 0);
}

#[test]
fn should_assemble_unavailable_and_populated_expert_stats_documents() {
    let mut observatory = ExpertStreamingObservatory::empty();
    assert_eq!(
        expert_stats_document(&observatory)["available"],
        json!(false)
    );

    observatory.record_stats(populated_stats_snapshot(), 1_735_000_000_000);
    let document = expert_stats_document(&observatory);
    assert_eq!(document["available"], json!(true));
    assert_eq!(document["expert_memory_mode"], json!("hybrid"));
    assert_eq!(document["residency"]["resident_expert_count"], json!(3_200));
    assert_eq!(
        document["value"]["retained_route_assignment_count"],
        json!(3_000)
    );
    assert_eq!(document["value"]["resident_route_hit_rate"], json!(0.75));
    assert_eq!(
        document["value"]["storage_time_saved_estimate_seconds"],
        json!(3)
    );
    assert_eq!(
        document["value"]["expert_source_physical_disk_read_bytes"],
        json!(64_000_000_000u64)
    );
    assert_eq!(
        document["value"]["hot_route_fully_covered_layer_token_count"],
        json!(700)
    );
    assert_eq!(
        document["value"]["measured_storage_read_bytes_per_second"],
        json!(12_000_000_000u64)
    );
    assert_eq!(
        document["value"]["session_prompt_token_count"],
        json!(5_000)
    );
    assert_eq!(document["layer_topology"].as_array().map(Vec::len), Some(2));
    assert_eq!(
        document["layer_topology"][1]["is_complete_layer"],
        json!(true)
    );
    assert_eq!(
        document["updated_at_unix_millis"],
        json!(1_735_000_000_000u64)
    );
    assert_eq!(
        document["library"]["complete_expert_payload_byte_count"],
        json!(120_000_000_000u64)
    );
    assert_eq!(document["library"]["expert_capacity"], json!(256));
    assert_eq!(
        document["library"]["expert_payload_left_on_ssd_bytes"],
        json!(82_000_000_000u64)
    );
    assert_eq!(document["last_reply"], json!(null));
}

#[test]
fn should_publish_mode_transitions_unknown_saved_time_and_last_reply_memory_records() {
    let mut observatory = ExpertStreamingObservatory::empty();
    observatory.record_stats(populated_stats_snapshot(), 1_000);

    let mut promoted_snapshot = populated_stats_snapshot();
    promoted_snapshot.expert_memory_mode = ExpertMemoryMode::Resident;
    promoted_snapshot.storage_route_assignment_count = 0;
    promoted_snapshot.decode_source_read_elapsed_nanoseconds = 0;
    promoted_snapshot.last_reply_memory_record = Some(ipc_protocol::ReplyMemoryRecord {
        storage_read_expert_counts_by_token: vec![12, 0, 3],
        expert_hit_count: 945,
        expert_miss_count: 15,
        storage_read_bytes: 48_000_000,
        storage_read_wait_nanoseconds: 4_500_000,
        mlx_buffer_cache_sampled_token_count: 3,
        mlx_buffer_cache_empty_token_count: 1,
        ..ipc_protocol::ReplyMemoryRecord::default()
    });
    observatory.record_stats(promoted_snapshot, 2_000);

    let document = expert_stats_document(&observatory);
    let mode_transitions = document["mode_transitions"]
        .as_array()
        .expect("mode transition feed exists");
    assert_eq!(mode_transitions.len(), 2);
    assert_eq!(mode_transitions[0]["next_mode"], json!("hybrid"));
    assert_eq!(mode_transitions[1]["next_mode"], json!("resident"));
    assert_eq!(
        document["value"]["storage_time_saved_estimate_nanoseconds"],
        json!(null)
    );
    assert_eq!(
        document["last_reply"]["storage_read_expert_counts_by_token"],
        json!([12, 0, 3])
    );
    assert_eq!(
        document["last_reply"]["mlx_buffer_cache_empty_token_count"],
        json!(1)
    );
    assert_eq!(document["last_reply"]["expert_hit_count"], json!(945));
    assert_eq!(document["last_reply"]["expert_miss_count"], json!(15));
    assert_eq!(
        document["last_reply"]["storage_read_bytes"],
        json!(48_000_000)
    );
    assert_eq!(
        document["last_reply"]["storage_read_wait_nanoseconds"],
        json!(4_500_000)
    );
}
