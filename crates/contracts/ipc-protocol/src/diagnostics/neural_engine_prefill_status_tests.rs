use super::NeuralEnginePrefillStatus;

#[test]
fn should_serialize_the_active_state_with_its_tag() {
    let status = NeuralEnginePrefillStatus::Active {
        layer_program_count: 32,
        neural_engine_tokens_per_chunk: 896,
        chunk_token_count: 2048,
        measured_memory_bytes: 7,
        measured_speed_percent: None,
    };

    assert_eq!(
        serde_json::to_value(&status).expect("the status serializes"),
        serde_json::json!({
            "state": "active",
            "layer_program_count": 32,
            "neural_engine_tokens_per_chunk": 896,
            "chunk_token_count": 2048,
            "measured_memory_bytes": 7
        })
    );
}

#[test]
fn should_round_trip_an_unavailable_reason() {
    let status = NeuralEnginePrefillStatus::Unavailable {
        reason: "dense models only".to_owned(),
    };

    let encoded = serde_json::to_string(&status).expect("the status serializes");

    assert_eq!(
        serde_json::from_str::<NeuralEnginePrefillStatus>(&encoded).expect("the status parses"),
        status
    );
}

#[test]
fn should_refuse_an_unknown_state() {
    assert!(serde_json::from_str::<NeuralEnginePrefillStatus>(r#"{"state":"maybe"}"#).is_err());
}

#[test]
fn should_round_trip_the_status_event() {
    let event = crate::WorkerEvent::NeuralEnginePrefillChanged {
        neural_engine_prefill: NeuralEnginePrefillStatus::Unavailable {
            reason: "only dense models are supported".to_owned(),
        },
    };

    let encoded = serde_json::to_string(&event).expect("the event serializes");

    assert_eq!(
        serde_json::from_str::<crate::WorkerEvent>(&encoded).expect("the event parses"),
        event
    );
    assert_eq!(event.diagnostic_summary(), "neural_engine_prefill_changed");
}

#[test]
fn should_serialize_and_round_trip_thermal_offload_status() {
    let status = NeuralEnginePrefillStatus::ThermalOffload {
        slice_name: "mixer_out_test".to_owned(),
        layer_count: 32,
        loaded_layer_count: 32,
        tile_token_count: 1_024,
        weight_encoding: "dyn_w8".to_owned(),
        prefill_flops_share_percent: 11,
        weight_payload_bytes: 268_435_456,
        offloaded_tokens_count: 8_192,
        total_ane_predict_ms: 210,
    };

    let json_value = serde_json::to_value(&status).expect("thermal offload serializes");
    assert_eq!(json_value["state"], serde_json::json!("thermal_offload"));
    assert_eq!(
        json_value["slice_name"],
        serde_json::json!("mixer_out_test")
    );
    assert_eq!(json_value["layer_count"], serde_json::json!(32));
    assert_eq!(json_value["tile_token_count"], serde_json::json!(1_024));

    let decoded = serde_json::from_value::<NeuralEnginePrefillStatus>(json_value)
        .expect("thermal offload parses");
    assert_eq!(decoded, status);
}

#[test]
fn should_serialize_and_round_trip_concurrent_overlap_status() {
    let status = NeuralEnginePrefillStatus::ConcurrentOverlap {
        slice_name: "shared_expert+in_proj_z".to_owned(),
        layer_count: 70,
        loaded_layer_count: 70,
        tile_token_count: 512,
        weight_encoding: "fp16+pre_scaled_w8a8".to_owned(),
        prefill_flops_share_percent: 14,
        weight_payload_bytes: 504_658_657,
        offloaded_tokens_count: 4_096,
        total_ane_predict_ms: 238,
    };
    let json_value = serde_json::to_value(&status).expect("concurrent overlap serializes");
    assert_eq!(json_value["state"], serde_json::json!("concurrent_overlap"));
    assert_eq!(
        json_value["slice_name"],
        serde_json::json!("shared_expert+in_proj_z")
    );
    assert_eq!(json_value["layer_count"], serde_json::json!(70));
    let decoded = serde_json::from_value::<NeuralEnginePrefillStatus>(json_value)
        .expect("concurrent overlap parses");
    assert_eq!(decoded, status);
}
