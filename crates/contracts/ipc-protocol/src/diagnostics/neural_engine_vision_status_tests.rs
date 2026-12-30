use super::{NeuralEngineVisionState, NeuralEngineVisionStatus};

#[test]
fn should_round_trip_idle_and_active_neural_engine_vision_status_json() {
    let idle_status = NeuralEngineVisionStatus::ready(
        27,
        "fp16",
        vec![256, 576, 1_024, 2_304, 4_096],
        893_142_496,
    );
    let idle_json = serde_json::to_value(&idle_status).expect("serialize idle ANE vision");
    assert_eq!(idle_json["state"], "ready");
    assert_eq!(idle_json["layer_count"], 27);
    assert!(idle_json.get("active_bucket_patches").is_none());
    assert!(idle_json.get("last_encode_ms").is_none());
    assert_eq!(
        serde_json::from_value::<NeuralEngineVisionStatus>(idle_json).expect("deserialize idle"),
        idle_status
    );

    let active_status = NeuralEngineVisionStatus {
        state: NeuralEngineVisionState::Encoding,
        active_bucket_patches: Some(1_024),
        loaded_bucket_count: 1,
        images_encoded_count: 3,
        visual_tokens_encoded_count: 1_536,
        total_encode_ms: 96,
        last_encode_ms: Some(29),
        last_bucket_patches: Some(1_024),
        last_visual_token_count: Some(256),
        ..idle_status
    };
    let active_json = serde_json::to_value(&active_status).expect("serialize active ANE vision");
    assert_eq!(active_json["state"], "encoding");
    assert_eq!(active_json["active_bucket_patches"], 1_024);
    assert_eq!(active_json["last_encode_ms"], 29);
    assert_eq!(
        serde_json::from_value::<NeuralEngineVisionStatus>(active_json)
            .expect("deserialize active"),
        active_status
    );
}

#[test]
fn should_reject_unknown_fields_and_invalid_state_in_neural_engine_vision_status() {
    let unknown_field = serde_json::json!({
        "layer_count": 27,
        "weight_encoding": "fp16",
        "patch_buckets": [256],
        "gpu_memory_saved_bytes": 1024,
        "state": "ready",
        "loaded_bucket_count": 0,
        "images_encoded_count": 0,
        "visual_tokens_encoded_count": 0,
        "total_encode_ms": 0,
        "unexpected_extra": true
    });
    assert!(serde_json::from_value::<NeuralEngineVisionStatus>(unknown_field).is_err());

    let invalid_state = serde_json::json!({
        "layer_count": 27,
        "weight_encoding": "fp16",
        "patch_buckets": [256],
        "gpu_memory_saved_bytes": 1024,
        "state": "unknown_state",
        "loaded_bucket_count": 0,
        "images_encoded_count": 0,
        "visual_tokens_encoded_count": 0,
        "total_encode_ms": 0
    });
    assert!(serde_json::from_value::<NeuralEngineVisionStatus>(invalid_state).is_err());
}
