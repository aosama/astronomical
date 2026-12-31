//! Unit tests for `PUT /v1/config/neural-engine-prefill` document updates.

use serde_json::json;

use super::neural_engine_prefill_setting::document_with_neural_engine_prefill_mode;

#[test]
fn should_write_global_neural_engine_prefill_mode_and_clear_matching_model_override() {
    let original = json!({
        "schema_version": 1,
        "runtime": { "model_directories": [] },
        "models": {
            "qwen4-hybrid": {
                "chunking": { "neural_engine_prefill_mode": "thermal_offload" }
            },
            "other-model": {
                "chunking": { "neural_engine_prefill_mode": "off" }
            }
        }
    });

    let updated = document_with_neural_engine_prefill_mode(original, "off", Some("qwen4-hybrid"));

    assert_eq!(updated["chunking"]["neural_engine_prefill_mode"], "off");
    assert!(
        updated["models"].get("qwen4-hybrid").is_none(),
        "empty per-model override should be pruned cleanly"
    );
    assert_eq!(
        updated["models"]["other-model"]["chunking"]["neural_engine_prefill_mode"], "off",
        "unrelated model entries must stay untouched"
    );
}

#[test]
fn should_preserve_other_model_settings_when_clearing_prefill_mode_override() {
    let original = json!({
        "schema_version": 1,
        "runtime": { "model_directories": [] },
        "models": {
            "qwen4-hybrid": {
                "limits": { "maximum_context_tokens": 400000 },
                "chunking": {
                    "neural_engine_prefill_mode": "off",
                    "kv_cache_format": "int8"
                }
            }
        }
    });

    let updated =
        document_with_neural_engine_prefill_mode(original, "thermal_offload", Some("qwen4-hybrid"));

    assert_eq!(
        updated["chunking"]["neural_engine_prefill_mode"],
        "thermal_offload"
    );
    assert_eq!(
        updated["models"]["qwen4-hybrid"]["limits"]["maximum_context_tokens"],
        400000
    );
    assert_eq!(
        updated["models"]["qwen4-hybrid"]["chunking"]["kv_cache_format"],
        "int8"
    );
    assert!(
        updated["models"]["qwen4-hybrid"]["chunking"]
            .get("neural_engine_prefill_mode")
            .is_none()
    );
}
