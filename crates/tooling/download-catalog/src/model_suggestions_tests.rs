//! Beside-source tests for the suggestion rules and their wording, on a
//! catalog shaped like the shipped one: a small chat and a large coding model
//! the Models page may suggest, builds of each, and a picture model.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use crate::download_catalog::DownloadCatalog;

use super::{ModelSuggestion, SuggestionInputs, suggest_models};

const GIGABYTE: f64 = 1_073_741_824.0;

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test sizes are small positive gigabyte counts"
)]
fn gigabytes(gigabyte_count: f64) -> u64 {
    (gigabyte_count * GIGABYTE).round() as u64
}

fn catalog_entry(model_name: &str, entry_fields: &Value) -> Value {
    let mut entry_value = json!({
        "huggingface_id": format!("astronomical-test/{model_name}"),
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "family": "qwen3_5",
        "approximate_size_bytes": 4_000_000_000_u64,
        "role": "chat",
        "public": true,
    });
    for (field_name, field_value) in entry_fields
        .as_object()
        .expect("entry fields are an object")
    {
        if !field_value.is_null() {
            entry_value[field_name] = field_value.clone();
        }
    }
    entry_value
}

fn suggestion_catalog(overrides: &Value) -> DownloadCatalog {
    suggestion_catalog_with(overrides, Vec::new())
}

fn suggestion_catalog_with(
    overrides: &Value,
    further_entries: Vec<(&str, Value)>,
) -> DownloadCatalog {
    let base_entries = [
        (
            "Small",
            json!({"get_started": true, "approximate_memory_bytes": gigabytes(6.6), "minimum_memory_bytes": gigabytes(1.7)}),
        ),
        (
            "Small-6bit",
            json!({"approximate_memory_bytes": gigabytes(8.7), "build_of": "Small", "build_difference": "more_detail"}),
        ),
        (
            "Large",
            json!({"role": "coding", "get_started": true, "approximate_memory_bytes": gigabytes(23.0), "minimum_memory_bytes": gigabytes(4.1)}),
        ),
        (
            "Large-draft",
            json!({"approximate_memory_bytes": gigabytes(24.0), "build_of": "Large", "build_difference": "draft_model"}),
        ),
        (
            "Large-6bit",
            json!({"approximate_memory_bytes": gigabytes(28.3), "build_of": "Large", "build_difference": "more_detail"}),
        ),
        (
            "Large-8bit",
            json!({"approximate_memory_bytes": gigabytes(36.4), "build_of": "Large", "build_difference": "more_detail"}),
        ),
        (
            "Painter",
            json!({"role": "image_generation", "family": "flux2_klein", "get_started": true, "approximate_memory_bytes": gigabytes(6.2)}),
        ),
    ];
    let entry_values: Vec<Value> = base_entries
        .into_iter()
        .chain(further_entries)
        .map(|(model_name, mut entry_fields)| {
            if let Some(model_overrides) = overrides.get(model_name).and_then(Value::as_object) {
                for (field_name, field_value) in model_overrides {
                    entry_fields[field_name] = field_value.clone();
                }
            }
            catalog_entry(model_name, &entry_fields)
        })
        .collect();
    DownloadCatalog::parse_json(&json!({"schema_version": 7, "entries": entry_values}).to_string())
        .expect("the suggestion catalog should parse")
}

fn middle_model(is_marked_for_models_page: bool) -> (&'static str, Value) {
    (
        "Middle",
        json!({
            "approximate_memory_bytes": gigabytes(9.0),
            "suggested_on_models_page": is_marked_for_models_page,
        }),
    )
}

fn suggestions_for(
    catalog: &DownloadCatalog,
    claimed_model_names: &[&str],
    serving_ceiling_bytes: Option<u64>,
) -> Vec<ModelSuggestion> {
    let claimed_huggingface_ids: BTreeSet<String> = claimed_model_names
        .iter()
        .map(|model_name| format!("astronomical-test/{model_name}"))
        .collect();
    suggest_models(&SuggestionInputs {
        entries: catalog.entries(),
        claimed_huggingface_ids: &claimed_huggingface_ids,
        serving_ceiling_bytes,
    })
}

fn tags_and_models(suggestions: &[ModelSuggestion]) -> Vec<(&str, &str)> {
    suggestions
        .iter()
        .map(|suggestion| (suggestion.tag, suggestion.model_id.as_str()))
        .collect()
}

#[test]
fn should_suggest_resident_streaming_and_picture_models_for_large_and_small_macs() {
    let default_catalog = suggestion_catalog(&json!({}));
    let large_mac_suggestions =
        suggestions_for(&default_catalog, &["Small"], Some(gigabytes(36.5)));
    assert_eq!(
        tags_and_models(&large_mac_suggestions),
        [
            ("A stronger model", "Large"),
            ("Closer to the original", "Large-6bit"),
            ("Make pictures", "Painter"),
        ]
    );
    assert_eq!(
        large_mac_suggestions[0].huggingface_id,
        "astronomical-test/Large"
    );
    assert!(
        large_mac_suggestions[0]
            .reason
            .contains("than Small, and it still runs entirely")
    );
    assert!(
        large_mac_suggestions[1]
            .reason
            .contains("It needs 5.3 GB more memory.")
    );

    let small_mac_suggestions =
        suggestions_for(&default_catalog, &["Small"], Some(gigabytes(11.3)));
    assert_eq!(
        tags_and_models(&small_mac_suggestions),
        [
            ("Closer to the original", "Small-6bit"),
            ("The strongest that runs here", "Large"),
            ("Make pictures", "Painter"),
        ]
    );
    assert!(
        small_mac_suggestions[0]
            .reason
            .ends_with("It needs 2.1 GB more memory.")
    );
    assert!(
        small_mac_suggestions[1]
            .reason
            .contains("read from the SSD")
    );
}

#[test]
fn should_suggest_streaming_or_slow_fallbacks_and_ignore_unknown_ceilings() {
    let default_catalog = suggestion_catalog(&json!({}));
    assert!(suggestions_for(&default_catalog, &[], None).is_empty());
    assert!(suggestions_for(&default_catalog, &[], Some(0)).is_empty());

    let tight_streaming = suggestions_for(&default_catalog, &["Painter"], Some(gigabytes(5.3)));
    assert_eq!(
        tags_and_models(&tight_streaming),
        [
            ("Best fit for this Mac", "Small"),
            ("The strongest that runs here", "Large"),
        ]
    );
    assert!(tight_streaming[0].reason.contains("from the SSD"));

    let tight_without_floor = suggestions_for(
        &suggestion_catalog(&json!({"Small": {"minimum_memory_bytes": null}})),
        &["Painter"],
        Some(gigabytes(5.3)),
    );
    assert!(tight_without_floor[0].reason.contains("very slow"));
}

#[test]
fn should_enforce_ten_percent_headroom_and_skip_redundant_or_draft_builds() {
    let default_catalog = suggestion_catalog(&json!({}));
    let roomy_ceiling_bytes = (gigabytes(28.3) * 10).div_ceil(9);
    let at_headroom_edge =
        suggestions_for(&default_catalog, &["Painter"], Some(roomy_ceiling_bytes));
    let below_headroom_edge = suggestions_for(
        &default_catalog,
        &["Painter"],
        Some(roomy_ceiling_bytes - gigabytes(1.0)),
    );
    assert_eq!(
        tags_and_models(&at_headroom_edge)[1],
        ("Closer to the original", "Large-6bit")
    );
    assert_eq!(
        tags_and_models(&below_headroom_edge),
        [("Best fit for this Mac", "Large")]
    );

    assert_eq!(
        tags_and_models(&suggestions_for(
            &default_catalog,
            &["Large-draft", "Painter"],
            Some(gigabytes(36.5))
        )),
        [("Closer to the original", "Large-6bit")]
    );

    let larger_claimed_build =
        suggestion_catalog(&json!({"Large-draft": {"approximate_memory_bytes": gigabytes(29.0)}}));
    assert!(
        suggestions_for(
            &larger_claimed_build,
            &["Large-draft", "Painter"],
            Some(gigabytes(36.5))
        )
        .is_empty()
    );

    let smaller_draft =
        suggestion_catalog(&json!({"Large-draft": {"approximate_memory_bytes": gigabytes(21.0)}}));
    assert!(
        suggestions_for(&smaller_draft, &["Large", "Painter"], Some(gigabytes(36.5)))
            .iter()
            .all(|suggestion| suggestion.model_id != "Large-draft" && suggestion.tag != "Quicker")
    );
}

#[test]
fn should_offer_only_get_started_or_marked_models_at_exact_memory_boundaries() {
    let without_large_pick = suggestion_catalog(&json!({"Large": {"get_started": null}}));
    assert_eq!(
        tags_and_models(&suggestions_for(
            &without_large_pick,
            &["Painter"],
            Some(gigabytes(36.5))
        )),
        [
            ("Best fit for this Mac", "Small"),
            ("Closer to the original", "Small-6bit"),
        ]
    );

    let unmarked_middle = suggestion_catalog_with(&json!({}), vec![middle_model(false)]);
    assert!(
        suggestions_for(&unmarked_middle, &["Small"], Some(gigabytes(11.3)))
            .iter()
            .all(|suggestion| suggestion.model_id != "Middle")
    );

    let marked_middle = suggestion_catalog_with(&json!({}), vec![middle_model(true)]);
    let middle_upgrade = suggestions_for(&marked_middle, &["Small"], Some(gigabytes(11.3)));
    assert_eq!(
        tags_and_models(&middle_upgrade),
        [
            ("A stronger model", "Middle"),
            ("The strongest that runs here", "Large"),
            ("Make pictures", "Painter"),
        ]
    );
    assert!(
        middle_upgrade[0]
            .reason
            .contains("than Small, and it still runs entirely")
    );

    let one_byte_short = suggestions_for(&marked_middle, &["Painter"], Some(gigabytes(9.0) - 1));
    let exact_fit = suggestions_for(&marked_middle, &["Painter"], Some(gigabytes(9.0)));
    assert_eq!(
        tags_and_models(&one_byte_short)[0],
        ("Best fit for this Mac", "Small")
    );
    assert_eq!(
        tags_and_models(&exact_fit)[0],
        ("Best fit for this Mac", "Middle")
    );

    let compared_to_middle =
        suggestions_for(&marked_middle, &["Small", "Middle"], Some(gigabytes(36.5)));
    assert_eq!(compared_to_middle[0].model_id, "Large");
    assert!(compared_to_middle[0].reason.contains("than Middle,"));
}
