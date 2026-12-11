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

/// The suggestion catalog with per-model field overrides; a null override removes the field.
fn suggestion_catalog(overrides: &Value) -> DownloadCatalog {
    suggestion_catalog_with(overrides, Vec::new())
}

/// The suggestion catalog with overrides and further entries after its own.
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
fn should_offer_a_stronger_model_its_detailed_build_and_pictures_to_a_large_mac_with_the_small_model()
 {
    let suggestions = suggestions_for(
        &suggestion_catalog(&json!({})),
        &["Small"],
        Some(gigabytes(36.5)),
    );

    assert_eq!(
        tags_and_models(&suggestions),
        [
            ("A stronger model", "Large"),
            ("Closer to the original", "Large-6bit"),
            ("Make pictures", "Painter")
        ]
    );
    assert!(
        suggestions[0]
            .reason
            .contains("than Small, and it still runs entirely")
    );
    assert!(
        suggestions[1]
            .reason
            .contains("It needs 5.3 GB more memory.")
    );
    assert_eq!(suggestions[0].huggingface_id, "astronomical-test/Large");
}

#[test]
fn should_offer_a_detailed_build_and_the_large_model_streaming_to_a_small_mac() {
    let suggestions = suggestions_for(
        &suggestion_catalog(&json!({})),
        &["Small"],
        Some(gigabytes(11.3)),
    );

    assert_eq!(
        tags_and_models(&suggestions),
        [
            ("Closer to the original", "Small-6bit"),
            ("The strongest that runs here", "Large"),
            ("Make pictures", "Painter")
        ]
    );
    assert!(
        suggestions[1].reason.contains("read from the SSD"),
        "a streaming model is never sold as fast"
    );
}

#[test]
fn should_offer_the_lightest_model_on_a_mac_where_nothing_fits_and_say_how_it_runs() {
    let streaming = suggestions_for(
        &suggestion_catalog(&json!({})),
        &["Painter"],
        Some(gigabytes(5.3)),
    );
    let without_floor = suggestions_for(
        &suggestion_catalog(&json!({"Small": {"minimum_memory_bytes": null}})),
        &["Painter"],
        Some(gigabytes(5.3)),
    );

    assert_eq!(
        tags_and_models(&streaming),
        [
            ("Best fit for this Mac", "Small"),
            ("The strongest that runs here", "Large")
        ]
    );
    assert!(streaming[0].reason.contains("from the SSD"));
    assert!(without_floor[0].reason.contains("very slow"));
}

#[test]
fn should_not_offer_a_model_whose_build_is_already_here_or_asked_for() {
    let suggestions = suggestions_for(
        &suggestion_catalog(&json!({})),
        &["Large-draft", "Painter"],
        Some(gigabytes(36.5)),
    );

    assert_eq!(
        tags_and_models(&suggestions),
        [("Closer to the original", "Large-6bit")]
    );
}

#[test]
fn should_suggest_nothing_while_the_memory_ceiling_is_unknown() {
    assert!(suggestions_for(&suggestion_catalog(&json!({})), &[], None).is_empty());
    assert!(suggestions_for(&suggestion_catalog(&json!({})), &[], Some(0)).is_empty());
}

#[test]
fn should_offer_more_detail_only_when_it_leaves_a_tenth_of_the_memory_free() {
    let roomy_ceiling_bytes = (gigabytes(28.3) * 10).div_ceil(9);
    let at_the_edge = suggestions_for(
        &suggestion_catalog(&json!({})),
        &["Painter"],
        Some(roomy_ceiling_bytes),
    );
    let just_short = suggestions_for(
        &suggestion_catalog(&json!({})),
        &["Painter"],
        Some(roomy_ceiling_bytes - gigabytes(1.0)),
    );

    assert_eq!(
        tags_and_models(&at_the_edge)[1],
        ("Closer to the original", "Large-6bit")
    );
    assert_eq!(
        tags_and_models(&just_short),
        [("Best fit for this Mac", "Large")]
    );
}

#[test]
fn should_not_offer_a_draft_build_for_speed() {
    let catalog = suggestion_catalog(&json!({
        "Large-draft": {"approximate_memory_bytes": gigabytes(21.0)}
    }));
    let suggestions = suggestions_for(&catalog, &["Large", "Painter"], Some(gigabytes(36.5)));

    assert!(
        suggestions
            .iter()
            .all(|suggestion| suggestion.model_id != "Large-draft" && suggestion.tag != "Quicker"),
        "the catalog no longer carries rates a quicker build would be chosen by: {suggestions:?}"
    );
}

#[test]
fn should_say_how_much_more_memory_a_more_detailed_build_needs() {
    let suggestions = suggestions_for(
        &suggestion_catalog(&json!({})),
        &["Small"],
        Some(gigabytes(11.3)),
    );

    assert!(
        suggestions[0]
            .reason
            .ends_with("It needs 2.1 GB more memory.")
    );
}

#[test]
fn should_not_offer_more_detail_when_a_build_here_is_at_least_as_large() {
    let catalog =
        suggestion_catalog(&json!({"Large-draft": {"approximate_memory_bytes": gigabytes(29.0)}}));
    let suggestions = suggestions_for(&catalog, &["Large-draft", "Painter"], Some(gigabytes(36.5)));

    assert!(
        suggestions.is_empty(),
        "a 29 GB build already keeps the 28.3 GB build's detail: {suggestions:?}"
    );
}

// The parser already refuses an experimental Get started pick or marked
// model, so the candidates are exactly the Get started chat and coding picks
// and the models marked for the Models page.
#[test]
fn should_offer_only_the_get_started_picks_and_marked_models() {
    let catalog = suggestion_catalog(&json!({"Large": {"get_started": null}}));
    let suggestions = suggestions_for(&catalog, &["Painter"], Some(gigabytes(36.5)));

    assert_eq!(
        tags_and_models(&suggestions),
        [
            ("Best fit for this Mac", "Small"),
            ("Closer to the original", "Small-6bit")
        ]
    );
}

/// A 9 GB chat model between Small (6.6 GB) and Large (23 GB), the size a Mac
/// with about 8 GB to spare for models runs entirely in memory.
fn middle_model(is_marked_for_models_page: bool) -> (&'static str, Value) {
    (
        "Middle",
        json!({
            "approximate_memory_bytes": gigabytes(9.0),
            "suggested_on_models_page": is_marked_for_models_page,
        }),
    )
}

#[test]
fn should_offer_a_marked_model_that_fits_in_memory_over_the_smaller_get_started_pick() {
    let catalog = suggestion_catalog_with(&json!({}), vec![middle_model(true)]);
    let suggestions = suggestions_for(&catalog, &["Small"], Some(gigabytes(11.3)));

    assert_eq!(
        tags_and_models(&suggestions),
        [
            ("A stronger model", "Middle"),
            ("The strongest that runs here", "Large"),
            ("Make pictures", "Painter")
        ]
    );
    assert!(
        suggestions[0]
            .reason
            .contains("than Small, and it still runs entirely")
    );
}

#[test]
fn should_never_offer_an_unmarked_model_however_well_it_fits() {
    let catalog = suggestion_catalog_with(&json!({}), vec![middle_model(false)]);
    let suggestions = suggestions_for(&catalog, &["Small"], Some(gigabytes(11.3)));

    assert!(
        suggestions
            .iter()
            .all(|suggestion| suggestion.model_id != "Middle"),
        "only Get started picks and marked models are offered: {suggestions:?}"
    );
}

#[test]
fn should_offer_the_small_pick_when_the_marked_model_is_just_too_large_for_memory() {
    let catalog = suggestion_catalog_with(&json!({}), vec![middle_model(true)]);
    let one_byte_short = suggestions_for(&catalog, &["Painter"], Some(gigabytes(9.0) - 1));
    let exactly_enough = suggestions_for(&catalog, &["Painter"], Some(gigabytes(9.0)));

    assert_eq!(
        tags_and_models(&one_byte_short)[0],
        ("Best fit for this Mac", "Small")
    );
    assert_eq!(
        tags_and_models(&exactly_enough)[0],
        ("Best fit for this Mac", "Middle")
    );
}

#[test]
fn should_compare_a_stronger_model_with_the_largest_smaller_one_already_here() {
    let catalog = suggestion_catalog_with(&json!({}), vec![middle_model(true)]);
    let suggestions = suggestions_for(&catalog, &["Small", "Middle"], Some(gigabytes(36.5)));

    assert_eq!(suggestions[0].model_id, "Large");
    assert!(
        suggestions[0].reason.contains("than Middle,"),
        "the reason names the strongest model the person has: {}",
        suggestions[0].reason
    );
}
