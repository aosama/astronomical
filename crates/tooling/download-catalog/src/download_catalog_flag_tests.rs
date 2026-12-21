//! Beside-source tests for the catalog entry flags: the Get started pick (one per
//! role, never experimental or a helper), the Models page suggestion marker
//! (chat or coding leads only), the experimental flag with its default, and
//! the refusal of the retired retiring flag.

use serde_json::json;

use super::download_catalog_parse_tests::{
    baseline_entry_document, empty_get_started_role_names, empty_seen_identities,
    entry_document_with,
};
use super::{
    DownloadCatalogEntry, DownloadCatalogEntryDocument, DownloadCatalogError, DownloadCatalogRole,
    parse_catalog_entry, validate_get_started_pick, validate_models_page_suggestion,
};

#[test]
fn should_parse_role_memory_and_flags_into_the_public_entry_type() {
    let flagged_entry = entry_document_with(&[
        ("role", json!("coding")),
        ("approximate_memory_bytes", json!(25_769_803_680_u64)),
        ("get_started", json!(true)),
        ("experimental", json!(false)),
        ("minimum_memory_bytes", json!(4_451_287_808_u64)),
    ]);

    let catalog_entry = parse_catalog_entry(
        flagged_entry,
        0,
        &mut empty_seen_identities(),
        &mut empty_get_started_role_names(),
    )
    .expect("a flagged coding entry should parse");

    assert_eq!(catalog_entry.role(), DownloadCatalogRole::Coding);
    assert_eq!(catalog_entry.role().as_str(), "coding");
    assert_eq!(catalog_entry.approximate_memory_bytes(), 25_769_803_680);
    assert!(catalog_entry.get_started());
    assert!(!catalog_entry.experimental());
    assert_eq!(catalog_entry.minimum_memory_bytes(), Some(4_451_287_808));
}

#[test]
fn should_default_flags_to_false_and_the_streaming_floor_to_none() {
    let plain_entry = parse_catalog_entry(
        entry_document_with(&[]),
        0,
        &mut empty_seen_identities(),
        &mut empty_get_started_role_names(),
    )
    .expect("an entry without optional flags should parse");

    assert!(!plain_entry.get_started());
    assert!(!plain_entry.suggested_on_models_page());
    assert!(!plain_entry.experimental());
    assert_eq!(plain_entry.minimum_memory_bytes(), None);
}

#[test]
fn should_refuse_the_retired_retiring_flag_because_supported_models_stay() {
    let mut catalog_entry = baseline_entry_document();
    catalog_entry["retiring"] = json!(true);

    let document = serde_json::from_value::<DownloadCatalogEntryDocument>(catalog_entry);

    assert!(
        document.is_err(),
        "a catalog cannot mark a supported model for removal"
    );
}

#[test]
fn should_accept_one_get_started_pick_per_role() {
    let mut get_started_role_names = empty_get_started_role_names();
    let chat_pick = entry_document_with(&[("role", json!("chat")), ("get_started", json!(true))]);
    let coding_pick =
        entry_document_with(&[("role", json!("coding")), ("get_started", json!(true))]);
    let chat_non_pick = entry_document_with(&[("role", json!("chat"))]);

    assert!(validate_get_started_pick(&chat_pick, 0, &mut get_started_role_names).is_ok());
    assert!(validate_get_started_pick(&coding_pick, 1, &mut get_started_role_names).is_ok());
    assert!(validate_get_started_pick(&chat_non_pick, 2, &mut get_started_role_names).is_ok());
}

#[test]
fn should_reject_two_get_started_picks_for_one_role() {
    let mut get_started_role_names = empty_get_started_role_names();
    let first_chat_pick =
        entry_document_with(&[("role", json!("chat")), ("get_started", json!(true))]);
    let second_chat_pick =
        entry_document_with(&[("role", json!("chat")), ("get_started", json!(true))]);
    assert!(validate_get_started_pick(&first_chat_pick, 0, &mut get_started_role_names).is_ok());

    assert!(matches!(
        validate_get_started_pick(&second_chat_pick, 1, &mut get_started_role_names),
        Err(DownloadCatalogError::DuplicateGetStartedPick { role: "chat" })
    ));
}

#[test]
fn should_reject_an_experimental_helper_or_decision_get_started_pick() {
    let mut get_started_role_names = empty_get_started_role_names();
    let experimental_pick = entry_document_with(&[
        ("role", json!("chat")),
        ("get_started", json!(true)),
        ("experimental", json!(true)),
    ]);
    let helper_pick =
        entry_document_with(&[("role", json!("helper")), ("get_started", json!(true))]);

    assert!(matches!(
        validate_get_started_pick(&experimental_pick, 3, &mut get_started_role_names),
        Err(DownloadCatalogError::InvalidGetStartedPick { entry_index: 3 })
    ));
    assert!(matches!(
        validate_get_started_pick(&helper_pick, 5, &mut get_started_role_names),
        Err(DownloadCatalogError::InvalidGetStartedPick { entry_index: 5 })
    ));
    let decision_pick =
        entry_document_with(&[("role", json!("decision")), ("get_started", json!(true))]);
    assert!(matches!(
        validate_get_started_pick(&decision_pick, 6, &mut get_started_role_names),
        Err(DownloadCatalogError::InvalidGetStartedPick { entry_index: 6 })
    ));
}

fn parsed_entry(entry_document: DownloadCatalogEntryDocument) -> DownloadCatalogEntry {
    parse_catalog_entry(
        entry_document,
        0,
        &mut empty_seen_identities(),
        &mut empty_get_started_role_names(),
    )
    .expect("the entry should parse")
}

#[test]
fn should_let_the_models_page_suggest_a_marked_chat_or_coding_model_and_every_get_started_pick() {
    let marked_chat_model = entry_document_with(&[("suggested_on_models_page", json!(true))]);
    let marked_coding_model = entry_document_with(&[
        ("role", json!("coding")),
        ("suggested_on_models_page", json!(true)),
    ]);
    let get_started_pick = entry_document_with(&[("get_started", json!(true))]);
    assert!(validate_models_page_suggestion(&marked_coding_model, 1).is_ok());

    assert!(parsed_entry(marked_chat_model).suggested_on_models_page());
    let get_started_entry = parsed_entry(get_started_pick);
    assert!(
        get_started_entry.suggested_on_models_page() && get_started_entry.get_started(),
        "the first-run pick is always one the Models page may suggest"
    );
}

#[test]
fn should_refuse_the_models_page_marker_on_other_roles_experiments_builds_and_get_started_picks() {
    let refused_entries = [
        entry_document_with(&[
            ("role", json!("image_generation")),
            ("suggested_on_models_page", json!(true)),
        ]),
        entry_document_with(&[
            ("role", json!("helper")),
            ("suggested_on_models_page", json!(true)),
        ]),
        entry_document_with(&[
            ("experimental", json!(true)),
            ("suggested_on_models_page", json!(true)),
        ]),
        entry_document_with(&[
            ("build_of", json!("Lead-Model")),
            ("build_difference", json!("more_detail")),
            ("suggested_on_models_page", json!(true)),
        ]),
        entry_document_with(&[
            ("get_started", json!(true)),
            ("suggested_on_models_page", json!(true)),
        ]),
    ];

    for (entry_index, refused_entry) in refused_entries.iter().enumerate() {
        assert!(
            matches!(
                validate_models_page_suggestion(refused_entry, entry_index),
                Err(DownloadCatalogError::InvalidModelsPageSuggestion { entry_index: refused_index })
                    if refused_index == entry_index
            ),
            "entry {entry_index} must be refused the Models page marker"
        );
    }
}

#[test]
fn should_report_the_models_page_marker_refusal_when_parsing_a_whole_entry() {
    let marked_picture_model = entry_document_with(&[
        ("role", json!("image_generation")),
        ("suggested_on_models_page", json!(true)),
    ]);

    assert!(matches!(
        parse_catalog_entry(
            marked_picture_model,
            4,
            &mut empty_seen_identities(),
            &mut empty_get_started_role_names(),
        ),
        Err(DownloadCatalogError::InvalidModelsPageSuggestion { entry_index: 4 })
    ));
}

#[test]
fn should_override_revision_only_with_valid_immutable_commit_sha() {
    let entry = parse_catalog_entry(
        entry_document_with(&[]),
        0,
        &mut empty_seen_identities(),
        &mut empty_get_started_role_names(),
    )
    .expect("baseline entry should parse");
    let valid_sha = "abcdef0123456789abcdef0123456789abcdef01".to_owned();

    let updated = entry
        .with_revision(valid_sha.clone())
        .expect("40-char lowercase hex sha should succeed")
        .with_approximate_size_bytes(42_000);
    assert_eq!(updated.revision(), valid_sha);
    assert_eq!(updated.approximate_size_bytes(), 42_000);
    // Zero size leaves existing approximate size unchanged.
    assert_eq!(
        updated
            .with_approximate_size_bytes(0)
            .approximate_size_bytes(),
        42_000
    );

    for invalid_revision in [
        "main",
        "ABCDEF0123456789ABCDEF0123456789ABCDEF01",
        "1234",
        "",
    ] {
        assert!(
            matches!(
                entry.with_revision(invalid_revision.to_owned()),
                Err(DownloadCatalogError::InvalidRevision { .. })
            ),
            "invalid revision {invalid_revision:?} must be rejected"
        );
    }
}
