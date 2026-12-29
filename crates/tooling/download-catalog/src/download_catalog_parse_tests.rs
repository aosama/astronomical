//! Beside-source tests for the decomposed download-catalog parse units.
//!
//! Entry documents are built from a compact JSON baseline with per-test
//! overrides, mirroring `download_catalog_tests.rs`. The precedence tests pin
//! the original authored check order, which the extracted units must
//! reproduce exactly.

use std::collections::BTreeSet;

use serde_json::{Value, json};

use super::{
    DownloadCatalog, DownloadCatalogCapabilitiesDocument, DownloadCatalogEntryDocument,
    DownloadCatalogError, DownloadCatalogFamily, DownloadCatalogRole,
    MAXIMUM_DOWNLOAD_CATALOG_BYTES, MAXIMUM_DOWNLOAD_CATALOG_ENTRY_COUNT,
    MAXIMUM_JAVASCRIPT_SAFE_INTEGER, MAXIMUM_UPSTREAM_LICENSE_BYTES, SeenEntryIdentities,
    parse_and_shape_check_document, parse_catalog_entry, parse_entry_capabilities,
    parse_optional_entry_upstream_license, validate_entry_identity,
    validate_entry_memory_footprint, validate_entry_size_and_visibility,
};

pub(super) const VALID_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

pub(super) fn baseline_entry_document() -> Value {
    json!({
        "huggingface_id": "astronomical-test/example-qwen",
        "revision": VALID_REVISION,
        "family": "qwen3_5",
        "approximate_size_bytes": 4_000_000_000_u64,
        "approximate_memory_bytes": 2_000_000_000_u64,
        "role": "chat",
        "public": true,
    })
}

pub(super) fn entry_document_with(
    field_overrides: &[(&str, Value)],
) -> DownloadCatalogEntryDocument {
    let mut catalog_entry = baseline_entry_document();
    for (field_name, field_value) in field_overrides {
        catalog_entry[field_name] = field_value.clone();
    }
    serde_json::from_value(catalog_entry).expect("the entry document should deserialize")
}

fn baseline_entry_document_unchanged() -> DownloadCatalogEntryDocument {
    serde_json::from_value(baseline_entry_document())
        .expect("the baseline entry document should deserialize")
}

pub(super) fn empty_seen_identities() -> SeenEntryIdentities {
    SeenEntryIdentities::default()
}

pub(super) fn empty_get_started_role_names() -> BTreeSet<&'static str> {
    BTreeSet::new()
}

/// Trailing JSON whitespace is legal, so a document padded with spaces to an
/// exact byte size still parses — making the byte bound directly testable.
fn catalog_document_padded_to_byte_size(total_byte_size: usize) -> String {
    let unpadded_catalog_document = r#"{"schema_version":7,"entries":[]}"#;
    let padding_byte_count = total_byte_size - unpadded_catalog_document.len();
    format!(
        "{unpadded_catalog_document}{}",
        " ".repeat(padding_byte_count)
    )
}

fn catalog_document_with_entry_count(entry_count: usize) -> String {
    let entry_values: Vec<Value> = (0..entry_count)
        .map(|entry_index| {
            let mut catalog_entry = baseline_entry_document();
            catalog_entry["huggingface_id"] =
                json!(format!("astronomical-test/example-{entry_index}"));
            catalog_entry
        })
        .collect();
    json!({"schema_version": 7, "entries": entry_values}).to_string()
}

#[test]
fn should_validate_document_resource_boundaries_shapes_and_byte_limit_precedence() {
    assert!(
        parse_and_shape_check_document(&catalog_document_padded_to_byte_size(
            MAXIMUM_DOWNLOAD_CATALOG_BYTES
        ))
        .is_ok()
    );
    assert!(
        parse_and_shape_check_document(&catalog_document_with_entry_count(
            MAXIMUM_DOWNLOAD_CATALOG_ENTRY_COUNT
        ))
        .is_ok()
    );

    assert!(matches!(
        parse_and_shape_check_document(&catalog_document_padded_to_byte_size(
            MAXIMUM_DOWNLOAD_CATALOG_BYTES + 1
        )),
        Err(DownloadCatalogError::DocumentTooLarge)
    ));
    // Byte limit check must run before JSON parsing even begins.
    assert!(matches!(
        parse_and_shape_check_document(&"x".repeat(MAXIMUM_DOWNLOAD_CATALOG_BYTES + 1)),
        Err(DownloadCatalogError::DocumentTooLarge)
    ));
    assert!(matches!(
        parse_and_shape_check_document(&catalog_document_with_entry_count(
            MAXIMUM_DOWNLOAD_CATALOG_ENTRY_COUNT + 1
        )),
        Err(DownloadCatalogError::TooManyEntries)
    ));
    assert!(matches!(
        parse_and_shape_check_document("not json at all"),
        Err(DownloadCatalogError::Parse(_))
    ));
    assert!(matches!(
        parse_and_shape_check_document(r#"{"schema_version":1,"entries":[]}"#),
        Err(DownloadCatalogError::UnsupportedSchemaVersion { schema_version: 1 })
    ));
}

#[test]
fn should_validate_entry_identities_revisions_and_precedence_rules() {
    let mut seen_identities = empty_seen_identities();
    validate_entry_identity(
        &baseline_entry_document_unchanged(),
        0,
        &mut seen_identities,
    )
    .expect("first-seen identity should succeed");
    assert!(
        seen_identities
            .huggingface_ids
            .contains("astronomical-test/example-qwen")
    );
    assert!(seen_identities.model_ids.contains("example-qwen"));

    let unsafe_with_bad_revision = entry_document_with(&[
        ("huggingface_id", json!("organization/model/extra")),
        ("revision", json!("main")),
    ]);
    assert!(matches!(
        validate_entry_identity(&unsafe_with_bad_revision, 0, &mut empty_seen_identities()),
        Err(DownloadCatalogError::InvalidHuggingFaceId { entry_index: 0 })
    ));

    let moving_revision = entry_document_with(&[("revision", json!("main"))]);
    assert!(matches!(
        validate_entry_identity(&moving_revision, 7, &mut empty_seen_identities()),
        Err(DownloadCatalogError::InvalidRevision { entry_index: 7 })
    ));

    let same_identity_other_case_bad_revision = entry_document_with(&[
        ("huggingface_id", json!("Astronomical-Test/Example-Qwen")),
        ("revision", json!("main")),
    ]);
    assert!(matches!(
        validate_entry_identity(
            &same_identity_other_case_bad_revision,
            5,
            &mut seen_identities
        ),
        Err(DownloadCatalogError::DuplicateHuggingFaceId)
    ));

    let same_model_id_other_org =
        entry_document_with(&[("huggingface_id", json!("other-organization/Example-Qwen"))]);
    assert!(matches!(
        validate_entry_identity(&same_model_id_other_org, 4, &mut seen_identities),
        Err(DownloadCatalogError::DuplicateModelId { entry_index: 4 })
    ));
}

#[test]
fn should_validate_size_and_public_visibility_boundaries_and_precedence() {
    let max_safe_size_entry = entry_document_with(&[(
        "approximate_size_bytes",
        json!(MAXIMUM_JAVASCRIPT_SAFE_INTEGER),
    )]);
    assert!(validate_entry_size_and_visibility(&max_safe_size_entry, 0).is_ok());

    for invalid_size in [0_u64, MAXIMUM_JAVASCRIPT_SAFE_INTEGER + 1] {
        let invalid_entry = entry_document_with(&[("approximate_size_bytes", json!(invalid_size))]);
        assert!(matches!(
            validate_entry_size_and_visibility(&invalid_entry, 3),
            Err(DownloadCatalogError::InvalidApproximateSize { entry_index: 3 })
        ));
    }
    let private_entry = entry_document_with(&[("public", json!(false))]);
    assert!(matches!(
        validate_entry_size_and_visibility(&private_entry, 0),
        Err(DownloadCatalogError::ModelNotPublic { .. })
    ));
    let zero_size_private_entry = entry_document_with(&[
        ("approximate_size_bytes", json!(0)),
        ("public", json!(false)),
    ]);
    assert!(matches!(
        validate_entry_size_and_visibility(&zero_size_private_entry, 0),
        Err(DownloadCatalogError::InvalidApproximateSize { .. })
    ));
}

#[test]
fn should_validate_approximate_memory_and_streaming_floor_boundaries() {
    for valid_memory in [1_u64, MAXIMUM_JAVASCRIPT_SAFE_INTEGER] {
        let memory_entry =
            entry_document_with(&[("approximate_memory_bytes", json!(valid_memory))]);
        assert!(validate_entry_memory_footprint(&memory_entry, 0).is_ok());
    }
    for invalid_memory in [0_u64, MAXIMUM_JAVASCRIPT_SAFE_INTEGER + 1] {
        let memory_entry =
            entry_document_with(&[("approximate_memory_bytes", json!(invalid_memory))]);
        assert!(matches!(
            validate_entry_memory_footprint(&memory_entry, 4),
            Err(DownloadCatalogError::InvalidApproximateMemory { entry_index: 4 })
        ));
    }
    for valid_floor in [1_u64, 8_000_000_000] {
        let floor_entry = entry_document_with(&[
            ("approximate_memory_bytes", json!(8_000_000_000_u64)),
            ("minimum_memory_bytes", json!(valid_floor)),
        ]);
        assert!(validate_entry_memory_footprint(&floor_entry, 0).is_ok());
    }
    for invalid_floor in [0_u64, 8_000_000_001] {
        let floor_entry = entry_document_with(&[
            ("approximate_memory_bytes", json!(8_000_000_000_u64)),
            ("minimum_memory_bytes", json!(invalid_floor)),
        ]);
        assert!(matches!(
            validate_entry_memory_footprint(&floor_entry, 3),
            Err(DownloadCatalogError::InvalidMinimumMemory { entry_index: 3 })
        ));
    }
}

#[test]
fn should_parse_capabilities_and_optional_upstream_license_boundaries() {
    let default_capabilities = parse_entry_capabilities(None, 0).expect("absent defaults");
    assert!(!default_capabilities.supports_reasoning && !default_capabilities.supports_vision);
    assert!(!default_capabilities.supports_tool_calls && !default_capabilities.supports_embeddings);
    assert_eq!(default_capabilities.context_window, None);
    assert_eq!(default_capabilities.max_output_tokens, None);

    let empty_capabilities: DownloadCatalogCapabilitiesDocument =
        serde_json::from_value(json!({})).expect("empty object deserializes");
    assert!(matches!(
        parse_entry_capabilities(Some(&empty_capabilities), 4),
        Err(DownloadCatalogError::InvalidCapabilities { entry_index: 4 })
    ));

    for single_badge_json in [
        json!({"supports_reasoning": true}),
        json!({"supports_vision": true}),
        json!({"supports_tool_calls": true}),
        json!({"context_window": 8192}),
        json!({"max_output_tokens": 4096}),
        json!({"supports_image_generation": true}),
        json!({"supports_embeddings": true}),
    ] {
        let badge_document: DownloadCatalogCapabilitiesDocument =
            serde_json::from_value(single_badge_json).expect("badge document deserializes");
        assert!(parse_entry_capabilities(Some(&badge_document), 0).is_ok());
    }

    assert_eq!(
        parse_optional_entry_upstream_license(&baseline_entry_document_unchanged(), 0).unwrap(),
        None
    );
    let whitespace_entry = entry_document_with(&[("upstream_license", json!(" "))]);
    assert_eq!(
        parse_optional_entry_upstream_license(&whitespace_entry, 0).unwrap(),
        None
    );

    let exact_bound_license = "l".repeat(MAXIMUM_UPSTREAM_LICENSE_BYTES);
    let bound_entry =
        entry_document_with(&[("upstream_license", json!(exact_bound_license.clone()))]);
    assert_eq!(
        parse_optional_entry_upstream_license(&bound_entry, 0).unwrap(),
        Some(exact_bound_license)
    );
    for invalid_license in [
        "l".repeat(MAXIMUM_UPSTREAM_LICENSE_BYTES + 1),
        "apache\n2.0".to_owned(),
    ] {
        let invalid_entry = entry_document_with(&[("upstream_license", json!(invalid_license))]);
        assert!(matches!(
            parse_optional_entry_upstream_license(&invalid_entry, 1),
            Err(DownloadCatalogError::InvalidUpstreamLicense { entry_index: 1 })
        ));
    }
}

#[test]
fn should_parse_complete_catalog_entries_and_preserve_error_precedence() {
    let complete_entry = entry_document_with(&[
        (
            "capabilities",
            json!({"supports_reasoning": true, "context_window": 8192}),
        ),
        ("upstream_license", json!("apache-2.0")),
        ("included_paths", json!(["LICENSE.md", "transformer/"])),
    ]);
    let parsed_entry = parse_catalog_entry(
        complete_entry,
        0,
        &mut empty_seen_identities(),
        &mut empty_get_started_role_names(),
    )
    .expect("a complete entry should parse");
    assert_eq!(
        parsed_entry.huggingface_id(),
        "astronomical-test/example-qwen"
    );
    assert_eq!(parsed_entry.model_id(), "example-qwen");
    assert_eq!(
        Some(parsed_entry.family()),
        DownloadCatalogFamily::named("qwen3_5")
    );
    assert_eq!(parsed_entry.role(), DownloadCatalogRole::Chat);
    assert!(parsed_entry.capabilities().supports_reasoning);
    assert_eq!(parsed_entry.capabilities().context_window, Some(8192));
    assert_eq!(parsed_entry.upstream_license(), Some("apache-2.0"));
    assert!(
        parsed_entry
            .download_path_selection()
            .includes("LICENSE.md")
    );

    let multi_invalid_entry = entry_document_with(&[
        ("huggingface_id", json!("single-component")),
        ("approximate_size_bytes", json!(0)),
        ("capabilities", json!({})),
    ]);
    assert!(matches!(
        parse_catalog_entry(
            multi_invalid_entry,
            0,
            &mut empty_seen_identities(),
            &mut empty_get_started_role_names()
        ),
        Err(DownloadCatalogError::InvalidHuggingFaceId { .. })
    ));

    let invalid_paths_entry = entry_document_with(&[("included_paths", json!(["../weights"]))]);
    assert!(matches!(
        parse_catalog_entry(
            invalid_paths_entry,
            9,
            &mut empty_seen_identities(),
            &mut empty_get_started_role_names()
        ),
        Err(DownloadCatalogError::InvalidIncludedPaths { entry_index: 9 })
    ));

    let mut retired_speed_entry = baseline_entry_document();
    retired_speed_entry["measured_speed"] = json!({"tokens_per_second": {}});
    let retired_speed_catalog =
        json!({"schema_version": 7, "entries": [retired_speed_entry]}).to_string();
    assert!(DownloadCatalog::parse_json(&retired_speed_catalog).is_err());
}
