use super::{SeenEntryIdentities, claim_former_identities};
use crate::download_catalog::{DownloadCatalog, DownloadCatalogError};

const VALID_REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

fn seen_with(huggingface_id: &str) -> SeenEntryIdentities {
    let mut seen_identities = SeenEntryIdentities::default();
    seen_identities
        .claim(huggingface_id, 0)
        .expect("the first name is free");
    seen_identities
}

fn catalog_json_with_entries(entries_json: &str) -> String {
    format!(r#"{{"schema_version": 7, "entries": [{entries_json}]}}"#)
}

fn entry_json(huggingface_id: &str, former_huggingface_ids_json: &str) -> String {
    format!(
        r#"{{"huggingface_id": "{huggingface_id}", "former_huggingface_ids": {former_huggingface_ids_json},
            "revision": "{VALID_REVISION}", "family": "qwen3_5", "approximate_size_bytes": 4000,
            "approximate_memory_bytes": 5000, "role": "chat", "public": true}}"#
    )
}

fn entry_json_with_retired_field(huggingface_id: &str, retired_field: &str) -> String {
    format!(
        r#"{{"huggingface_id": "{huggingface_id}", "{retired_field}": "A retired value",
            "revision": "{VALID_REVISION}", "family": "qwen3_5", "approximate_size_bytes": 4000,
            "approximate_memory_bytes": 5000, "role": "chat", "public": true}}"#
    )
}

#[test]
fn should_claim_former_names_that_no_entry_uses() {
    let mut seen_identities = seen_with("publisher/Model-4bit-vision");

    let claimed = claim_former_identities(
        &["publisher/Model-4bit".to_owned()],
        0,
        &mut seen_identities,
    );

    assert!(claimed.is_ok());
}

#[test]
fn should_accept_an_entry_without_former_names() {
    let mut seen_identities = seen_with("publisher/Model-4bit-vision");

    assert!(claim_former_identities(&[], 0, &mut seen_identities).is_ok());
}

#[test]
fn should_reject_a_former_name_that_is_not_a_hugging_face_identity() {
    let mut seen_identities = seen_with("publisher/Model-4bit-vision");

    let claimed = claim_former_identities(&["no-slash".to_owned()], 3, &mut seen_identities);

    assert!(matches!(
        claimed,
        Err(DownloadCatalogError::InvalidFormerHuggingFaceId { entry_index: 3 })
    ));
}

#[test]
fn should_reject_a_former_name_equal_to_the_current_name_ignoring_case() {
    let mut seen_identities = seen_with("publisher/Model-4bit-vision");

    let claimed = claim_former_identities(
        &["Publisher/model-4bit-VISION".to_owned()],
        0,
        &mut seen_identities,
    );

    assert!(matches!(
        claimed,
        Err(DownloadCatalogError::DuplicateHuggingFaceId)
    ));
}

/// A former name that another entry uses as its own name would send an old
/// copy to two rows, so the catalog refuses it whichever entry comes first.
#[test]
fn should_reject_a_catalog_where_a_former_name_is_another_entrys_name() {
    let catalog_json = catalog_json_with_entries(&format!(
        "{}, {}",
        entry_json("publisher/Model-4bit-vision", r#"["publisher/Model-4bit"]"#),
        entry_json("publisher/Model-4bit", "[]"),
    ));

    let parsed = DownloadCatalog::parse_json(&catalog_json);

    assert!(matches!(
        parsed,
        Err(DownloadCatalogError::DuplicateHuggingFaceId)
    ));
}

#[test]
fn should_list_the_current_name_first_then_the_former_names() {
    let catalog_json = catalog_json_with_entries(&entry_json(
        "publisher/Model-4bit-vision",
        r#"["publisher/Model-4bit"]"#,
    ));

    let catalog = DownloadCatalog::parse_json(&catalog_json).expect("the catalog is valid");
    let entry_names = catalog.entries()[0].huggingface_ids().collect::<Vec<_>>();

    assert_eq!(
        entry_names,
        ["publisher/Model-4bit-vision", "publisher/Model-4bit"]
    );
}

/// The model ID is the only name a person sees: the leaf of the Hugging Face
/// identity, which is also the folder discovery publishes a downloaded copy
/// under.
#[test]
fn should_name_an_entry_by_the_leaf_of_its_hugging_face_identity() {
    let catalog_json = catalog_json_with_entries(&entry_json(
        "example-organization/Example-9B-MLX-6bit-vision",
        "[]",
    ));

    let catalog = DownloadCatalog::parse_json(&catalog_json).expect("the catalog is valid");

    assert_eq!(
        catalog.entries()[0].model_id(),
        "Example-9B-MLX-6bit-vision"
    );
}

/// The model ID is the only name people see, so two organizations publishing
/// one repository name would be two models no one could tell apart. Case is
/// ignored because the folders they download into would collide on a Mac.
#[test]
fn should_reject_a_model_id_an_earlier_entry_already_uses_ignoring_case() {
    for later_huggingface_id in [
        "second-organization/Example-9B",
        "second-organization/example-9b",
    ] {
        let catalog_json = catalog_json_with_entries(&format!(
            "{}, {}",
            entry_json("first-organization/Example-9B", "[]"),
            entry_json(later_huggingface_id, "[]"),
        ));

        let parsed = DownloadCatalog::parse_json(&catalog_json);

        assert!(
            matches!(
                parsed,
                Err(DownloadCatalogError::DuplicateModelId { entry_index: 1 })
            ),
            "{later_huggingface_id} must collide with first-organization/Example-9B: {parsed:?}"
        );
    }
}

#[test]
fn should_accept_model_ids_that_differ_only_after_a_shared_prefix() {
    let catalog_json = catalog_json_with_entries(&format!(
        "{}, {}",
        entry_json("example-organization/Example-9B", "[]"),
        entry_json("example-organization/Example-9B-vision", "[]"),
    ));

    let catalog = DownloadCatalog::parse_json(&catalog_json).expect("distinct model IDs parse");
    let model_ids: Vec<&str> = catalog
        .entries()
        .iter()
        .map(crate::DownloadCatalogEntry::model_id)
        .collect();

    assert_eq!(model_ids, ["Example-9B", "Example-9B-vision"]);
}

/// The names, prose and quantization label this catalog used to carry are gone
/// from its schema; the parser refuses unknown fields, so a catalog still
/// carrying one fails loudly instead of silently showing text nowhere.
#[test]
fn should_reject_each_retired_field() {
    for retired_field in [
        "display_name",
        "short_name",
        "version_label",
        "summary",
        "description",
        "quantization_label",
    ] {
        let catalog_json = catalog_json_with_entries(&entry_json_with_retired_field(
            "example-organization/Example-9B",
            retired_field,
        ));

        assert!(
            matches!(
                DownloadCatalog::parse_json(&catalog_json),
                Err(DownloadCatalogError::Parse(_))
            ),
            "{retired_field} must be refused"
        );
    }
}

/// Every model the release ships must keep a distinct name; this reads the
/// bundled catalog itself rather than a fixture.
#[test]
fn should_give_every_bundled_catalog_model_a_distinct_model_id() {
    let bundled_catalog = DownloadCatalog::load_bundled().expect("the bundled catalog parses");

    let mut model_ids: Vec<String> = bundled_catalog
        .entries()
        .iter()
        .map(|catalog_entry| catalog_entry.model_id().to_ascii_lowercase())
        .collect();
    let model_count = model_ids.len();
    model_ids.sort();
    model_ids.dedup();

    assert!(model_count > 0);
    assert_eq!(model_ids.len(), model_count);
}
