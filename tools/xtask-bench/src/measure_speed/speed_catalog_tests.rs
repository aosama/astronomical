use super::{CatalogIdentity, CatalogSize, catalog_identity, catalog_size};

#[test]
fn should_read_a_catalog_entrys_repository_and_revision() {
    let catalog_text = r#"{
        "entries": [
            {"huggingface_id": "prism-ml/Ternary-Bonsai-2-4B-mlx-2bit", "revision": "abc"}
        ]
    }"#;

    assert_eq!(
        catalog_identity(catalog_text, "Ternary-Bonsai-2-4B-mlx-2bit"),
        Some(CatalogIdentity {
            huggingface_id: "prism-ml/Ternary-Bonsai-2-4B-mlx-2bit".to_owned(),
            revision: Some("abc".to_owned()),
        })
    );
    assert_eq!(catalog_identity(catalog_text, "missing"), None);
    assert_eq!(catalog_identity("not json", "missing"), None);
}

#[test]
fn should_leave_the_revision_absent_when_the_entry_names_none() {
    let catalog_text = r#"{"entries": [{"huggingface_id": "publisher/Model"}]}"#;

    assert_eq!(
        catalog_identity(catalog_text, "Model"),
        Some(CatalogIdentity {
            huggingface_id: "publisher/Model".to_owned(),
            revision: None,
        })
    );
}

#[test]
fn should_read_a_models_size_on_disk_and_memory_and_nothing_when_either_is_missing() {
    let catalog_text = r#"{"entries": [
        {"huggingface_id": "publisher/Sized", "approximate_size_bytes": 24618514377, "approximate_memory_bytes": 25748620290},
        {"huggingface_id": "publisher/No-Memory", "approximate_size_bytes": 5},
        {"huggingface_id": "publisher/No-Disk", "approximate_memory_bytes": 5}
    ]}"#;

    assert_eq!(
        catalog_size(catalog_text, "Sized"),
        Some(CatalogSize {
            size_on_disk_bytes: 24_618_514_377,
            memory_needed_bytes: 25_748_620_290,
        })
    );
    for unsized_model_id in ["No-Memory", "No-Disk", "missing"] {
        assert_eq!(catalog_size(catalog_text, unsized_model_id), None);
    }
    assert_eq!(catalog_size("not json", "Sized"), None);
}
