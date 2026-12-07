//! Folder resolution for the Library's Show in Finder control. Only the pure
//! resolution is exercised here, so no test ever opens a Finder window.

use std::path::PathBuf;

use super::{
    LibraryRevealRefusal, LibraryRevealRequest, discovered_folder_for_request,
    find_matching_projection, ready_model_folder, request_names_an_identity,
};
use crate::DownloadCatalog;
use crate::library::CatalogEntryProjection;
use crate::library::discovered_model_test_support::discovered_chat_model;

const SINGLE_ENTRY_CATALOG_JSON: &str = r#"{
    "schema_version": 5,
    "entries": [{
        "huggingface_id": "astronomical-test/example-qwen",
        "revision": "0123456789abcdef0123456789abcdef01234567",
        "family": "qwen3_5",
        "approximate_size_bytes": 4000000000,
        "approximate_memory_bytes": 5000000000,
        "role": "chat",
        "public": true
    }]
}"#;

fn example_catalog() -> DownloadCatalog {
    DownloadCatalog::parse_json(SINGLE_ENTRY_CATALOG_JSON)
        .expect("the example catalog should parse")
}

fn projection_of<'catalog>(
    download_catalog: &'catalog DownloadCatalog,
    ready_on_this_mac: bool,
    discovered_model_directory: Option<&str>,
) -> CatalogEntryProjection<'catalog> {
    let catalog_entry = &download_catalog.entries()[0];
    CatalogEntryProjection {
        catalog_entry,
        ready_on_this_mac,
        served_on_this_mac: ready_on_this_mac,
        discovered_model_directory: discovered_model_directory.map(str::to_owned),
        requestable_model_id: None,
        download_state: None,
        capabilities: catalog_entry.capabilities().clone(),
    }
}

#[test]
fn should_refuse_an_identity_that_is_not_in_the_catalog() {
    assert_eq!(
        ready_model_folder(None, Some(PathBuf::from("/library/unknown")), None),
        Err(LibraryRevealRefusal::UnknownModel)
    );
}

#[test]
fn should_refuse_a_catalog_model_that_is_not_on_this_mac() {
    let download_catalog = example_catalog();
    let not_downloaded = projection_of(&download_catalog, false, None);
    assert_eq!(
        ready_model_folder(
            Some(&not_downloaded),
            Some(PathBuf::from("/library/example")),
            None
        ),
        Err(LibraryRevealRefusal::NotOnThisMac),
        "a model that is not ready must not reveal its would-be download folder"
    );
}

/// A hand copy the Library has not verified is still on this Mac, so Show in
/// Finder opens the folder the engine serves it from.
#[test]
fn should_reveal_the_folder_of_a_served_copy_that_is_not_ready() {
    let download_catalog = example_catalog();
    let mut served_copy = projection_of(
        &download_catalog,
        false,
        Some("/models/example-org/example-qwen"),
    );
    served_copy.served_on_this_mac = true;
    assert_eq!(
        ready_model_folder(
            Some(&served_copy),
            Some(PathBuf::from("/library/example")),
            None
        ),
        Ok(PathBuf::from("/models/example-org/example-qwen"))
    );
}

#[test]
fn should_reveal_the_folder_discovery_found_before_the_download_folder() {
    let download_catalog = example_catalog();
    let discovered = projection_of(&download_catalog, true, Some("/models/example-qwen"));
    assert_eq!(
        ready_model_folder(
            Some(&discovered),
            Some(PathBuf::from("/library/example")),
            None
        ),
        Ok(PathBuf::from("/models/example-qwen"))
    );
}

#[test]
fn should_reveal_the_published_download_folder_for_a_model_ready_only_by_download() {
    let download_catalog = example_catalog();
    let downloaded = projection_of(&download_catalog, true, None);
    assert_eq!(
        ready_model_folder(
            Some(&downloaded),
            Some(PathBuf::from("/library/example")),
            None
        ),
        Ok(PathBuf::from("/library/example"))
    );
    assert_eq!(
        ready_model_folder(Some(&downloaded), None, None),
        Err(LibraryRevealRefusal::NotOnThisMac),
        "without a download coordinator there is no published folder to reveal"
    );
}

/// The catalog does not know a hand-copied folder, but discovery does, so the
/// page can still reveal it: "always" means every model the engine serves.
#[test]
fn should_reveal_a_folder_discovery_found_for_an_identity_the_catalog_does_not_know() {
    assert_eq!(
        ready_model_folder(None, None, Some(PathBuf::from("/models/hand-copied"))),
        Ok(PathBuf::from("/models/hand-copied"))
    );
}

/// A catalog model the download state calls absent is still on this Mac when
/// discovery found its folder, and the folder is the one worth revealing.
#[test]
fn should_reveal_a_discovered_folder_even_when_the_catalog_model_is_not_on_this_mac() {
    let download_catalog = example_catalog();
    let not_downloaded = projection_of(&download_catalog, false, None);
    assert_eq!(
        ready_model_folder(
            Some(&not_downloaded),
            Some(PathBuf::from("/library/example")),
            Some(PathBuf::from("/models/hand-copied")),
        ),
        Ok(PathBuf::from("/models/hand-copied"))
    );
}

#[test]
fn should_refuse_a_request_that_names_no_or_blank_identity() {
    for empty_request in [
        LibraryRevealRequest {
            huggingface_id: None,
            model_id: None,
        },
        LibraryRevealRequest {
            huggingface_id: Some(String::new()),
            model_id: None,
        },
        LibraryRevealRequest {
            huggingface_id: None,
            model_id: Some("   ".to_owned()),
        },
        LibraryRevealRequest {
            huggingface_id: Some("  ".to_owned()),
            model_id: Some(String::new()),
        },
    ] {
        assert!(!request_names_an_identity(&empty_request));
    }
    assert!(request_names_an_identity(&LibraryRevealRequest {
        huggingface_id: None,
        model_id: Some("example-qwen".to_owned()),
    }));
    assert!(request_names_an_identity(&LibraryRevealRequest {
        huggingface_id: Some("astronomical-test/example-qwen".to_owned()),
        model_id: None,
    }));
}

/// Discovery answers by either identity the page lists a model under, so a
/// row reveals by the model ID and a catalog row reveals by its Hugging Face
/// identity, preferring an explicit model ID over an earlier provider match,
/// and an identity nothing matches reveals nothing.
#[test]
fn should_match_a_discovered_folder_by_model_id_or_by_huggingface_identity() {
    let discovered_models = vec![
        discovered_chat_model(
            "earlier-provider-model",
            Some("astronomical-test/example-qwen"),
            "0123456789abcdef0123456789abcdef01234567",
            "/models/astronomical-test/earlier-provider-model",
        ),
        discovered_chat_model(
            "example-qwen",
            Some("astronomical-test/other-qwen"),
            "0123456789abcdef0123456789abcdef01234567",
            "/models/astronomical-test/example-qwen",
        ),
    ];
    let by_model_id = LibraryRevealRequest {
        huggingface_id: None,
        model_id: Some("example-qwen".to_owned()),
    };
    assert_eq!(
        discovered_folder_for_request(&discovered_models, &by_model_id),
        Some(PathBuf::from("/models/astronomical-test/example-qwen"))
    );
    let by_both_prefers_model_id = LibraryRevealRequest {
        huggingface_id: Some("astronomical-test/example-qwen".to_owned()),
        model_id: Some("example-qwen".to_owned()),
    };
    assert_eq!(
        discovered_folder_for_request(&discovered_models, &by_both_prefers_model_id),
        Some(PathBuf::from("/models/astronomical-test/example-qwen"))
    );
    let by_huggingface_identity = LibraryRevealRequest {
        huggingface_id: Some("astronomical-test/example-qwen".to_owned()),
        model_id: None,
    };
    assert_eq!(
        discovered_folder_for_request(&discovered_models, &by_huggingface_identity),
        Some(PathBuf::from(
            "/models/astronomical-test/earlier-provider-model"
        ))
    );
    let unknown_identity = LibraryRevealRequest {
        huggingface_id: None,
        model_id: Some("no-such-model".to_owned()),
    };
    assert_eq!(
        discovered_folder_for_request(&discovered_models, &unknown_identity),
        None
    );
}

#[test]
fn should_match_a_catalog_projection_by_huggingface_id_or_requestable_model_id() {
    let download_catalog = example_catalog();
    let mut published_projection = projection_of(&download_catalog, true, None);
    published_projection.requestable_model_id = Some("example-qwen".to_owned());
    let projections = [published_projection];

    let by_model_id = LibraryRevealRequest {
        huggingface_id: None,
        model_id: Some("example-qwen".to_owned()),
    };
    assert!(find_matching_projection(&projections, &by_model_id).is_some());

    let by_huggingface_id = LibraryRevealRequest {
        huggingface_id: Some("astronomical-test/example-qwen".to_owned()),
        model_id: None,
    };
    assert!(find_matching_projection(&projections, &by_huggingface_id).is_some());

    let by_unknown_id = LibraryRevealRequest {
        huggingface_id: None,
        model_id: Some("other-model".to_owned()),
    };
    assert!(find_matching_projection(&projections, &by_unknown_id).is_none());
}
