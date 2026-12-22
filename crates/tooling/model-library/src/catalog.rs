//! Release catalog copy matching, bundled drafter lookup, and local readiness
//! projection over `download-catalog`.

pub mod bundled_drafter;
pub mod catalog_copy_match;
pub mod catalog_projection;

#[cfg(test)]
mod catalog_copy_match_tests;

pub use catalog_projection::{
    CatalogEntryProjection, project_catalog_entries, requestable_model_id_from_huggingface_id,
};
pub use download_catalog::{
    DownloadCatalog, DownloadCatalogCapabilities, DownloadCatalogEntry, DownloadCatalogError,
    DownloadCatalogFamily, DownloadCatalogRole, is_valid_huggingface_id,
    is_valid_immutable_revision,
};
