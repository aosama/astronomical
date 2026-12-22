//! Model catalog: REST endpoints and suggestions over `model-library`'s
//! catalog copy matching and projection.

mod catalog_endpoint;
mod catalog_suggestions;

#[cfg(test)]
mod catalog_load_attribution_tests;

pub(crate) use catalog_endpoint::library_catalog_routes;
pub use download_catalog::{
    DownloadCatalog, DownloadCatalogEntry, DownloadCatalogError, DownloadCatalogFamily,
    DownloadCatalogRole,
};
pub(crate) use download_catalog::{is_valid_huggingface_id, is_valid_immutable_revision};
pub(crate) use model_library::catalog::bundled_drafter;
pub(crate) use model_library::catalog::catalog_copy_match;
pub(crate) use model_library::catalog::{
    CatalogEntryProjection, project_catalog_entries, requestable_model_id_from_huggingface_id,
};
