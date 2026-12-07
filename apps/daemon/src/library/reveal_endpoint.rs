//! Reveals a downloaded model's folder in Finder.
//!
//! The page sends only a model identity — the catalog's Hugging Face identity
//! or the engine's model ID — and the daemon resolves the folder from its own
//! discovery and download state, so the request can never name a path of its
//! choosing. Discovery answers for every model the engine serves, including
//! ones the catalog does not know: a hand-copied folder reveals too.

use std::path::PathBuf;

use axum::{Json, Router, extract::State, http::StatusCode, routing::post};
use serde::Deserialize;

use config::DiscoveredModel;

use crate::application::ApplicationState;
use crate::library::{CatalogEntryProjection, project_catalog_entries};
use crate::rest::finder_reveal::reveal_path_in_finder;

pub(crate) fn library_reveal_routes() -> Router<ApplicationState> {
    // Opening Finder on a local folder answers only this instance's own page.
    Router::new()
        .route("/v1/library/reveal", post(reveal_library_model))
        .route_layer(axum::middleware::from_fn(
            crate::rest::loopback_browser_guard::refuse_foreign_browser_requests,
        ))
}

/// The identities a reveal request may name. At least one must be present;
/// discovery is tried against either, so a page row can reveal by whichever
/// identity it lists the model under.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LibraryRevealRequest {
    huggingface_id: Option<String>,
    model_id: Option<String>,
}

/// Why a reveal was refused before Finder was asked to do anything.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum LibraryRevealRefusal {
    /// The request named no identity at all.
    MissingIdentity,
    /// The identity is unknown to the catalog and to discovery.
    UnknownModel,
    /// The model is in the catalog but has no folder on this Mac yet.
    NotOnThisMac,
}

impl LibraryRevealRefusal {
    const fn status_code(&self) -> StatusCode {
        match self {
            Self::MissingIdentity => StatusCode::BAD_REQUEST,
            Self::UnknownModel => StatusCode::NOT_FOUND,
            Self::NotOnThisMac => StatusCode::CONFLICT,
        }
    }
}

async fn reveal_library_model(
    State(application_state): State<ApplicationState>,
    Json(reveal_request): Json<LibraryRevealRequest>,
) -> StatusCode {
    match resolve_library_model_folder(&application_state, &reveal_request).await {
        Ok(model_folder) => reveal_path_in_finder(&model_folder).await,
        Err(reveal_refusal) => reveal_refusal.status_code(),
    }
}

/// Joins the catalog with discovery and download state exactly as the catalog
/// endpoint does, and adds discovery's own answer for identities the catalog
/// does not know, so every model the page lists can be revealed.
async fn resolve_library_model_folder(
    application_state: &ApplicationState,
    reveal_request: &LibraryRevealRequest,
) -> Result<PathBuf, LibraryRevealRefusal> {
    if !request_names_an_identity(reveal_request) {
        return Err(LibraryRevealRefusal::MissingIdentity);
    }
    let discovered_models = application_state.discovered_models_snapshot();
    let discovered_folder = discovered_folder_for_request(&discovered_models, reveal_request);
    let validated_publications = match application_state.library_download_coordinator.as_ref() {
        Some(download_coordinator) => download_coordinator.validated_publications_snapshot().await,
        None => Default::default(),
    };
    let projections = project_catalog_entries(
        &application_state.download_catalog,
        &discovered_models,
        &validated_publications,
        None,
    );
    let matching_projection = find_matching_projection(&projections, reveal_request);
    // The published folder is resolved from the catalog's own identity, never
    // the text the request carried, so only a catalog entry's folder can be
    // revealed.
    let published_download_folder = match (
        matching_projection,
        application_state.library_download_coordinator.as_ref(),
    ) {
        (Some(projection), Some(download_coordinator)) => Some(
            download_coordinator.destination_directory(projection.catalog_entry.huggingface_id()),
        ),
        _ => None,
    };
    ready_model_folder(
        matching_projection,
        published_download_folder,
        discovered_folder,
    )
}

fn non_empty_identity(raw_identity: Option<&str>) -> Option<&str> {
    match raw_identity {
        Some(identity) if !identity.trim().is_empty() => Some(identity),
        _ => None,
    }
}

/// Whether the request carries at least one non-blank identity the daemon can
/// resolve.
fn request_names_an_identity(reveal_request: &LibraryRevealRequest) -> bool {
    non_empty_identity(reveal_request.huggingface_id.as_deref()).is_some()
        || non_empty_identity(reveal_request.model_id.as_deref()).is_some()
}

/// Finds the catalog projection matching the request's Hugging Face identity
/// (primary or alias) or a served/published model's requestable `model_id`.
fn find_matching_projection<'projections, 'catalog>(
    projections: &'projections [CatalogEntryProjection<'catalog>],
    reveal_request: &LibraryRevealRequest,
) -> Option<&'projections CatalogEntryProjection<'catalog>> {
    if let Some(huggingface_id) = non_empty_identity(reveal_request.huggingface_id.as_deref()) {
        for projection in projections {
            for candidate_id in projection.catalog_entry.huggingface_ids() {
                if candidate_id == huggingface_id {
                    return Some(projection);
                }
            }
        }
    }
    if let Some(model_id) = non_empty_identity(reveal_request.model_id.as_deref()) {
        for projection in projections {
            if projection.requestable_model_id.as_deref() == Some(model_id) {
                return Some(projection);
            }
        }
    }
    None
}

/// The folder discovery found for the identity the request named, preferring
/// the engine's exact `model_id` before falling back to the catalog's Hugging
/// Face identity so slice order cannot shadow an explicit `model_id`.
/// Discovery is the truth of where a model lives on this Mac, so it also
/// answers for models the catalog does not know at all.
fn discovered_folder_for_request(
    discovered_models: &[DiscoveredModel],
    reveal_request: &LibraryRevealRequest,
) -> Option<PathBuf> {
    if let Some(model_id) = non_empty_identity(reveal_request.model_id.as_deref()) {
        for discovered_model in discovered_models {
            if discovered_model.model_id == model_id {
                return Some(discovered_model.model_directory.clone());
            }
        }
    }
    if let Some(huggingface_id) = non_empty_identity(reveal_request.huggingface_id.as_deref()) {
        for discovered_model in discovered_models {
            if discovered_model.provider_model_id.as_deref() == Some(huggingface_id) {
                return Some(discovered_model.model_directory.clone());
            }
        }
    }
    None
}

/// Discovery is the truth of where the model lives on this Mac: a discovered
/// folder reveals first. A model ready only through a validated download
/// reveals its published folder; anything else is refused.
pub(crate) fn ready_model_folder(
    matching_projection: Option<&CatalogEntryProjection<'_>>,
    published_download_folder: Option<PathBuf>,
    discovered_folder: Option<PathBuf>,
) -> Result<PathBuf, LibraryRevealRefusal> {
    let resolved_discovered_folder = match discovered_folder {
        Some(folder) => Some(folder),
        None => projection_discovered_folder(matching_projection),
    };
    if let Some(folder) = resolved_discovered_folder {
        return Ok(folder);
    }
    let projection = matching_projection.ok_or(LibraryRevealRefusal::UnknownModel)?;
    if !is_on_this_mac(projection) {
        return Err(LibraryRevealRefusal::NotOnThisMac);
    }
    published_download_folder.ok_or(LibraryRevealRefusal::NotOnThisMac)
}

/// The folder the catalog's own join with discovery found, the same folder a
/// catalog row shows as the model's home on this Mac.
fn projection_discovered_folder(
    matching_projection: Option<&CatalogEntryProjection<'_>>,
) -> Option<PathBuf> {
    match matching_projection {
        Some(projection) => projection
            .discovered_model_directory
            .as_deref()
            .map(PathBuf::from),
        None => None,
    }
}

/// Whether the engine has the model at all: ready at the catalog's revision,
/// or served from another copy.
fn is_on_this_mac(projection: &CatalogEntryProjection<'_>) -> bool {
    projection.ready_on_this_mac || projection.served_on_this_mac
}

#[cfg(test)]
#[path = "reveal_endpoint_tests.rs"]
mod reveal_endpoint_tests;
