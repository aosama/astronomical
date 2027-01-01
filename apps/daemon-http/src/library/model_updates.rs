//! Hugging Face model update detection, verification, reminder deferral
//! persistence, and REST controls over `model-library`'s durable update store.

pub mod checker;
pub mod endpoint;
#[cfg(test)]
mod managed_adoption_tests;

pub use checker::{
    ModelUpdateCheckSummary, ModelUpdateCheckTarget, check_installed_catalog_models_for_updates,
    keep_model_updates_checked,
};
pub use endpoint::{collect_available_model_updates, library_model_update_routes};
#[cfg(test)]
pub use model_library::model_updates::test_support;
pub use model_library::model_updates::{
    AvailableModelUpdate, ModelUpdateSource, ModelUpdateStore, StatusModelUpdateSummary,
    VerifiedRemoteRevision,
};
pub use model_library::model_updates::{managed_adoption, store};
