//! Hugging Face model update detection, verification, reminder deferral
//! persistence, and REST controls.

pub(crate) mod checker;
pub(crate) mod endpoint;
pub(crate) mod managed_adoption;
pub(crate) mod reminder_store;
pub(crate) mod store;
#[cfg(test)]
mod test_support;

pub use checker::{
    ModelUpdateCheckSummary, ModelUpdateCheckTarget, check_installed_catalog_models_for_updates,
    keep_model_updates_checked,
};
pub(crate) use endpoint::{collect_available_model_updates, library_model_update_routes};
pub use store::{
    AvailableModelUpdate, ModelUpdateSource, ModelUpdateStore, StatusModelUpdateSummary,
    VerifiedRemoteRevision,
};
