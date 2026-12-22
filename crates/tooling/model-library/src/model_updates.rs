//! Durable model-update state, reminder deferrals, and managed-copy adoption.

pub mod managed_adoption;
pub mod reminder_store;
pub mod store;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;

pub use store::{
    AvailableModelUpdate, ModelUpdateSource, ModelUpdateStore, StatusModelUpdateSummary,
    VerifiedRemoteRevision,
};
