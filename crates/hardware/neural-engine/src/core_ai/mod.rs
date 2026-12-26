//! Weak-linked macOS 27+ Apple `CoreAI.framework` runtime bindings (issue #3544):
//! ahead-of-time `.aimodelc` loading, persistent `AIModelCache` specialization,
//! `AIModel.bookmarkData` resolution, device SoC architecture queries, and
//! stateful `InferenceFunction` execution on the Apple Neural Engine.
//!
//! On macOS 14–26 and non-macOS targets, [`is_core_ai_available`] returns `false`
//! and [`device_architecture_name`] returns `None`, allowing model loaders to
//! fall back seamlessly to Core ML `.mlmodelc` bundles inside one universal
//! binary.

mod availability;
mod cache_policy;
mod error;
pub(crate) mod ffi;
mod function;
mod model;
mod native_calls;

pub use availability::{device_architecture_name, has_core_ai_neural_engine, is_core_ai_available};
pub use cache_policy::{CoreAiCachePolicy, CoreAiSpecializationConfig, delete_cached_bookmark};
pub use error::CoreAiError;
pub use function::{CoreAiFp16Input, CoreAiFp16Output, CoreAiFunction};
pub use model::{
    CoreAiFunctionDescriptor, CoreAiModel, CoreAiSpecializedModel, CoreAiTensorDescriptor,
};
