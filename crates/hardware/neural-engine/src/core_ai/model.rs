//! Safe Rust owner of a loaded or specialized macOS 27+ `CoreAI` `AIModel`.

use std::ffi::c_void;
use std::path::Path;
use std::ptr::NonNull;

use serde::{Deserialize, Serialize};

use super::cache_policy::{CoreAiCachePolicy, CoreAiSpecializationConfig};
use super::error::CoreAiError;
use super::function::CoreAiFunction;
use super::native_calls::{
    load_function_handle, load_model_handle, read_function_descriptor_json,
    read_model_function_names_json, release_model_handle, resolve_bookmark_handle,
    specialize_model_handle,
};

/// Metadata describing one input, state, or output tensor of a `CoreAI` function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreAiTensorDescriptor {
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub scalar_type: Option<String>,
    #[serde(default)]
    pub shape: Vec<isize>,
    #[serde(default)]
    pub has_dynamic_shape: bool,
}

/// Metadata describing one named `InferenceFunction` inside an `AIModel`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreAiFunctionDescriptor {
    pub name: String,
    pub inputs: Vec<CoreAiTensorDescriptor>,
    pub states: Vec<CoreAiTensorDescriptor>,
    pub outputs: Vec<CoreAiTensorDescriptor>,
}

/// Result of specializing a portable `.aimodel` into `AIModelCache`: the
/// ready-to-run [`CoreAiModel`] plus its persistent `AIModel.bookmarkData`
/// token for instant subsequent loads via [`CoreAiModel::from_bookmark`].
pub struct CoreAiSpecializedModel {
    pub model: CoreAiModel,
    pub bookmark_data: Vec<u8>,
}

/// Loaded `CoreAI.AIModel` backed by either an ahead-of-time `.aimodelc` bundle
/// or a persistently cached `.aimodel` specialization.
pub struct CoreAiModel {
    native_handle: NonNull<c_void>,
}

// `CoreAI.AIModel` conforms to `Swift.Sendable` and `Swift.Sync`-equivalent
// value semantics across threads.
#[allow(unsafe_code)]
unsafe impl Send for CoreAiModel {}
#[allow(unsafe_code)]
unsafe impl Sync for CoreAiModel {}

impl CoreAiModel {
    /// Loads a pre-compiled `.aimodelc` (or portable `.aimodel`) directly from
    /// disk with `SpecializationOptions(preferredComputeUnitKind: .neuralEngine)`.
    pub fn load_from_path(
        model_path: &Path,
        prefer_neural_engine: bool,
    ) -> Result<Self, CoreAiError> {
        let native_handle = load_model_handle(model_path, prefer_neural_engine)?;
        Ok(Self { native_handle })
    }

    /// Specializes a portable `.aimodel` into `AIModelCache` (defaulting to
    /// `AIModelCache.Policy.persistent` and `.neuralEngine`) and returns both
    /// the loaded model and its opaque `bookmarkData` bytes.
    pub fn specialize_persistent(
        model_path: &Path,
        config: &CoreAiSpecializationConfig,
    ) -> Result<CoreAiSpecializedModel, CoreAiError> {
        let is_persistent = config.cache_policy == CoreAiCachePolicy::Persistent;
        let (native_handle, bookmark_data) = specialize_model_handle(
            model_path,
            config.app_group_identifier.as_deref(),
            is_persistent,
            config.prefer_neural_engine,
        )?;
        Ok(CoreAiSpecializedModel {
            model: Self { native_handle },
            bookmark_data,
        })
    }

    /// Resolves a previously specialized `AIModel` directly from its
    /// `AIModel.bookmarkData` bytes with zero compilation overhead.
    pub fn from_bookmark(bookmark_data: &[u8]) -> Result<Self, CoreAiError> {
        let native_handle = resolve_bookmark_handle(bookmark_data)?;
        Ok(Self { native_handle })
    }

    /// Lists all `InferenceFunction` names compiled into this `AIModel`.
    pub fn function_names(&self) -> Result<Vec<String>, CoreAiError> {
        let raw_json = read_model_function_names_json(self.native_handle)?;
        serde_json::from_str(&raw_json)
            .map_err(|error| CoreAiError::MetadataDecode(error.to_string()))
    }

    /// Returns the input, state, and output tensor descriptors for `function_name`.
    pub fn function_descriptor(
        &self,
        function_name: &str,
    ) -> Result<CoreAiFunctionDescriptor, CoreAiError> {
        let raw_json = read_function_descriptor_json(self.native_handle, function_name)?;
        serde_json::from_str(&raw_json)
            .map_err(|error| CoreAiError::MetadataDecode(error.to_string()))
    }

    /// Loads `function_name` for execution, allocating any declared persistent
    /// state tensors zero-initialized in 64-byte-aligned memory.
    pub fn load_function(&self, function_name: &str) -> Result<CoreAiFunction, CoreAiError> {
        let function_handle = load_function_handle(self.native_handle, function_name)?;
        Ok(CoreAiFunction::from_native_handle(function_handle))
    }
}

impl Drop for CoreAiModel {
    fn drop(&mut self) {
        release_model_handle(self.native_handle);
    }
}

#[cfg(test)]
#[path = "core_ai_tests.rs"]
mod tests;
