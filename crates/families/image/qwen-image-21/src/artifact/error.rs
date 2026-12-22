//! Typed, path-free rejections for Qwen-Image-2.1 artifact validation.
//!
//! Every message names the file or tensor that failed using artifact-relative names only, so
//! a rejection never leaks a local directory into a log or a REST response.

use crate::configuration::QwenImage21ConfigError;

image_generation::define_image_artifact_error! {
    pub enum QwenImage21ArtifactError (
        family: "Qwen-Image-2.1",
        config_error: QwenImage21ConfigError,
        tensor_dtype_message: "Qwen-Image-2.1 {component} tensor '{tensor_name}' must use the reviewed dtype"
    ) {
        #[error("malformed Qwen-Image-2.1 {component} shard index")]
        MalformedShardIndex {
            component: &'static str,
            #[source]
            source: serde_json::Error,
        },
        #[error(
            "Qwen-Image-2.1 {component} shard index references an unexpected shard name for '{tensor_name}'"
        )]
        UnexpectedShardName {
            component: &'static str,
            tensor_name: String,
            shard_file_name: String,
        },
        #[error("Qwen-Image-2.1 {component} shard index total_size disagrees with physical payload")]
        ShardIndexTotalSizeMismatch {
            component: &'static str,
            declared_bytes: u64,
            actual_bytes: u64,
        },
        #[error(
            "Qwen-Image-2.1 {component} profile for tensor '{tensor_name}' declares unsupported dtype '{declared_dtype}'"
        )]
        UnsupportedProfileDtype {
            component: &'static str,
            tensor_name: String,
            declared_dtype: String,
        },
    }
}
