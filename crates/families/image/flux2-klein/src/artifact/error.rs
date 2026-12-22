//! Why a FLUX.2 Klein artifact was refused. Displays never include a local path.

use super::super::Flux2KleinConfigError;

image_generation::define_image_artifact_error! {
    /// A bounded artifact rejection whose display never includes a local path.
    pub enum Flux2KleinArtifactError (
        family: "FLUX.2 Klein",
        config_error: Flux2KleinConfigError,
        tensor_dtype_message: "FLUX.2 Klein {component} tensor '{tensor_name}' must use BF16 storage"
    ) {
        #[error("FLUX.2 Klein LICENSE.md is not the Apache License 2.0 text")]
        InvalidLicense,
        #[error("malformed FLUX.2 Klein text shard index")]
        MalformedTextShardIndex(#[source] serde_json::Error),
        #[error("FLUX.2 Klein shard index contains an unsafe or unsupported shard name")]
        UnsupportedShardName { shard_file_name: String },
        #[error("FLUX.2 Klein text shard index and physical inventory disagree for '{tensor_name}'")]
        TextShardIndexDisagreement { tensor_name: String },
        #[error("FLUX.2 Klein text shard index total_size disagrees with physical tensor payload")]
        TextShardIndexTotalSizeMismatch {
            declared_bytes: u64,
            actual_bytes: u64,
        },
        #[error(
            "FLUX.2 Klein text shard index total_parameters disagrees with physical tensor geometry"
        )]
        TextShardIndexTotalParameterMismatch {
            declared_parameters: u64,
            actual_parameters: u64,
        },
        #[error(
            "FLUX.2 Klein {component} shard index and physical inventory disagree for '{tensor_name}'"
        )]
        ShardIndexDisagreement {
            component: &'static str,
            tensor_name: String,
        },
        #[error("FLUX.2 Klein shard index '{file_name}' declares an unsupported quantization")]
        UnsupportedQuantization { file_name: String },
        #[error(
            "FLUX.2 Klein {component} projection '{tensor_name}' is not packed as 4-bit affine with group size 64"
        )]
        QuantizedTensorPacking {
            component: &'static str,
            tensor_name: String,
        },
        #[error("FLUX.2 Klein aggregate tensor payload accounting overflowed")]
        PayloadAccountingOverflow,
    }
}
