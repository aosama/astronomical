mod dense_artifact;
pub mod dense_mtp_head_sidecar;
#[cfg(test)]
pub(crate) mod dense_mtp_head_test_support;

pub use dense_artifact::{
    Qwen35DenseArtifactValidationError, Qwen35DenseArtifactValidator, ValidatedQwen35DenseArtifact,
    declares_dense_qwen35,
};
pub use dense_mtp_head_sidecar::{
    DENSE_MTP_HEAD_CONFIG_FILE_NAME, DENSE_MTP_HEAD_FOLDER_NAME, DENSE_MTP_HEAD_FUSION_MODULE,
    DENSE_MTP_HEAD_LAYER_PREFIX, DENSE_MTP_HEAD_WEIGHTS_FILE_NAME, DenseMtpHeadSidecar,
    DenseMtpHeadSidecarError, MAXIMUM_DENSE_MTP_HEAD_CONFIG_BYTES, dense_mtp_head_tensor_profiles,
};
