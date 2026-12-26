//! Generated declarations and shared dispatch helpers for `qwen-image-21`'s Metal kernels (#3536).

use mlx_bridge::{MlxArray, MlxDtype};
use runtime_integration::MlxRuntimeError;

include!(concat!(env!("OUT_DIR"), "/metal_kernels.rs"));

#[must_use]
pub(crate) fn is_supported_metal_activation_dtype(dtype: MlxDtype) -> bool {
    matches!(dtype, MlxDtype::BFloat16 | MlxDtype::Float32)
}

pub(crate) fn pop_metal_output(
    outputs: &mut Vec<MlxArray>,
    kernel_label: &'static str,
) -> Result<MlxArray, MlxRuntimeError> {
    outputs
        .pop()
        .ok_or_else(|| MlxRuntimeError::RuntimeOperation {
            operation: kernel_label,
            description: format!(
                "{kernel_label} Metal kernel returned fewer outputs than declared"
            ),
        })
}
