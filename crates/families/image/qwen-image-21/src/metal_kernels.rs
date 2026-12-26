//! Generated declarations for `qwen-image-21`'s Metal kernels (#3536).

pub(crate) use image_generation::mlx_vae_primitives::{
    is_supported_metal_activation_dtype, pop_metal_output,
};

include!(concat!(env!("OUT_DIR"), "/metal_kernels.rs"));
