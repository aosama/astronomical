//! Shape and range checks every VAE component runs before it builds graph work,
//! backed by `image_generation::mlx_vae_primitives`.

pub(super) use image_generation::mlx_vae_primitives::{
    dimension_as_i32 as as_i32, validate_tensor_shape as validate_shape,
};
