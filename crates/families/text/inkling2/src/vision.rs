//! The Inkling 2 vision path: a picture becomes rows the language model
//! reads in place of its image tokens, one row per region of the picture.
//!
//! - `image_processor`: the picture decoded, blended, budgeted and tiled
//!   on the CPU into the sub-patch rows the tower reads. No MLX.
//! - `picture_geometry`: where each sub-patch sits, as the position-table
//!   samples and rotation tables built once per picture.
//! - `picture_embedding`, `vision_encoder_layer`, `tower_parts`: the
//!   tower's components, each loading its own tensors.
//! - `vision_tower`: the components assembled, a picture to its rows.
//! - `visual_row_injection`: those rows put in place of image tokens.

mod image_processor;
#[cfg(feature = "direct-mlx")]
mod picture_embedding;
#[cfg(feature = "direct-mlx")]
mod picture_geometry;
#[cfg(feature = "direct-mlx")]
mod tower_parts;
#[cfg(feature = "direct-mlx")]
mod vision_encoder_layer;
#[cfg(feature = "direct-mlx")]
mod vision_tower;
#[cfg(feature = "direct-mlx")]
mod visual_row_injection;

pub use image_processor::PictureTiling;
pub(crate) use image_processor::{Inkling2ImageProcessor, Inkling2PictureRefusal};
#[cfg(feature = "direct-mlx")]
pub(crate) use vision_tower::VisionTower;
#[cfg(feature = "direct-mlx")]
pub(crate) use visual_row_injection::{PictureRowCursor, with_picture_rows};

#[cfg(test)]
pub(crate) mod vision_test_support;
