//! Core ML model documents written directly from Rust, each one a function from
//! weights to bytes, all in the ML Program format. Serving uses `projection` and
//! `mlp`; `rotated_mlp` belongs to the ternary research.

pub mod ane_preflight;
pub mod attention_in;
pub mod contraction_split;
pub mod decoder_layer;
pub mod dflash_drafter;
pub mod gated_delta_chunked;
pub mod gated_delta_layout;
pub mod gated_delta_masks;
pub mod gated_delta_step;
pub mod lut4_quantization;
pub mod mil_graph;
pub mod mil_graph_attention;
pub mod mil_graph_compression;
pub mod mil_graph_operations;
pub mod mil_graph_quantization;
pub mod mil_graph_shapes;
mod mil_graph_slicing;
pub mod mil_graph_state_operations;
pub mod mil_multi_function;
mod mil_operations;
pub mod mixer_out;
pub mod mlp;
pub mod mlp_stages;
pub mod model_interface;
pub mod package_layout;
pub mod projection;
pub mod rotated_mlp;
pub mod shared_expert;
#[cfg(all(test, target_os = "macos"))]
pub(crate) mod test_support;
pub mod vision_tower;
pub mod vision_tower_attention;
mod vision_tower_flash_attention;
pub mod vision_tower_projection;
mod vision_tower_validation;
pub mod vision_tower_weights;
pub mod vocabulary_head;
pub mod w8a8_linear_projection;
