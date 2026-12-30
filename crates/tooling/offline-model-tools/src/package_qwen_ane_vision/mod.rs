//! `cargo xtask package-qwen-ane-vision --source DIRECTORY --output DIRECTORY`
//!
//! Converts a multimodal Qwen3.5 / Qwen4 checkpoint into a pre-baked hybrid
//! GPU + Apple Neural Engine model directory (issue #3660): clones untouched
//! language, `DFlash2`, and n-gram files via copy-on-write, strips BF16
//! `vision_tower.*` weights from the MLX shards, and emits a portable
//! multifunction Core ML ANE vision sidecar (`vision_tower.mlpackage`,
//! `vision_pos_embed.bin`, `astronomical-ane-vision.json`).

mod arguments;
mod packager;
mod safetensors_stripper;
mod vision_weight_reader;

#[cfg(test)]
mod packager_tests;

pub use packager::run;
