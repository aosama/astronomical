//! `cargo xtask package-bonsai-ane --source DIRECTORY --output DIRECTORY`
//! builds a standalone pre-compiled pure Apple Neural Engine bundle from a
//! Prism Ternary-Bonsai-2-2B safetensors checkpoint.

mod arguments;
pub(crate) mod checkpoint_reader;
pub(crate) mod drafter_encoder;
mod layer_encoder;
mod packager;
#[cfg(test)]
mod packager_tests;
mod placement_verify;
pub(crate) mod vision_encoder;

pub use packager::run;
