//! `cargo xtask package-bonsai-ane --source DIRECTORY --output DIRECTORY`
//! builds a standalone pre-compiled pure Apple Neural Engine bundle from a
//! Prism Ternary-Bonsai-2-2B safetensors checkpoint.

mod checkpoint_reader;
mod layer_encoder;
mod packager;
#[cfg(test)]
mod packager_tests;

pub use packager::run;
