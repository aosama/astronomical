//! Packaging `inkling2_vision` into a pure-ANE multifunction Core ML sidecar
//! (`vision_tower.mlpackage` + `vision_pos_embed.bin` + `astronomical-ane-vision.json`).

mod inkling_vision_weight_reader;
mod packager;

pub use packager::run;
