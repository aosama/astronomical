//! Offline packager for pre-baked Apple Neural Engine text-prefill sidecars
//! (`mixer_out.mlpackage` + `astronomical-ane-prefill.json`, issue #3661).

mod arguments;
mod dual_engine_packager;
mod dual_engine_weight_reader;
mod mixer_out_weight_reader;
mod packager;
#[cfg(test)]
mod packager_tests;

pub use packager::run;
