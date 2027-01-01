#![deny(unsafe_code)]
//! Bundled Observatory and N-Gram Studio console routes and embedded web assets.

pub mod console_assets;

pub use console_assets::{
    console_index, console_routes, console_script, console_stylesheet, ngram_console_index,
};
