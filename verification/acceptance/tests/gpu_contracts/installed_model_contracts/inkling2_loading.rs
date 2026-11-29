//! Loading Inkling 2 Mini for its contracts (issue #2772).

use std::path::PathBuf;

use config::AstronomicalConfig;
use inkling2::Inkling2Model;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};

const MODEL_ID: &str = "mlx-community/Inkling-2-Mini-4bit";
/// The whole pack stays in memory for these contracts: about 16 GB of
/// weights plus one prompt chunk's working buffers.
const MLX_MEMORY_LIMIT_BYTES: usize = 34 * 1_073_741_824;
const MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 1_073_741_824;

pub(super) struct LoadedInkling2 {
    pub(super) runtime: MlxRuntime,
    pub(super) model: Inkling2Model,
}

/// Finds the pack under the configured model directories. The family is not
/// in the family list yet, so discovery does not know it; the pack is found
/// by its folder.
pub(super) fn inkling2_model_directory() -> PathBuf {
    let astronomical_config = AstronomicalConfig::load_from_development_location()
        .expect("the standard Astronomical configuration should load for model acceptance");
    for model_directory_root in astronomical_config.model_directories() {
        let pack_directory = model_directory_root.join(MODEL_ID);
        if pack_directory.join("config.json").is_file() {
            return pack_directory;
        }
    }
    panic!("no configured model directory contains {MODEL_ID}");
}

pub(super) fn load_inkling2() -> LoadedInkling2 {
    let memory_limits = MlxMemoryLimits::new(MLX_MEMORY_LIMIT_BYTES, MLX_BUFFER_CACHE_LIMIT_BYTES)
        .expect("the MLX memory limits should be valid");
    let runtime = MlxRuntime::initialize(memory_limits).expect("the runtime should initialize");
    let model = Inkling2Model::load(&runtime, &inkling2_model_directory())
        .expect("Inkling 2 Mini should load");
    LoadedInkling2 { runtime, model }
}
