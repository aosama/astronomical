//! Re-exports the shared macOS Trash mover from `config` under the daemon's
//! model-library naming so library removal and `astro_neural_engine_program_cache`
//! reclamation share a single `/usr/bin/trash` implementation.

pub use config::{
    MacTrashCommand, PathTrash as ModelFolderTrash, PathTrashError as ModelFolderTrashError,
};
