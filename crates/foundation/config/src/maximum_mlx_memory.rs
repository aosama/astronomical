use std::path::Path;

use crate::config_document::UserConfigFile;
use crate::config_error::AstronomicalConfigError;
use crate::config_transaction::{
    UserConfigTransaction, commit_user_config_transaction, prepare_user_config_transaction,
};

/// End-user-facing gigabyte settings use the convention Apple uses to market
/// the machine: 1 GB = 1,073,741,824 bytes (2³⁰).
const BYTES_PER_MARKETED_GIGABYTE: u64 = 1_073_741_824;

/// Converts a positive marketed-gigabyte setting (2³⁰ bytes each) to exact bytes.
pub fn maximum_mlx_memory_gb_to_bytes(
    maximum_mlx_memory_gb: u64,
) -> Result<u64, AstronomicalConfigError> {
    if maximum_mlx_memory_gb == 0 {
        return Err(AstronomicalConfigError::InvalidMaximumMlxMemoryGb {
            description: "maximum MLX memory must be positive",
        });
    }
    maximum_mlx_memory_gb
        .checked_mul(BYTES_PER_MARKETED_GIGABYTE)
        .ok_or(AstronomicalConfigError::InvalidMaximumMlxMemoryGb {
            description: "maximum MLX memory exceeds the byte range",
        })
}

/// Exact before/after bytes for one atomic memory configuration mutation.
pub type MaximumMlxMemoryConfigUpdate = UserConfigTransaction;

/// Builds a validated byte transaction without mutating the source of truth.
pub fn prepare_maximum_mlx_memory_gb_update(
    state_directory: impl AsRef<Path>,
    maximum_mlx_memory_gb: Option<u64>,
) -> Result<MaximumMlxMemoryConfigUpdate, AstronomicalConfigError> {
    if let Some(maximum_mlx_memory_gb) = maximum_mlx_memory_gb {
        maximum_mlx_memory_gb_to_bytes(maximum_mlx_memory_gb)?;
    }
    prepare_user_config_transaction(
        state_directory.as_ref(),
        move |user_config: &mut UserConfigFile| {
            user_config.runtime.maximum_mlx_memory_gb = maximum_mlx_memory_gb;
        },
    )
}

/// Commits a prepared update only while the document it was based on still owns the file.
pub fn commit_maximum_mlx_memory_gb_update(
    state_directory: impl AsRef<Path>,
    config_update: &MaximumMlxMemoryConfigUpdate,
) -> Result<(), AstronomicalConfigError> {
    commit_user_config_transaction(state_directory.as_ref(), config_update)
}

/// Persists the optional MLX memory override and returns its exact byte transaction.
pub fn write_maximum_mlx_memory_gb(
    state_directory: impl AsRef<Path>,
    maximum_mlx_memory_gb: Option<u64>,
) -> Result<MaximumMlxMemoryConfigUpdate, AstronomicalConfigError> {
    let state_directory = state_directory.as_ref();
    let config_update =
        prepare_maximum_mlx_memory_gb_update(state_directory, maximum_mlx_memory_gb)?;
    commit_maximum_mlx_memory_gb_update(state_directory, &config_update)?;
    Ok(config_update)
}
