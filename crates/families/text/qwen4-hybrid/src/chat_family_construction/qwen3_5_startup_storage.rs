//! What the Qwen 3.5 startup opens on disk before it chooses an engine: the
//! model-loading attribution log, the model's `astro_ssd_prompt_cache` disk
//! store, and its `astro_neural_engine_program_cache` folder.

use std::path::PathBuf;

use crate::{
    AstroSsdPromptCacheDiskStoreConfig, PerformanceAttribution, PerformanceAttributionLog,
};

use super::qwen3_5_model_startup_error::Qwen3_5ModelStartupError;

/// Resolves the model-specific `astro_neural_engine_program_cache` folder from
/// the worker's root program directory. Supplied by `model-serving`, which owns
/// the `config` dependency so `qwen4-hybrid` stays free of `config`.
pub type ProgramCacheDirectoryResolver =
    fn(&std::path::Path, &std::path::Path, &str, &str) -> Option<PathBuf>;

/// `None` keeps nothing between loads, which also covers weights that cannot be
/// identified: rebuilding is slow, and reusing another model's programs would be wrong.
pub(super) fn model_astro_neural_engine_program_cache_directory(
    neural_engine_program_directory: Option<&std::path::Path>,
    model_directory: &std::path::Path,
    model_id: &str,
    model_revision: &str,
    resolver: Option<ProgramCacheDirectoryResolver>,
) -> Option<PathBuf> {
    let program_directory = neural_engine_program_directory?;
    let resolver = resolver?;
    resolver(program_directory, model_directory, model_id, model_revision)
}

/// The model-loading attribution and the log it is written to.
pub(super) fn open_model_loading_attribution(
    performance_attribution_enabled: bool,
    performance_attribution_log_path: &std::path::Path,
) -> Result<(PerformanceAttribution, PerformanceAttributionLog), Qwen3_5ModelStartupError> {
    let model_loading_performance_attribution = if performance_attribution_enabled {
        PerformanceAttribution::enabled()
    } else {
        PerformanceAttribution::disabled()
    };
    let performance_attribution_log = PerformanceAttributionLog::open(
        performance_attribution_log_path,
        performance_attribution_enabled,
    )
    .map_err(
        |source| Qwen3_5ModelStartupError::OpenPerformanceAttributionLog {
            log_path: performance_attribution_log_path.to_path_buf(),
            source,
        },
    )?;
    Ok((
        model_loading_performance_attribution,
        performance_attribution_log,
    ))
}

/// The model's `astro_ssd_prompt_cache` disk store, derived only when the user
/// enabled it. This keeps disabled operation from touching model/revision
/// identity, opening directories, scanning files, or reserving publication
/// workspace later in model loading.
/// Whether the `astro_ssd_prompt_cache` serves this artifact. Both plain
/// Qwen 3.5 and Qwen 4 / Flash-Next models persist their full request state
/// (layers plus Qwen 4 indexer keys and n-gram boundary state via
/// `FamilyDecoderState`, issue #3062).
pub(super) fn astro_ssd_prompt_cache_serves_artifact(
    astro_ssd_prompt_cache_enabled: bool,
    _validated_artifact: &crate::ValidatedQwen3_5Artifact,
) -> bool {
    astro_ssd_prompt_cache_enabled
}

pub(super) fn astro_ssd_prompt_cache_disk_store_config(
    astro_ssd_prompt_cache_enabled: bool,
    astro_ssd_prompt_cache_config: &AstroSsdPromptCacheDiskStoreConfig,
    model_id: &str,
    model_revision: &str,
) -> Option<AstroSsdPromptCacheDiskStoreConfig> {
    if !astro_ssd_prompt_cache_enabled {
        return None;
    }
    Some(astro_ssd_prompt_cache_config.for_model(model_id, model_revision))
}
