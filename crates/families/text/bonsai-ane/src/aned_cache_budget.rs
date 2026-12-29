//! `aned` `coreml_model_cache` footprint estimates for on-demand Ternary-Bonsai
//! loads (issue #3515).
//!
//! macOS's `aned` daemon enforces an approximately 3.5–4.0 GB per-application
//! compiled `.hwx` `coreml_model_cache` ceiling. Estimating a bundle's startup + DFlash2 +
//! wider-prefill footprint lets an active bundle skip optional wider prefill
//! buckets (`prompt_128`) when compiling them would evict `reply_1`.

use std::collections::BTreeSet;
use std::path::Path;

use model_discovery::families::bonsai_ane::BonsaiAneManifest;

use crate::loader::synchronous_startup_prefill_width;

/// Headroom-leaving `aned` budget (`3.25 GB` = `3,489,660,928` bytes) required
/// before on-demand post-load warmup compiles optional wider `prompt_128`
/// buckets on top of synchronous startup and bundled DFlash2 programs.
pub(crate) const ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES: u64 = 13 * (1_u64 << 28);

/// Returns `true` only when compiling optional wider prefill buckets
/// (`prompt_128`) on top of synchronous startup and bundled DFlash2 programs
/// still fits inside [`ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES`] so active-model
/// warmup never evicts `output_head:main` or `reply_1` from `aned`.
#[must_use]
pub(crate) fn should_warm_wider_prefill_buckets(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> bool {
    let wider_bytes = estimate_wider_prefill_aned_footprint_bytes(bundle_directory, manifest);
    if wider_bytes == 0 {
        return false;
    }
    let startup_bytes = estimate_startup_aned_footprint_bytes(bundle_directory, manifest);
    let dflash_bytes =
        estimate_dflash_aned_footprint_bytes(bundle_directory, manifest).unwrap_or(0);
    startup_bytes
        .saturating_add(dflash_bytes)
        .saturating_add(wider_bytes)
        <= ANED_SAFE_WIDER_PREFILL_BUDGET_BYTES
}

/// Estimates the compiled `.hwx` `coreml_model_cache` footprint of synchronous startup tasks
/// (`output_head:main`, `reply_1`, and `synchronous_startup_prefill_width`)
/// from each `.mlmodelc/weights/weight.bin` file on disk.
#[must_use]
pub(crate) fn estimate_startup_aned_footprint_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> u64 {
    let (head_weights, chunk_weights_sum) =
        head_and_chunks_weight_bytes(bundle_directory, manifest);
    let startup_width_count =
        1_u64 + u64::from(synchronous_startup_prefill_width(&manifest.function_widths).is_some());
    head_weights.saturating_add(chunk_weights_sum.saturating_mul(startup_width_count))
}

/// Estimates the additional `.hwx` `coreml_model_cache` footprint of optional wider
/// multi-token prefill buckets beyond `synchronous_startup_prefill_width`
/// (typically `prompt_128`).
#[must_use]
pub(crate) fn estimate_wider_prefill_aned_footprint_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> u64 {
    let sync_width = synchronous_startup_prefill_width(&manifest.function_widths);
    let wider_width_count = manifest
        .function_widths
        .iter()
        .copied()
        .filter(|&width| width > 1 && Some(width) != sync_width)
        .collect::<BTreeSet<_>>()
        .len() as u64;
    if wider_width_count == 0 {
        return 0;
    }
    let (_, chunk_weights_sum) = head_and_chunks_weight_bytes(bundle_directory, manifest);
    chunk_weights_sum.saturating_mul(wider_width_count)
}

/// Estimates the additional `.hwx` `coreml_model_cache` footprint of bundled DFlash2
/// (`drafter.mlmodelc`, `output_head:{verify_<W>,draft_<W-1>}`, and startup-tier
/// chunk `verify_<W>`).
#[must_use]
fn estimate_dflash_aned_footprint_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> Option<u64> {
    let drafter = manifest.drafter.as_ref()?;
    let drafter_weights = modelc_weight_bytes(&bundle_directory.join(&drafter.drafter_file));
    let (head_weights, chunk_weights_sum) =
        head_and_chunks_weight_bytes(bundle_directory, manifest);
    Some(
        drafter_weights
            .saturating_add(head_weights.saturating_mul(2))
            .saturating_add(chunk_weights_sum),
    )
}

fn head_and_chunks_weight_bytes(
    bundle_directory: &Path,
    manifest: &BonsaiAneManifest,
) -> (u64, u64) {
    let head_weights = modelc_weight_bytes(&bundle_directory.join(&manifest.output_head_file));
    let chunk_weights_sum = manifest
        .chunks
        .iter()
        .map(|chunk| modelc_weight_bytes(&bundle_directory.join(&chunk.file_name)))
        .sum();
    (head_weights, chunk_weights_sum)
}

fn modelc_weight_bytes(modelc_directory: &Path) -> u64 {
    std::fs::metadata(modelc_directory.join("weights").join("weight.bin"))
        .map_or(0, |meta| meta.len())
}

#[cfg(test)]
#[path = "aned_cache_budget_tests.rs"]
pub(crate) mod tests;
