//! Shared journey helpers for the Qwen-Image-2.1 acceptance tests.
//!
//! The MLX runtime is process-global: `MlxRuntime::initialize` accepts a second call only when
//! the memory limits are byte-identical, so every Qwen-Image-2.1 GPU journey in one test binary
//! must derive the SAME limit. This module resolves the artifact through the explicit test-run
//! model directory and computes the limit from every component weight file plus fixed activation
//! headroom — adapting to any artifact revision and any machine, never a developer path.

use std::path::PathBuf;

use runtime_integration::{MlxMemoryLimits, MlxRuntime};

/// Activation headroom above the component weights. A render stages the components — the text
/// encoder and transformer release before the VAE decodes — but a journey that loads all three
/// before releasing still has to fit, and the 1024×1024 decode's staged f32 activations are the
/// peak below that. Two gigabytes covers both on any artifact revision.
const ACTIVATION_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// One 1024×1024 DiT block recycles ~350 MiB of `[1, 4096, 12288]` and `[1, 4096, 4096]`
/// `mlx_working_buffers` across 32 blocks per step (and staged BF16 VAE buffers across up-blocks).
/// Keeping a 512 MiB `mlx_buffer_cache` mirrors production worker buffer reuse and eliminates
/// per-block macOS VM page-wiring thrash (+416 ms/step when capped at 8 MiB; #3536), while
/// `finalize_request` still clears `mlx_buffer_cache` to 0 bytes after each request.
const MLX_BUFFER_CACHE_LIMIT_BYTES: usize = 512 * 1024 * 1024;

/// The effective MLX ceiling every Qwen-Image-2.1 journey shares.
///
/// The serving engine constructs its own process-global runtime from this number, so exposing
/// it — rather than only the initialized runtime — keeps the engine journey byte-identical with
/// the pipeline journeys that share this process.
pub(crate) fn journey_effective_ceiling_bytes() -> usize {
    ["transformer", "vae", "text_encoder"]
        .iter()
        .map(|component| {
            usize::try_from(
                std::fs::metadata(component_weights_path(component))
                    .unwrap_or_else(|error| {
                        panic!("the {component} weights should be readable: {error}")
                    })
                    .len(),
            )
            .expect("component weight size should fit usize")
        })
        .sum::<usize>()
        + ACTIVATION_HEADROOM_BYTES
}

/// The `mlx_buffer_cache` limit every Qwen-Image-2.1 journey shares.
pub(crate) const JOURNEY_MLX_BUFFER_CACHE_LIMIT_BYTES: usize = MLX_BUFFER_CACHE_LIMIT_BYTES;

/// Resolves the artifact root every Qwen-Image-2.1 journey shares.
///
/// The selected directory contains component `model.safetensors` files and the
/// `processor/` tokenizer.
pub(crate) fn artifact_directory() -> PathBuf {
    test_harness::test_run::TestRunContext::current().required_model_directory()
}

/// The `model.safetensors` path of one artifact component (`"transformer"` or `"vae"`).
pub(crate) fn component_weights_path(component: &str) -> PathBuf {
    let weights_path = artifact_directory()
        .join(component)
        .join("model.safetensors");
    assert!(
        weights_path.exists(),
        "expected the Qwen-Image-2.1 {component} weights at {}",
        weights_path.display()
    );
    weights_path
}

/// The process-wide journey runtime, identical across every Qwen-Image-2.1 GPU journey.
///
/// A render can have all three components resident at once (text encoder, transformer, VAE
/// decoder), so the cap covers their combined weight bytes plus activation headroom; the
/// per-component journeys only ever allocate what they use against that cap.
pub(crate) fn shared_journey_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(
            journey_effective_ceiling_bytes(),
            JOURNEY_MLX_BUFFER_CACHE_LIMIT_BYTES,
        )
        .expect("the Qwen-Image-2.1 journey memory limits should be valid"),
    )
    .expect("the pinned MLX runtime should initialize")
}

/// Pearson correlation between neighbouring pixels' luma — the cheapest
/// separator between a picture and noise. A real render scores well above 0.8
/// at 1024×1024; uncorrelated noise scores near 0, so a 0.5 floor sits far from
/// both.
pub(crate) fn horizontal_luma_correlation(rgb_bytes: &[u8], width: usize, height: usize) -> f64 {
    let mut left_pixels = Vec::with_capacity(width * height);
    let mut right_pixels = Vec::with_capacity(width * height);
    for row_index in 0..height {
        let row_start = row_index * width * 3;
        for column_index in 0..width - 1 {
            left_pixels.push(luma_of(&rgb_bytes[row_start + column_index * 3..]));
            right_pixels.push(luma_of(&rgb_bytes[row_start + (column_index + 1) * 3..]));
        }
    }
    let left_mean = left_pixels.iter().sum::<f64>() / left_pixels.len() as f64;
    let right_mean = right_pixels.iter().sum::<f64>() / right_pixels.len() as f64;
    let mut covariance = 0.0;
    let mut left_variance = 0.0;
    let mut right_variance = 0.0;
    for (left, right) in left_pixels.iter().zip(right_pixels.iter()) {
        let left_offset = left - left_mean;
        let right_offset = right - right_mean;
        covariance += left_offset * right_offset;
        left_variance += left_offset * left_offset;
        right_variance += right_offset * right_offset;
    }
    covariance / (left_variance * right_variance).sqrt()
}

fn luma_of(rgb_triple: &[u8]) -> f64 {
    0.299 * f64::from(rgb_triple[0])
        + 0.587 * f64::from(rgb_triple[1])
        + 0.114 * f64::from(rgb_triple[2])
}
