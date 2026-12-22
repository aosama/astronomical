//! What a finished image request remembers for its performance report. The request's owners are
//! dropped before the report is written, so the facts the report needs are copied out first.

pub(super) use image_generation::mlx_runtime_host::{
    ImageMemoryBytes as MemoryBytes,
    bounded_image_failure_description as bounded_failure_description, memory_bytes_from_snapshot,
    memory_readings_from_bytes as memory_readings,
};

use crate::dimensions::Flux2KleinImageDimensions;

/// The request facts a performance report needs after every request owner is gone.
pub(super) struct FinishedRequest {
    pub(super) request_id: u64,
    pub(super) seed: u64,
    pub(super) dimensions: Option<Flux2KleinImageDimensions>,
    pub(super) start_memory: Option<MemoryBytes>,
    pub(super) final_memory: Option<MemoryBytes>,
}

impl FinishedRequest {
    /// The image size in pixels, or zero by zero when the request never reached its dimensions.
    pub(super) fn image_size_pixels(&self) -> (u32, u32) {
        self.dimensions.map_or((0, 0), |dimensions| {
            (dimensions.width_pixels(), dimensions.height_pixels())
        })
    }
}

#[cfg(test)]
#[path = "finished_request_tests.rs"]
mod finished_request_tests;
