//! Fused circular ring-buffer `8:1` GQA sliding-window Flash primitive for
//! DFlash2 speculative drafters (`#3576`).

pub mod drafter_ring_gqa_kernel;
#[cfg(test)]
mod drafter_ring_gqa_tests;

pub use drafter_ring_gqa_kernel::{
    DRAFTER_RING_GQA_HEAD_DIMENSION, DRAFTER_RING_GQA_RATIO, DrafterRingGqaInputs,
    DrafterRingGqaKernels, DrafterRingGqaTelemetrySnapshot, drafter_ring_gqa,
    drafter_ring_gqa_accepts,
};
