//! Fused circular ring-buffer `8:1` GQA sliding-window Flash primitive for
//! DFlash2 speculative drafters (`#3576`).

pub mod drafter_ring_gqa_kernel;
pub mod drafter_ring_gqa_proof;
#[cfg(test)]
mod drafter_ring_gqa_tests;

pub use drafter_ring_gqa_kernel::{
    DRAFTER_RING_GQA_HEAD_DIMENSION, DRAFTER_RING_GQA_RATIO, DrafterRingGqaInputs,
    DrafterRingGqaKernels, DrafterRingGqaTelemetrySnapshot, drafter_ring_gqa,
    drafter_ring_gqa_accepts, is_supported_drafter_ring_gqa_geometry,
};
pub use drafter_ring_gqa_proof::{
    declare_and_prove_drafter_ring_gqa_kernels, prove_drafter_ring_gqa_kernels,
};
