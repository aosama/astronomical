//! Paired 12-round `mlx-performance-profiler` verdicts for the Qwen 4 DFlash2
//! speculative round kernels (`#3645`).
//!
//! Run with `cargo measure qwen4-dflash2-round-kernels-verdict`. No model needed.

mod conv_and_shortlist;
mod keyed_sampling;
