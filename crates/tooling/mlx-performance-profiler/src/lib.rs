//! Measures an MLX job, and compares two implementations of one job, through
//! the pinned MLX performance profiler library.
//!
//! A speed question about a kernel here is nearly always "is this one faster
//! than that one at this shape", and a difference of a few percent between
//! two single runs is as often the machine as the code. The profiler answers
//! with paired rounds: twelve, with the order flipped every round, and a
//! verdict only when the interval for the median difference excludes zero.
//! It also checks that the two jobs agree on their outputs, and writes what
//! each node of each job cost (issue on the host, GPU execution from the
//! backend's own timers: Metal's command buffers, or CUPTI, waits) as a page
//! and as JSON.
//!
//! [`compare_jobs`] is that comparison and [`measure_job`] the one-job
//! measurement. A job is anything that can build a fresh, unevaluated graph
//! and hand over its outputs ([`MeasuredJob`]); the profiler builds it once
//! for every pass it runs.
//!
//! The library is native code compiled by this crate's build script against
//! the patched MLX sources; `native_interface` is its safe owner. Everything
//! here needs MLX, so the crate is empty without the `direct-mlx` feature.
//! The library exists for two GPU backends: Metal on macOS, and CUDA on Linux
//! when MLX was built with CUDA (its GPU times come from CUPTI). Elsewhere the
//! build script compiles nothing, and `native_unavailable` refuses every
//! measurement with the reason, so callers compile unchanged on every platform
//! (issue #2683).

// The only module that needs unsafe code: it hands the native library a
// pointer to the caller's job and receives it back while a pass builds its
// graph. Every block carries its SAFETY argument.
#[cfg(all(feature = "direct-mlx", astro_mlx_performance_profiler_native))]
#[allow(unsafe_code)]
mod native_interface;

#[cfg(feature = "direct-mlx")]
mod measurement;

#[cfg(all(feature = "direct-mlx", astro_mlx_performance_profiler_native))]
#[allow(unsafe_code)]
mod native_procedures;

#[cfg(feature = "direct-mlx")]
mod procedure_measurement;

// Two synchronous calls into the library, each writing one local struct.
#[cfg(all(feature = "direct-mlx", astro_mlx_performance_profiler_native))]
#[allow(unsafe_code)]
mod native_wired_memory;

#[cfg(all(feature = "direct-mlx", not(astro_mlx_performance_profiler_native)))]
mod native_unavailable;

#[cfg(feature = "direct-mlx")]
mod wired_memory;

#[cfg(feature = "direct-mlx")]
pub use wired_memory::{
    WireReleaseLag, WiredMemoryReading, measure_wire_release_lag, read_wired_memory,
};

#[cfg(feature = "direct-mlx")]
pub use procedure_measurement::{
    MeasuredProcedure, ProcedureComparison, ProcedureHandOffs, compare_procedures,
};

#[cfg(feature = "direct-mlx")]
pub use measurement::{
    JobComparison, JobSummary, KernelWorkDeclaration, MeasuredJob, MetricComparison, ProfilerError,
    ReportLocation, Verdict, compare_jobs, measure_job, measure_job_with_work_declarations,
};

#[cfg(all(test, feature = "direct-mlx"))]
mod measurement_tests;

#[cfg(all(test, feature = "direct-mlx"))]
mod procedure_measurement_tests;

#[cfg(all(test, feature = "direct-mlx"))]
mod tf32_float32_matmul_verdict;

#[cfg(all(test, feature = "direct-mlx"))]
mod wired_memory_tests;

#[cfg(all(
    test,
    feature = "direct-mlx",
    not(astro_mlx_performance_profiler_native)
))]
mod native_unavailable_tests;
