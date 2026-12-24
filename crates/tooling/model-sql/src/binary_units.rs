//! Binary-unit conversions and throughput formatting shared by schema and plan
//! renderers.
//!
//! Astronomical standardizes on binary gigabytes (`1 GB = 2^30 = 1,073,741,824`
//! bytes) across every screen, report, and log so figures align with Observatory
//! and the macOS menu bar.

/// Exact byte count of one binary gigabyte (`2^30`).
pub const BYTES_PER_BINARY_GB: u64 = 1_073_741_824;

/// Exact byte count of one binary megabyte (`2^20`).
pub const BYTES_PER_BINARY_MIB: u64 = 1_048_576;

/// Exact byte count of one binary kilobyte (`2^10`).
pub const BYTES_PER_BINARY_KIB: u64 = 1_024;

/// Converts `byte_count` into binary gigabytes (`2^30` bytes).
#[must_use]
pub fn bytes_to_binary_gb(byte_count: u64) -> f64 {
    byte_count as f64 / BYTES_PER_BINARY_GB as f64
}

/// Converts `byte_count` into binary megabytes (`2^20` bytes).
#[must_use]
pub fn bytes_to_binary_mib(byte_count: u64) -> f64 {
    byte_count as f64 / BYTES_PER_BINARY_MIB as f64
}

/// Computes effective memory bandwidth in binary `GB/s` (`2^30` bytes/sec).
/// Returns `0.0` when elapsed time is zero or negative so callers never emit
/// `NaN` or `inf` in query plans.
#[must_use]
pub fn effective_bandwidth_binary_gb_per_second(byte_count: u64, elapsed_millis: f64) -> f64 {
    if !elapsed_millis.is_finite() || elapsed_millis <= 0.0 || byte_count == 0 {
        return 0.0;
    }
    let elapsed_seconds = elapsed_millis / 1_000.0;
    bytes_to_binary_gb(byte_count) / elapsed_seconds
}

/// Formats `byte_count` using binary units (`GB`, `MiB`, `KiB`, or `B`) chosen
/// for human readability in DDL comments and `EXPLAIN ANALYZE` plans.
#[must_use]
pub fn format_binary_size(byte_count: u64) -> String {
    if byte_count >= BYTES_PER_BINARY_GB {
        format!("{:.2} GB", bytes_to_binary_gb(byte_count))
    } else if byte_count >= BYTES_PER_BINARY_MIB {
        format!("{:.2} MiB", bytes_to_binary_mib(byte_count))
    } else if byte_count >= BYTES_PER_BINARY_KIB {
        format!("{:.1} KiB", byte_count as f64 / BYTES_PER_BINARY_KIB as f64)
    } else {
        format!("{byte_count} B")
    }
}

/// Formats `byte_count` strictly as binary gigabytes (`GB`, `2^30` bytes) so
/// summary totals match Astronomical's memory governor and Observatory cards.
#[must_use]
pub fn format_binary_gb(byte_count: u64) -> String {
    format!("{:.2} GB", bytes_to_binary_gb(byte_count))
}

#[cfg(test)]
#[path = "binary_units_tests.rs"]
mod binary_units_tests;
