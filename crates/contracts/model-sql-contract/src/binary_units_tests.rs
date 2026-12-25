use super::{
    BYTES_PER_BINARY_GB, BYTES_PER_BINARY_KIB, BYTES_PER_BINARY_MIB, bytes_to_binary_gb,
    bytes_to_binary_mib, effective_bandwidth_binary_gb_per_second, format_binary_gb,
    format_binary_size,
};

#[test]
fn should_convert_exact_binary_gigabytes_and_megabytes() {
    assert!((bytes_to_binary_gb(BYTES_PER_BINARY_GB) - 1.0).abs() < 1e-12);
    assert!((bytes_to_binary_gb(10 * BYTES_PER_BINARY_GB) - 10.0).abs() < 1e-12);
    assert!((bytes_to_binary_mib(2 * BYTES_PER_BINARY_MIB) - 2.0).abs() < 1e-12);
    assert_eq!(format_binary_gb(BYTES_PER_BINARY_GB), "1.00 GB");
}

#[test]
fn should_format_boundary_sizes_across_all_binary_units() {
    assert_eq!(format_binary_size(0), "0 B");
    assert_eq!(format_binary_size(BYTES_PER_BINARY_KIB - 1), "1023 B");
    assert_eq!(format_binary_size(BYTES_PER_BINARY_KIB), "1.0 KiB");
    assert_eq!(format_binary_size(BYTES_PER_BINARY_MIB), "1.00 MiB");
    assert_eq!(format_binary_size(BYTES_PER_BINARY_GB), "1.00 GB");
}

#[test]
fn should_compute_effective_bandwidth_and_guard_non_positive_durations() {
    let one_gb_in_ten_ms = effective_bandwidth_binary_gb_per_second(BYTES_PER_BINARY_GB, 10.0);
    assert!((one_gb_in_ten_ms - 100.0).abs() < 1e-9);

    assert_eq!(
        effective_bandwidth_binary_gb_per_second(BYTES_PER_BINARY_GB, 0.0),
        0.0
    );
    assert_eq!(
        effective_bandwidth_binary_gb_per_second(BYTES_PER_BINARY_GB, -5.0),
        0.0
    );
    assert_eq!(
        effective_bandwidth_binary_gb_per_second(BYTES_PER_BINARY_GB, f64::NAN),
        0.0
    );
    assert_eq!(effective_bandwidth_binary_gb_per_second(0, 12.0), 0.0);
}
