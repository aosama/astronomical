use super::{format_utc_timestamp, local_timestamp};

#[test]
fn should_format_unix_epoch_and_known_leap_dates() {
    assert_eq!(format_utc_timestamp(0), "1970-01-01T00:00:00+0000");
    // 2024-02-29T23:59:59Z (leap day boundary)
    assert_eq!(
        format_utc_timestamp(1_709_251_199),
        "2024-02-29T23:59:59+0000"
    );
    // 2024-03-01T00:00:00Z
    assert_eq!(
        format_utc_timestamp(1_709_251_200),
        "2024-03-01T00:00:00+0000"
    );
    // 2026-12-31T12:34:56Z
    assert_eq!(
        format_utc_timestamp(1_798_720_496),
        "2026-12-31T12:34:56+0000"
    );
}

#[test]
fn should_emit_iso_timestamp_shape_for_current_time() {
    let rendered = local_timestamp();
    assert_eq!(rendered.len(), 24);
    assert!(rendered.ends_with("+0000"));
    assert_eq!(&rendered[4..5], "-");
    assert_eq!(&rendered[7..8], "-");
    assert_eq!(&rendered[10..11], "T");
    assert_eq!(&rendered[13..14], ":");
    assert_eq!(&rendered[16..17], ":");
}
