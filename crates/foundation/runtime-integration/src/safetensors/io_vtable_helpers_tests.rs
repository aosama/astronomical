use super::resolve_seek_u64;

#[test]
fn should_resolve_positive_seek_from_start_current_and_end() {
    assert_eq!(
        resolve_seek_u64(10, || Some(100), 25, libc::SEEK_SET),
        Some(25)
    );
    assert_eq!(
        resolve_seek_u64(10, || Some(100), 15, libc::SEEK_CUR),
        Some(25)
    );
    assert_eq!(
        resolve_seek_u64(10, || Some(100), -20, libc::SEEK_END),
        Some(80)
    );
}

#[test]
fn should_handle_zero_and_boundary_seek_offsets() {
    assert_eq!(resolve_seek_u64(0, || Some(0), 0, libc::SEEK_SET), Some(0));
    assert_eq!(
        resolve_seek_u64(10, || Some(10), -10, libc::SEEK_CUR),
        Some(0)
    );
    assert_eq!(
        resolve_seek_u64(u64::MAX, || Some(u64::MAX), 0, libc::SEEK_CUR),
        Some(u64::MAX)
    );
}

#[test]
fn should_reject_negative_overflow_unknown_whence_and_missing_end_length() {
    assert_eq!(resolve_seek_u64(0, || Some(100), -1, libc::SEEK_SET), None);
    assert_eq!(resolve_seek_u64(5, || Some(100), -6, libc::SEEK_CUR), None);
    assert_eq!(
        resolve_seek_u64(u64::MAX, || Some(u64::MAX), 1, libc::SEEK_CUR),
        None
    );
    assert_eq!(resolve_seek_u64(0, || Some(100), 0, 999), None);
    assert_eq!(resolve_seek_u64(0, || None, 0, libc::SEEK_END), None);
}
