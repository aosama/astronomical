use super::encode_rgb8_png;

#[test]
fn should_encode_valid_rgb8_bytes_into_deterministic_png() {
    let rgb_bytes = [255_u8, 0, 0, 0, 255, 0];
    let first_png = encode_rgb8_png(2, 1, &rgb_bytes).expect("valid 2x1 RGB8 should encode");
    let second_png = encode_rgb8_png(2, 1, &rgb_bytes).expect("re-encoding should match");

    assert_eq!(first_png, second_png);
    assert!(first_png.starts_with(b"\x89PNG\r\n\x1a\n"));
}

#[test]
fn should_reject_zero_dimensions_overflow_and_mismatched_rgb8_lengths() {
    assert!(encode_rgb8_png(0, 1, &[]).is_err());
    assert!(encode_rgb8_png(1, 0, &[]).is_err());
    assert!(encode_rgb8_png(u32::MAX, u32::MAX, &[]).is_err());
    assert!(encode_rgb8_png(2, 2, &[0_u8; 3]).is_err());
}
