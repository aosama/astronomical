use super::is_contiguous_fp16_row;

#[test]
fn should_accept_unpadded_fp16_rows_and_reject_padded_rows() {
    assert!(is_contiguous_fp16_row(32, 64));
    assert!(!is_contiguous_fp16_row(17, 64));
    assert!(!is_contiguous_fp16_row(32, 32));
}
