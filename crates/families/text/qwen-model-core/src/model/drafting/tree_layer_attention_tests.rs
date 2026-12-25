use super::is_contiguous_row_prefix;

#[test]
fn should_identify_contiguous_row_prefixes_and_reject_empty_or_branching_selections() {
    assert!(is_contiguous_row_prefix(&[0]));
    assert!(is_contiguous_row_prefix(&[0, 1, 2, 3]));
    assert!(!is_contiguous_row_prefix(&[]));
    assert!(!is_contiguous_row_prefix(&[1, 2]));
    assert!(!is_contiguous_row_prefix(&[0, 2]));
    assert!(!is_contiguous_row_prefix(&[0, 2, 1]));
}
