use super::page_materialization::source_expert_page_payload_bytes;

#[test]
fn should_calculate_source_page_bytes_with_checked_expert_multiplication() {
    assert_eq!(source_expert_page_payload_bytes(24, 0), Some(0));
    assert_eq!(source_expert_page_payload_bytes(24, 3), Some(72));
    assert_eq!(source_expert_page_payload_bytes(u64::MAX, 2), None);
}
