use super::estimate_eta_seconds;

#[test]
fn should_estimate_eta_and_handle_zero_and_completion_boundaries() {
    assert_eq!(estimate_eta_seconds(0, 100, 10), 0);
    assert_eq!(estimate_eta_seconds(50, 100, 0), 0);
    assert_eq!(estimate_eta_seconds(100, 100, 20), 0);
    assert_eq!(estimate_eta_seconds(120, 100, 20), 0);
    assert_eq!(estimate_eta_seconds(25, 100, 10), 30);
    assert_eq!(estimate_eta_seconds(50, 100, 15), 15);
}
