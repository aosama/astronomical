use super::PagedExecutionMode;

#[test]
fn should_resolve_multi_token_routes_before_executing_each_paged_layer() {
    let production_mode = PagedExecutionMode::ProductionDefault;

    for prefill_token_count in [2, 512, 1_024, 2_048, 4_096] {
        assert!(
            !production_mode.should_defer_host_route_materialization(prefill_token_count),
            "multi-token prefill must not execute with a holey expert snapshot"
        );
    }
}

#[test]
fn should_defer_only_the_one_token_production_decode_route() {
    assert!(PagedExecutionMode::ProductionDefault.should_defer_host_route_materialization(1));
    assert!(
        !PagedExecutionMode::CompactPromptDiagnostic.should_defer_host_route_materialization(1)
    );
    assert!(!PagedExecutionMode::TokenLocalDiagnostic.should_defer_host_route_materialization(1));
}
