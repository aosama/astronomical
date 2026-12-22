//! User journey: the ceiling fits this sparse model's expert weights, but not
//! weights plus activation headroom. Status must not claim complete residency.

use std::time::Duration;

use ipc_protocol::{ExpertMemoryMode, RequestId};
use tokio::time::timeout;

use super::support::{
    assert_romeo_serves_without_complete_residency, initialize_automatic_residency_tracing,
    load_engine_under_paging_ceiling,
};

#[tokio::test]
#[ignore = "loads a configured sparse MoE under an artifact-derived ceiling that fits weights but not activation headroom"]
async fn should_not_claim_complete_residency_when_activation_headroom_does_not_fit() {
    timeout(Duration::from_secs(120), async {
        initialize_automatic_residency_tracing();
        let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
        let model_directory =
            crate::common::configured_large_sparse_moe_streaming_model_directory();
        let mut session = load_engine_under_paging_ceiling(
            model_directory,
            RequestId::new(1_041),
            "complete-residency-headroom",
            true,
        )
        .await;
        assert_ne!(
            session.load_expert_memory_mode,
            Some(ExpertMemoryMode::Resident),
            "readiness must not claim complete residency when activation headroom does not fit"
        );
        assert_romeo_serves_without_complete_residency(
            &mut session,
            "complete-residency-headroom",
            "after Romeo the model must still not claim complete residency",
        )
        .await;
    })
    .await
    .expect("the complete-residency headroom journey must finish within 120 seconds");
}
