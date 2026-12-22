//! User journey: raising RAM keeps the same engine and still answers Romeo.

use std::time::Duration;

use ipc_protocol::{ExpertMemoryMode, RequestId};
use model_serving::{InferenceEngine, TextModelTestControls};
use tokio::time::timeout;

use super::support::{
    assert_romeo_serves_without_complete_residency, initialize_automatic_residency_tracing,
    load_engine_under_paging_ceiling,
};

#[tokio::test]
#[ignore = "breaks complete-residency sources then proves raising RAM cannot seat experts and Romeo still works"]
async fn should_keep_serving_on_streaming_after_the_memory_ceiling_rises() {
    timeout(Duration::from_secs(120), async {
        initialize_automatic_residency_tracing();
        let _direct_mlx_guard = crate::common::direct_mlx_test_guard().await;
        let model_directory =
            crate::serving_acceptance::support::configured_resident_sparse_moe_model_directory();
        let mut session = load_engine_under_paging_ceiling(
            model_directory,
            RequestId::new(1_008),
            "seating-failure",
            false,
        )
        .await;
        eprintln!("[seating-failure] status=progress phase=raise_ceiling_without_engine_swap");
        session
            .qwen3_5_engine
            .update_mlx_memory_limit(session.machine_mlx_memory_ceiling_bytes)
            .await
            .expect("raising the ceiling should not replace the engine");
        assert_ne!(
            session
                .qwen3_5_engine
                .expert_memory_mode_for_tests()
                .await
                .expect("the failed seating should retain a truthful mode"),
            Some(ExpertMemoryMode::Resident),
            "failed seating must not claim complete residency"
        );
        assert_romeo_serves_without_complete_residency(
            &mut session,
            "seating-failure",
            "Romeo must still run without claiming complete residency",
        )
        .await;
    })
    .await
    .expect("the seating-failure journey must finish within 120 seconds");
}
