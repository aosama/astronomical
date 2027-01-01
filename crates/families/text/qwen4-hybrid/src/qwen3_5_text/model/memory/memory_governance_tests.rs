use crate::qwen3_5_text::ModelMemoryGeometry;
use crate::qwen3_5_text::model::prefill_complete_layer_prefetch::sparse_short_prompt_stream_slot_bytes;

fn ornith_like_geometry() -> ModelMemoryGeometry {
    ModelMemoryGeometry {
        model_core_payload_bytes: 2_877 << 20,
        complete_expert_payload_bytes: 18_688 << 20,
        largest_complete_expert_layer_bytes: 816 << 20,
        largest_routed_expert_page_bytes: (816 << 20) / 32,
        sequence_state_bytes_per_token: 40 << 10,
    }
}

#[test]
fn should_scale_stream_slot_for_very_short_sparse_prompts() {
    let geometry = ornith_like_geometry();
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(10, 8, 256, geometry),
        Some(20 * geometry.largest_routed_expert_page_bytes)
    );
}

#[test]
fn should_use_full_two_slot_reserve_once_short_prompt_union_reaches_one_complete_layer() {
    let geometry = ornith_like_geometry();
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(31, 8, 256, geometry),
        Some(62 * geometry.largest_routed_expert_page_bytes)
    );
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(32, 8, 256, geometry),
        None
    );
}

#[test]
fn should_use_full_two_slot_reserve_when_prompt_routes_complete_layer() {
    let geometry = ornith_like_geometry();
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(256, 8, 256, geometry),
        None
    );
    assert_eq!(
        sparse_short_prompt_stream_slot_bytes(5_000, 8, 256, geometry),
        None
    );
}

#[test]
fn should_decide_drafter_room_across_unlimited_fitting_and_floor_band_limits() {
    use super::super::memory_governance_helpers::drafter_room_decision_for_governed_limit;
    use crate::qwen3_5_core::draft_tree_decode::draft_round_target::DrafterRoomDecision;

    let base_floor_bytes = 4_484_842_240_u64;
    let drafter_load_bytes = 1_500_000_000_u64;
    let required_with_drafter = base_floor_bytes + drafter_load_bytes;

    assert_eq!(
        drafter_room_decision_for_governed_limit(
            0,
            required_with_drafter,
            0,
            0,
            drafter_load_bytes
        ),
        DrafterRoomDecision::RoomSecured
    );
    assert_eq!(
        drafter_room_decision_for_governed_limit(
            required_with_drafter,
            required_with_drafter,
            0,
            0,
            drafter_load_bytes
        ),
        DrafterRoomDecision::RoomSecured
    );
    let mid_band_limit = base_floor_bytes + 500_000_000;
    assert_eq!(
        drafter_room_decision_for_governed_limit(
            mid_band_limit,
            required_with_drafter,
            0,
            0,
            drafter_load_bytes
        ),
        DrafterRoomDecision::InsufficientRoom {
            free_bytes: 500_000_000,
            required_bytes: drafter_load_bytes,
        }
    );
    assert_eq!(
        drafter_room_decision_for_governed_limit(
            required_with_drafter + 1_000_000,
            required_with_drafter,
            0,
            2_000_000_000,
            drafter_load_bytes
        ),
        DrafterRoomDecision::InsufficientRoom {
            free_bytes: 0,
            required_bytes: drafter_load_bytes,
        }
    );
}

#[test]
fn should_multiply_decoder_hidden_state_width_by_qwen4_residual_lanes() {
    use crate::qwen3_5_text::model::layer_major_prefill_run::decoder_hidden_state_width;

    let qwen4_config = qwen_format::qwen4_exp_config_test_support::frozen_qwen4_35b_a3b_config();
    let lane_count = qwen4_config
        .qwen4_exp_architecture()
        .expect("qwen4 architecture")
        .residual_lane_count as usize;
    assert_eq!(lane_count, 4);
    assert_eq!(
        decoder_hidden_state_width(&qwen4_config),
        (qwen4_config.hidden_size() as usize) * 4
    );

    let single_stream_config = qwen_format::frozen_config_test_support::frozen_ornith_1_0_config();
    assert!(single_stream_config.qwen4_exp_architecture().is_none());
    assert_eq!(
        decoder_hidden_state_width(&single_stream_config),
        single_stream_config.hidden_size() as usize
    );
}
