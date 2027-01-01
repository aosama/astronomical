use ipc_protocol::WorkerPromptLayerProgress;

use daemon_supervisor::worker::generation::prefill_progress::running_prefill_token_count;

fn layers_done(completed_layer_count: u32, layer_count: u32) -> Option<WorkerPromptLayerProgress> {
    Some(WorkerPromptLayerProgress {
        completed_layer_count,
        layer_count,
        group_token_count: 0,
    })
}

fn group_layers_done(
    completed_layer_count: u32,
    layer_count: u32,
    group_token_count: u32,
) -> Option<WorkerPromptLayerProgress> {
    Some(WorkerPromptLayerProgress {
        completed_layer_count,
        layer_count,
        group_token_count,
    })
}

#[test]
fn should_count_the_computed_tokens_of_a_prompt_read_in_chunks() {
    assert_eq!(running_prefill_token_count(4_096, 10_000, None), 4_096);
}

#[test]
fn should_count_the_layer_share_of_a_prompt_read_one_layer_at_a_time() {
    // 30 of 40 layers have read all 27,468 tokens: three quarters of the work.
    assert_eq!(
        running_prefill_token_count(0, 27_468, layers_done(30, 40)),
        20_601
    );
}

#[test]
fn should_interpolate_within_each_group_monotonically_for_multi_group_prefills() {
    // Group 1 (0..4096 of 142,671): 20/40 layers -> 2,048 tokens (not 50% of 142,671).
    assert_eq!(
        running_prefill_token_count(0, 142_671, group_layers_done(20, 40, 4_096)),
        2_048
    );
    // Group 11 (40,960 already finished, next 4,096 at 20/40 layers) -> 43,008 tokens.
    assert_eq!(
        running_prefill_token_count(40_960, 142_671, group_layers_done(20, 40, 4_096)),
        43_008
    );
    // Boundary: group_token_count larger than remaining tokens clamps cleanly to total_tokens.
    assert_eq!(
        running_prefill_token_count(140_000, 142_671, group_layers_done(40, 40, 4_096)),
        142_671
    );
}

#[test]
fn should_count_nothing_before_the_first_layer_and_everything_after_the_last() {
    assert_eq!(
        running_prefill_token_count(0, 27_468, layers_done(0, 40)),
        0
    );
    assert_eq!(
        running_prefill_token_count(0, 27_468, layers_done(40, 40)),
        27_468
    );
    assert_eq!(
        running_prefill_token_count(0, 27_468, layers_done(41, 40)),
        27_468
    );
}

#[test]
fn should_fall_back_to_the_computed_tokens_for_a_layer_report_without_layers() {
    assert_eq!(
        running_prefill_token_count(12, 27_468, layers_done(3, 0)),
        12
    );
}
