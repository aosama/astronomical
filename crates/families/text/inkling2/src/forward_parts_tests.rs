//! The parts of the forward whose answers can be worked out by hand: where
//! stored keys sit, how position scaling grows, and that a convolution read
//! in chunks sees the rows before each chunk.

use engine_core::{AstroDecoderStateCacheState, ConvolutionState, FullAttentionKeyValueState};
use mlx_bridge::MlxArray;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

use super::depth_attention::depth_attention;
use super::self_attention::log_position_scale;
use super::short_convolution::static_short_convolution;
use super::text_configuration::InklingTextConfiguration;
use super::visit_state::{VisitState, key_positions};

/// Small limits suffice: every array here has a few dozen elements.
fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the test memory limits are valid"),
    )
    .expect("the MLX runtime initializes")
}

fn pack_configuration() -> InklingTextConfiguration {
    let config: serde_json::Value = serde_json::from_str(include_str!("fixtures/pack_config.json"))
        .expect("the pack config fixture is JSON");
    InklingTextConfiguration::from_config(&config).expect("the pack is served")
}

fn values_of(array: &MlxArray) -> Vec<f32> {
    array.to_vec_f32().expect("the array reads back")
}

#[test]
#[file_serial]
fn should_number_keys_oldest_first_after_a_prompt_chunk() {
    let runtime = test_runtime();
    let positions = key_positions(&runtime, 10, 4, None).expect("positions build");
    assert_eq!(values_of(&positions), vec![6.0, 7.0, 8.0, 9.0]);
}

#[test]
#[file_serial]
fn should_place_the_newest_key_before_the_write_slot_of_a_rotated_window() {
    let runtime = test_runtime();
    // A full four-key window whose next write goes to slot 2: slot 1 was
    // written last, so it holds the newest position.
    let positions = key_positions(&runtime, 10, 4, Some(2)).expect("positions build");
    assert_eq!(values_of(&positions), vec![8.0, 9.0, 6.0, 7.0]);
}

#[test]
#[file_serial]
fn should_keep_ring_order_consecutive_while_the_window_still_grows() {
    let runtime = test_runtime();
    // Before the window fills, the write slot equals the key count and the
    // slab is still oldest first.
    let positions = key_positions(&runtime, 3, 3, Some(3)).expect("positions build");
    assert_eq!(values_of(&positions), vec![0.0, 1.0, 2.0]);
}

#[test]
#[file_serial]
fn should_scale_positions_only_past_the_floor() {
    let runtime = test_runtime();
    let configuration = pack_configuration();
    let floor = configuration.log_scaling_floor_tokens as i32;
    // Positions floor - 2 and floor - 1 are at or under the floor (the
    // scale counts from one); position 2 * floor - 1 is at twice the floor.
    let near_floor =
        log_position_scale(&runtime, floor - 2, 2, &configuration).expect("the scale builds");
    assert_eq!(values_of(&near_floor), vec![1.0, 1.0]);
    let twice_the_floor =
        log_position_scale(&runtime, 2 * floor - 1, 1, &configuration).expect("the scale builds");
    let expected = 1.0 + configuration.log_scaling_alpha * std::f32::consts::LN_2;
    assert!((values_of(&twice_the_floor)[0] - expected).abs() < 1e-5);
}

#[test]
#[file_serial]
fn should_convolve_a_sequence_read_in_chunks_like_one_read_whole() {
    let runtime = test_runtime();
    let channel_count = 2;
    let kernel_tokens = 4;
    let rows: Vec<f32> = (0..12).map(|entry| entry as f32 * 0.25 - 1.0).collect();
    let kernel_taps: Vec<f32> = (0..8).map(|tap| 0.1 * (tap as f32 + 1.0)).collect();
    let kernel = runtime
        .array_from_f32(&kernel_taps, &[channel_count, kernel_tokens, 1])
        .expect("the kernel builds");
    let whole = runtime
        .array_from_f32(&rows, &[1, 6, channel_count])
        .expect("the rows build");
    let mut whole_window = ConvolutionState::empty_with_shape(kernel_tokens, channel_count);
    let whole_output = static_short_convolution(&runtime, &whole, &kernel, &mut whole_window)
        .expect("the whole read convolves");
    let mut chunked_window = ConvolutionState::empty_with_shape(kernel_tokens, channel_count);
    let mut chunked_output = Vec::new();
    for (first_token, token_count) in [(0_usize, 1_i32), (1, 3), (4, 2)] {
        let chunk_values = &rows[first_token * 2..(first_token + token_count as usize) * 2];
        let chunk = runtime
            .array_from_f32(chunk_values, &[1, token_count, channel_count])
            .expect("the chunk builds");
        let chunk_output = static_short_convolution(&runtime, &chunk, &kernel, &mut chunked_window)
            .expect("the chunk convolves");
        chunked_output.extend(values_of(&chunk_output));
    }
    assert_eq!(chunked_output, values_of(&whole_output));
    // The first token sees no earlier rows: its output is its own tap plus
    // the residual, over the square root of the kernel length plus one.
    let first_expected = (0.4 * rows[0] + rows[0]) / 5.0_f32.sqrt();
    assert!((chunked_output[0] - first_expected).abs() < 1e-6);
}

#[test]
#[file_serial]
fn should_average_the_depth_sources_when_the_query_is_zero() {
    let runtime = test_runtime();
    // One completed block and the partial block, two channels, one token.
    let completed_blocks = runtime
        .array_from_f32(&[2.0, 4.0], &[1, 1, 1, 2])
        .expect("the blocks build");
    let partial_block = runtime
        .array_from_f32(&[6.0, 0.0], &[1, 1, 2])
        .expect("the partial block builds");
    let zero_query = runtime
        .array_from_f32(&[0.0, 0.0], &[1, 2])
        .expect("the query builds");
    let mixtures = depth_attention(&runtime, &completed_blocks, &partial_block, &zero_query)
        .expect("the mixture builds");
    assert_eq!(mixtures.shape(), vec![1, 1, 1, 2]);
    assert_eq!(values_of(&mixtures), vec![4.0, 2.0]);
}

#[test]
#[file_serial]
fn should_refuse_decoder_state_that_is_not_a_visit() {
    let _runtime = test_runtime();
    let mut plain_attention = AstroDecoderStateCacheState::AppendOnlyAttention {
        attention: FullAttentionKeyValueState::empty_with_validated_growth_tokens(256),
    };
    assert!(VisitState::of_layer(&mut plain_attention).is_err());
}
