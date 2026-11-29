use engine_core::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheTensorDtype,
    AstroDecoderStateCacheTensorLayout,
};
use inkling2_recognition::parsed_loop;
use text_generation::decoder_state::tensor_roles::ATTENTION_KEYS_TENSOR_ROLE;

use super::decoder_state_layout::{VisitStateShape, visit_decoder_state_layout};
use super::text_configuration::InklingTextConfiguration;

fn pack_loop() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/pack_config.json"))
        .expect("the pack config fixture is JSON")
}

/// The sizes the published pack's own configuration states.
fn pack_visit_state_shape() -> VisitStateShape {
    VisitStateShape::of(
        &InklingTextConfiguration::from_config(&pack_loop()).expect("the pack is served"),
    )
}

#[test]
fn should_describe_forty_eight_visit_states() {
    let parsed = parsed_loop(&pack_loop()).expect("the pack schedule parses");
    let layout = visit_decoder_state_layout(&parsed.visits, &pack_visit_state_shape())
        .expect("forty-eight visits are a valid layout");
    assert_eq!(layout.layer_count(), 48);
    assert!(matches!(
        layout.layer(0),
        Some(AstroDecoderStateCacheLayerLayout::Composite { .. })
    ));
    assert!(matches!(
        layout.layer(5),
        Some(AstroDecoderStateCacheLayerLayout::Composite { .. })
    ));
    assert_eq!(layout.sequence_tensor_count(), 16);
    assert!(layout.boundary_tensor_count() > layout.sequence_tensor_count());
}

#[test]
fn should_refuse_a_rotating_key_stored_as_a_sequence_tensor() {
    let keys = AstroDecoderStateCacheTensorLayout::sequence(
        ATTENTION_KEYS_TENSOR_ROLE,
        AstroDecoderStateCacheTensorDtype::BFloat16,
        vec![1, 8, 0, 128],
        2,
    );
    let values = AstroDecoderStateCacheTensorLayout::fixed(
        "attention.values",
        AstroDecoderStateCacheTensorDtype::BFloat16,
        vec![1, 8, 1024, 128],
    );
    let layer = AstroDecoderStateCacheLayerLayout::rotating_window_attention(keys, values, 1024);
    assert!(engine_core::AstroDecoderStateCacheLayout::new(vec![layer]).is_err());
}

#[test]
fn should_refuse_a_rotating_window_whose_token_axis_is_not_the_window() {
    let keys = AstroDecoderStateCacheTensorLayout::fixed(
        ATTENTION_KEYS_TENSOR_ROLE,
        AstroDecoderStateCacheTensorDtype::BFloat16,
        vec![1, 8, 1023, 128],
    );
    let values = AstroDecoderStateCacheTensorLayout::fixed(
        "attention.values",
        AstroDecoderStateCacheTensorDtype::BFloat16,
        vec![1, 8, 1023, 128],
    );
    let layer = AstroDecoderStateCacheLayerLayout::rotating_window_attention(keys, values, 1024);
    assert!(engine_core::AstroDecoderStateCacheLayout::new(vec![layer]).is_err());
}

#[cfg(feature = "direct-mlx")]
#[test]
fn should_build_live_state_for_each_of_the_forty_eight_visits() {
    let parsed = parsed_loop(&pack_loop()).expect("the pack schedule parses");
    let layout = visit_decoder_state_layout(&parsed.visits, &pack_visit_state_shape())
        .expect("forty-eight visits are a valid layout");
    let stack =
        text_generation::RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(
            &layout,
        )
        .expect("the request stack accepts the visit layout");
    assert_eq!(stack.layer_count(), 48);
    assert!(matches!(
        stack.layer(0),
        Some(engine_core::AstroDecoderStateCacheState::ConvolvedAttention {
            attention: engine_core::ConvolvedAttentionOwner::Rotating(_),
            convolution_windows,
        }) if convolution_windows.len() == 4
    ));
    assert!(matches!(
        stack.layer(5),
        Some(engine_core::AstroDecoderStateCacheState::ConvolvedAttention {
            attention: engine_core::ConvolvedAttentionOwner::AppendOnly(_),
            convolution_windows,
        }) if convolution_windows.len() == 4
    ));
}
