//! Visit state in the request stack: what it charges the memory ledger,
//! that a checkpoint brings it back, and that the paths which do not carry
//! it refuse it.

use std::collections::HashMap;

use mlx_bridge::MlxArray;
use model_primitives::synthetic_weights_test_support::initialize_test_runtime as test_runtime;
use runtime_integration::MlxRuntime;
use serial_test::file_serial;

use crate::PerformanceAttribution;
use crate::astro_decoder_state_cache::{
    AstroDecoderStateCacheLayerLayout, AstroDecoderStateCacheLayout, AstroDecoderStateCacheState,
    AstroDecoderStateCacheTensorDtype, AstroDecoderStateCacheTensorLayout, ConvolvedAttentionOwner,
};
use crate::decoder_state::RequestDecoderStateStack;
use crate::decoder_state::tensor_roles::{
    ATTENTION_KEYS_TENSOR_ROLE, ATTENTION_VALUES_TENSOR_ROLE, VISIT_CONVOLUTION_TENSOR_ROLES,
};

const KEY_VALUE_HEADS: usize = 2;
const HEAD_DIMENSION: usize = 3;
const WINDOW_TOKENS: usize = 4;
const CONVOLUTION_HISTORY_TOKENS: usize = 3;
const CONVOLUTION_WIDTH: usize = 6;
const GROWTH_TOKENS: usize = 256;
const BFLOAT16_BYTES: usize = 2;

/// Both keys and values of a full window.
const ROTATING_WINDOW_BYTES: usize =
    2 * KEY_VALUE_HEADS * WINDOW_TOKENS * HEAD_DIMENSION * BFLOAT16_BYTES;
/// The four convolution windows of one visit.
const CONVOLUTION_WINDOWS_BYTES: usize =
    4 * CONVOLUTION_HISTORY_TOKENS * CONVOLUTION_WIDTH * BFLOAT16_BYTES;
/// Keys and values of one growth step of a growing slab.
const GROWTH_STEP_BYTES: usize =
    2 * KEY_VALUE_HEADS * GROWTH_TOKENS * HEAD_DIMENSION * BFLOAT16_BYTES;

fn convolution_window_layouts(window_count: usize) -> Vec<AstroDecoderStateCacheLayerLayout> {
    let mut window_layouts = Vec::with_capacity(window_count);
    for tensor_role in VISIT_CONVOLUTION_TENSOR_ROLES.iter().take(window_count) {
        window_layouts.push(AstroDecoderStateCacheLayerLayout::recurrent_tensor(
            AstroDecoderStateCacheTensorLayout::fixed(
                *tensor_role,
                AstroDecoderStateCacheTensorDtype::BFloat16,
                vec![1, CONVOLUTION_HISTORY_TOKENS, CONVOLUTION_WIDTH],
            ),
        ));
    }
    window_layouts
}

fn sliding_visit_layout() -> AstroDecoderStateCacheLayerLayout {
    let window_dimensions = vec![1, KEY_VALUE_HEADS, WINDOW_TOKENS, HEAD_DIMENSION];
    let mut components = vec![
        AstroDecoderStateCacheLayerLayout::rotating_window_attention(
            AstroDecoderStateCacheTensorLayout::fixed(
                ATTENTION_KEYS_TENSOR_ROLE,
                AstroDecoderStateCacheTensorDtype::BFloat16,
                window_dimensions.clone(),
            ),
            AstroDecoderStateCacheTensorLayout::fixed(
                ATTENTION_VALUES_TENSOR_ROLE,
                AstroDecoderStateCacheTensorDtype::BFloat16,
                window_dimensions,
            ),
            WINDOW_TOKENS,
        ),
    ];
    components.extend(convolution_window_layouts(4));
    AstroDecoderStateCacheLayerLayout::composite(components)
}

fn full_attention_layout() -> AstroDecoderStateCacheLayerLayout {
    let slab_dimensions = vec![1, KEY_VALUE_HEADS, 0, HEAD_DIMENSION];
    AstroDecoderStateCacheLayerLayout::append_only_attention(
        AstroDecoderStateCacheTensorLayout::sequence(
            ATTENTION_KEYS_TENSOR_ROLE,
            AstroDecoderStateCacheTensorDtype::BFloat16,
            slab_dimensions.clone(),
            2,
        ),
        AstroDecoderStateCacheTensorLayout::sequence(
            ATTENTION_VALUES_TENSOR_ROLE,
            AstroDecoderStateCacheTensorDtype::BFloat16,
            slab_dimensions,
            2,
        ),
        GROWTH_TOKENS,
    )
}

fn full_visit_layout(window_count: usize) -> AstroDecoderStateCacheLayerLayout {
    let mut components = vec![full_attention_layout()];
    components.extend(convolution_window_layouts(window_count));
    AstroDecoderStateCacheLayerLayout::composite(components)
}

/// One sliding visit and one full-attention visit.
fn two_visit_layout() -> AstroDecoderStateCacheLayout {
    AstroDecoderStateCacheLayout::new(vec![sliding_visit_layout(), full_visit_layout(4)])
        .expect("two visits are a valid layout")
}

fn two_visit_stack(layout: &AstroDecoderStateCacheLayout) -> RequestDecoderStateStack {
    RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(layout)
        .expect("the stack accepts visit layouts")
}

fn filled(runtime: &MlxRuntime, shape: &[i32], fill: f32) -> MlxArray {
    let element_count: i32 = shape.iter().product();
    runtime
        .array_from_f32(&vec![fill; element_count as usize], shape)
        .expect("the test array builds")
}

/// Writes `token_count` keys and values and every convolution window of the
/// sliding visit, all holding `fill`.
fn write_sliding_visit(
    runtime: &MlxRuntime,
    stack: &mut RequestDecoderStateStack,
    token_count: i32,
    fill: f32,
) {
    let Some(AstroDecoderStateCacheState::ConvolvedAttention {
        attention: ConvolvedAttentionOwner::Rotating(rotating),
        convolution_windows,
    }) = stack.layer_mut(0)
    else {
        panic!("layer 0 is the sliding visit");
    };
    let new_rows = filled(
        runtime,
        &[
            1,
            KEY_VALUE_HEADS as i32,
            token_count,
            HEAD_DIMENSION as i32,
        ],
        fill,
    );
    rotating
        .update_and_fetch(
            runtime,
            &new_rows,
            &new_rows,
            &mut PerformanceAttribution::disabled(),
        )
        .expect("the window takes the rows");
    for convolution_window in convolution_windows.iter_mut() {
        convolution_window.restore_from_snapshot(filled(
            runtime,
            &[
                1,
                CONVOLUTION_HISTORY_TOKENS as i32,
                CONVOLUTION_WIDTH as i32,
            ],
            fill,
        ));
    }
}

/// The sliding visit's absolute position and the first value of its first
/// convolution window.
fn sliding_visit_reading(stack: &RequestDecoderStateStack) -> (i32, f32) {
    let Some(AstroDecoderStateCacheState::ConvolvedAttention {
        attention: ConvolvedAttentionOwner::Rotating(rotating),
        convolution_windows,
    }) = stack.layer(0)
    else {
        panic!("layer 0 is the sliding visit");
    };
    let first_window_values = convolution_windows[0]
        .state()
        .expect("the window is written")
        .to_vec_f32()
        .expect("the window reads back");
    (rotating.absolute_position(), first_window_values[0])
}

#[test]
#[file_serial]
fn should_charge_each_visit_its_whole_state_on_first_use() {
    let _runtime = test_runtime();
    let layout = two_visit_layout();
    let stack = two_visit_stack(&layout);
    let growth_bytes = stack
        .projected_persistent_state_growth_bytes(&layout, 5)
        .expect("the growth projects");
    assert_eq!(
        growth_bytes,
        ROTATING_WINDOW_BYTES + GROWTH_STEP_BYTES + 2 * CONVOLUTION_WINDOWS_BYTES
    );
}

#[test]
#[file_serial]
fn should_charge_a_written_sliding_visit_nothing_more() {
    let runtime = test_runtime();
    let layout = two_visit_layout();
    let mut stack = two_visit_stack(&layout);
    write_sliding_visit(&runtime, &mut stack, 2, 1.0);
    let growth_bytes = stack
        .projected_persistent_state_growth_bytes(&layout, 5)
        .expect("the growth projects");
    // Only the full-attention visit, still empty, has anything left to add.
    assert_eq!(growth_bytes, GROWTH_STEP_BYTES + CONVOLUTION_WINDOWS_BYTES);
    assert!(
        stack
            .layer(0)
            .expect("layer 0 exists")
            .tensors_are_allocated_consistently()
    );
}

#[test]
#[file_serial]
fn should_bring_a_visit_back_to_its_checkpoint() {
    let runtime = test_runtime();
    let layout = two_visit_layout();
    let mut stack = two_visit_stack(&layout);
    write_sliding_visit(&runtime, &mut stack, 2, 1.0);
    let checkpoint = stack.checkpoint().expect("the stack checkpoints");
    write_sliding_visit(&runtime, &mut stack, 3, 7.0);
    assert_eq!(sliding_visit_reading(&stack), (5, 7.0));
    stack
        .restore_checkpoint(checkpoint)
        .expect("the checkpoint restores");
    assert_eq!(sliding_visit_reading(&stack), (2, 1.0));
}

#[test]
#[file_serial]
fn should_refuse_to_put_visit_state_into_a_prompt_block() {
    let runtime = test_runtime();
    let layout = two_visit_layout();
    let mut stack = two_visit_stack(&layout);
    write_sliding_visit(&runtime, &mut stack, 2, 1.0);
    let Err(refusal) = stack.extract_astro_ssd_prompt_cache_kv_block_tensors(&runtime, 0, 2, 2)
    else {
        panic!("a block that would leave out visit state must be refused");
    };
    assert!(refusal.to_string().contains("visit state"), "{refusal}");
}

#[test]
#[file_serial]
fn should_refuse_to_rewind_visit_state_to_a_drafted_row() {
    let _runtime = test_runtime();
    let layout = two_visit_layout();
    let mut stack = two_visit_stack(&layout);
    let refusal = stack
        .rewind_to_kept_row_boundary(&mut HashMap::new(), 0)
        .expect_err("visit state cannot be rewound");
    assert!(refusal.to_string().contains("visit state"), "{refusal}");
}

#[test]
#[file_serial]
fn should_refuse_a_visit_that_lacks_a_convolution_window() {
    let _runtime = test_runtime();
    let short_visit = AstroDecoderStateCacheLayout::new(vec![full_visit_layout(3)]);
    let stack_was_built = match short_visit {
        Ok(layout) => {
            RequestDecoderStateStack::empty_from_astro_decoder_state_cache_layout(&layout).is_ok()
        }
        Err(_) => false,
    };
    assert!(
        !stack_was_built,
        "a visit with three windows must be refused"
    );
}
