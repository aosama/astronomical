use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;

use super::{
    VisualBlockCausalInputPlanError, VisualBlockSegment, ensure_contiguous_image_pad_rows,
    find_image_pad_token_positions, plan_visual_block_causal_inputs, push_image_block_segments,
    sum_image_row_counts, validate_visual_identity_inputs,
};

const IMAGE: u32 = 9;
const FAMILY: &[u8] = b"family-one";

/// Two text tokens, three image tokens, three text tokens: blocks of four
/// put the picture's rows in the first block and the second.
fn prompt_with_a_picture() -> Vec<u32> {
    vec![1, 2, IMAGE, IMAGE, IMAGE, 3, 4, 5]
}

#[test]
fn should_isolate_visual_block_causal_inputs_by_digest_family_and_pure_text_blocks() {
    let first_picture = plan_visual_block_causal_inputs(
        FAMILY,
        &prompt_with_a_picture(),
        4,
        &[[1; 32]],
        &[3],
        IMAGE,
    )
    .expect("first picture plan");
    let second_picture = plan_visual_block_causal_inputs(
        FAMILY,
        &prompt_with_a_picture(),
        4,
        &[[2; 32]],
        &[3],
        IMAGE,
    )
    .expect("second picture plan");
    let other_family = plan_visual_block_causal_inputs(
        b"family-two",
        &prompt_with_a_picture(),
        4,
        &[[1; 32]],
        &[3],
        IMAGE,
    )
    .expect("other family plan");
    assert_eq!(first_picture.block_causal_inputs().len(), 2);
    assert_ne!(
        first_picture.block_causal_inputs()[0],
        second_picture.block_causal_inputs()[0]
    );
    assert_ne!(
        first_picture.block_causal_inputs()[1],
        second_picture.block_causal_inputs()[1]
    );
    assert_ne!(
        first_picture.block_causal_inputs()[0],
        other_family.block_causal_inputs()[0]
    );

    let trailing_image_plan = plan_visual_block_causal_inputs(
        FAMILY,
        &[1, 2, 3, 4, IMAGE, 5],
        4,
        &[[1; 32]],
        &[1],
        IMAGE,
    )
    .expect("trailing image plan");
    assert_eq!(
        trailing_image_plan.block_causal_inputs()[0],
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
    assert_ne!(
        trailing_image_plan.block_causal_inputs()[1],
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
}

#[test]
fn should_preserve_prefix_causal_input_when_a_second_image_is_appended_in_the_same_block() {
    let turn_1_plan = plan_visual_block_causal_inputs(
        FAMILY,
        &[1, 2, IMAGE, IMAGE, 3, 4],
        16,
        &[[1; 32]],
        &[2],
        IMAGE,
    )
    .expect("turn 1");
    let turn_2_plan = plan_visual_block_causal_inputs(
        FAMILY,
        &[1, 2, IMAGE, IMAGE, 3, 4, 5, IMAGE, IMAGE, 6],
        16,
        &[[1; 32], [2; 32]],
        &[2, 2],
        IMAGE,
    )
    .expect("turn 2");
    assert_ne!(
        turn_1_plan.block_causal_inputs()[0],
        turn_2_plan.block_causal_inputs()[0]
    );
    assert_eq!(
        turn_2_plan.block_causal_inputs()[0].for_prefix_token_count(5),
        turn_1_plan.block_causal_inputs()[0]
    );
    assert_eq!(
        turn_2_plan.block_causal_inputs()[0].for_prefix_token_count(2),
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
}

#[test]
fn should_validate_visual_identity_inputs_pad_positions_row_sums_and_contiguity() {
    assert_eq!(
        validate_visual_identity_inputs(4, &[[1_u8; 32], [2_u8; 32]], &[3, 1]),
        Ok(())
    );
    assert_eq!(
        validate_visual_identity_inputs(0, &[], &[]),
        Err(VisualBlockCausalInputPlanError::ZeroBlockTokenCount)
    );
    assert_eq!(
        validate_visual_identity_inputs(4, &[[1_u8; 32]], &[2, 2]),
        Err(
            VisualBlockCausalInputPlanError::ImageIdentityCountMismatch {
                image_digest_count: 1,
                image_row_count_entry_count: 2,
            }
        )
    );
    assert_eq!(
        validate_visual_identity_inputs(4, &[[1_u8; 32], [2_u8; 32], [3_u8; 32]], &[2, 0, 0]),
        Err(VisualBlockCausalInputPlanError::ZeroImageRows { image_index: 1 })
    );
    assert_eq!(
        plan_visual_block_causal_inputs(
            FAMILY,
            &prompt_with_a_picture(),
            4,
            &[[1; 32]],
            &[2],
            IMAGE
        )
        .err(),
        Some(VisualBlockCausalInputPlanError::ImagePadCountMismatch {
            image_pad_token_count: 3,
            total_image_row_count: 2,
        })
    );

    assert_eq!(
        find_image_pad_token_positions(&[10, IMAGE, 11, IMAGE, IMAGE], IMAGE),
        [1, 3, 4]
    );
    assert!(find_image_pad_token_positions(&[10, 11], IMAGE).is_empty());
    assert!(find_image_pad_token_positions(&[], IMAGE).is_empty());

    assert_eq!(sum_image_row_counts(&[3, 4, 5]), Ok(12));
    assert_eq!(sum_image_row_counts(&[]), Ok(0));
    assert_eq!(
        sum_image_row_counts(&[usize::MAX, 1]),
        Err(VisualBlockCausalInputPlanError::ImageRowCountOverflow)
    );

    assert_eq!(ensure_contiguous_image_pad_rows(&[5, 6, 7], 0), Ok(()));
    assert_eq!(ensure_contiguous_image_pad_rows(&[5], 0), Ok(()));
    assert_eq!(
        ensure_contiguous_image_pad_rows(&[5, 6, 8], 2),
        Err(VisualBlockCausalInputPlanError::NoncontiguousImagePadRows { image_index: 2 })
    );
}

#[test]
fn should_segment_images_within_single_blocks_on_boundaries_and_across_multiple_blocks() {
    let mut single_block_segments = vec![Vec::new(); 2];
    push_image_block_segments(&mut single_block_segments, [4_u8; 32], 1, 2, 4);
    assert_eq!(
        single_block_segments[0],
        [VisualBlockSegment {
            image_sha256_digest: [4_u8; 32],
            block_token_offset: 1,
            image_row_start: 0,
            row_count: 2,
        }]
    );
    assert!(single_block_segments[1].is_empty());

    let mut boundary_start_segments = vec![Vec::new(); 2];
    push_image_block_segments(&mut boundary_start_segments, [6_u8; 32], 4, 4, 4);
    assert!(boundary_start_segments[0].is_empty());
    assert_eq!(boundary_start_segments[1].len(), 1);
    assert_eq!(boundary_start_segments[1][0].block_token_offset, 0);
    assert_eq!(boundary_start_segments[1][0].row_count, 4);

    let mut spanning_segments = vec![Vec::new(); 3];
    push_image_block_segments(&mut spanning_segments, [5_u8; 32], 3, 7, 4);
    let spanning_geometry: Vec<Vec<(usize, usize, usize)>> = spanning_segments
        .iter()
        .map(|segments| {
            segments
                .iter()
                .map(|segment| {
                    (
                        segment.block_token_offset,
                        segment.image_row_start,
                        segment.row_count,
                    )
                })
                .collect()
        })
        .collect();
    assert_eq!(
        spanning_geometry,
        [vec![(3, 0, 1)], vec![(0, 1, 4)], vec![(0, 5, 2)]]
    );
}
