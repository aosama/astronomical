use engine_core::astro_ssd_prompt_cache::block_causal_input::AstroSsdPromptCacheBlockCausalInput;

use super::{VisualBlockCausalInputPlanError, plan_visual_block_causal_inputs};

const IMAGE: u32 = 9;
const FAMILY: &[u8] = b"family-one";

/// Two text tokens, three image tokens, three text tokens: blocks of four
/// put the picture's rows in the first block and the second.
fn prompt_with_a_picture() -> Vec<u32> {
    vec![1, 2, IMAGE, IMAGE, IMAGE, 3, 4, 5]
}

#[test]
fn should_give_other_blocks_for_another_picture() {
    let first = plan_visual_block_causal_inputs(
        FAMILY,
        &prompt_with_a_picture(),
        4,
        &[[1; 32]],
        &[3],
        IMAGE,
    )
    .expect("planned");
    let second = plan_visual_block_causal_inputs(
        FAMILY,
        &prompt_with_a_picture(),
        4,
        &[[2; 32]],
        &[3],
        IMAGE,
    )
    .expect("planned");
    assert_eq!(first.block_causal_inputs().len(), 2);
    assert_ne!(
        first.block_causal_inputs()[0],
        second.block_causal_inputs()[0]
    );
    assert_ne!(
        first.block_causal_inputs()[1],
        second.block_causal_inputs()[1]
    );
}

#[test]
fn should_keep_two_families_blocks_apart() {
    let first = plan_visual_block_causal_inputs(
        FAMILY,
        &prompt_with_a_picture(),
        4,
        &[[1; 32]],
        &[3],
        IMAGE,
    )
    .expect("planned");
    let other = plan_visual_block_causal_inputs(
        b"family-two",
        &prompt_with_a_picture(),
        4,
        &[[1; 32]],
        &[3],
        IMAGE,
    )
    .expect("planned");
    assert_ne!(
        first.block_causal_inputs()[0],
        other.block_causal_inputs()[0]
    );
}

#[test]
fn should_leave_a_block_without_picture_rows_empty() {
    let prompt = vec![1, 2, 3, 4, IMAGE, 5];
    let plan = plan_visual_block_causal_inputs(FAMILY, &prompt, 4, &[[1; 32]], &[1], IMAGE)
        .expect("planned");
    assert_eq!(
        plan.block_causal_inputs()[0],
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
    assert_ne!(
        plan.block_causal_inputs()[1],
        AstroSsdPromptCacheBlockCausalInput::empty()
    );
}

#[test]
fn should_refuse_image_tokens_that_do_not_match_the_pictures_rows() {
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
            total_image_row_count: 2
        })
    );
}

#[test]
fn should_accept_inputs_that_pair_up_and_have_rows() {
    let validation = super::validate_visual_identity_inputs(4, &[[1_u8; 32], [2_u8; 32]], &[3, 1]);

    assert_eq!(validation, Ok(()));
}

#[test]
fn should_reject_a_zero_block_token_count() {
    let validation = super::validate_visual_identity_inputs(0, &[], &[]);

    assert_eq!(
        validation,
        Err(super::VisualBlockCausalInputPlanError::ZeroBlockTokenCount)
    );
}

#[test]
fn should_reject_digests_that_do_not_pair_with_row_counts() {
    let validation = super::validate_visual_identity_inputs(4, &[[1_u8; 32]], &[2, 2]);

    assert_eq!(
        validation,
        Err(
            super::VisualBlockCausalInputPlanError::ImageIdentityCountMismatch {
                image_digest_count: 1,
                image_row_count_entry_count: 2,
            }
        )
    );
}

#[test]
fn should_name_the_first_image_that_has_no_rows() {
    let validation = super::validate_visual_identity_inputs(
        4,
        &[[1_u8; 32], [2_u8; 32], [3_u8; 32]],
        &[2, 0, 0],
    );

    assert_eq!(
        validation,
        Err(super::VisualBlockCausalInputPlanError::ZeroImageRows { image_index: 1 })
    );
}

#[test]
fn should_list_image_pad_positions_in_prompt_order() {
    let prompt_tokens = [10, IMAGE, 11, IMAGE, IMAGE];

    assert_eq!(
        super::find_image_pad_token_positions(&prompt_tokens, IMAGE),
        [1, 3, 4]
    );
    assert!(super::find_image_pad_token_positions(&[10, 11], IMAGE).is_empty());
    assert!(super::find_image_pad_token_positions(&[], IMAGE).is_empty());
}

#[test]
fn should_sum_image_row_counts_and_refuse_an_overflowing_sum() {
    assert_eq!(super::sum_image_row_counts(&[3, 4, 5]), Ok(12));
    assert_eq!(super::sum_image_row_counts(&[]), Ok(0));
    assert_eq!(
        super::sum_image_row_counts(&[usize::MAX, 1]),
        Err(super::VisualBlockCausalInputPlanError::ImageRowCountOverflow)
    );
}

#[test]
fn should_accept_adjacent_pad_positions_and_a_single_pad_row() {
    assert_eq!(
        super::ensure_contiguous_image_pad_rows(&[5, 6, 7], 0),
        Ok(())
    );
    assert_eq!(super::ensure_contiguous_image_pad_rows(&[5], 0), Ok(()));
}

#[test]
fn should_reject_pad_positions_with_a_gap_and_name_the_image() {
    assert_eq!(
        super::ensure_contiguous_image_pad_rows(&[5, 6, 8], 2),
        Err(super::VisualBlockCausalInputPlanError::NoncontiguousImagePadRows { image_index: 2 })
    );
}

#[test]
fn should_keep_an_image_that_fits_inside_one_block_as_one_segment() {
    let mut block_segments = vec![Vec::new(); 2];

    super::push_image_block_segments(&mut block_segments, [4_u8; 32], 1, 2, 4);

    assert_eq!(
        block_segments[0],
        [super::VisualBlockSegment {
            image_sha256_digest: [4_u8; 32],
            block_token_offset: 1,
            image_row_start: 0,
            row_count: 2,
        }]
    );
    assert!(block_segments[1].is_empty());
}

#[test]
fn should_cut_an_image_at_every_block_boundary_it_crosses() {
    let mut block_segments = vec![Vec::new(); 3];

    super::push_image_block_segments(&mut block_segments, [5_u8; 32], 3, 7, 4);

    let segment_geometry = block_segments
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
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        segment_geometry,
        [vec![(3, 0, 1)], vec![(0, 1, 4)], vec![(0, 5, 2)]]
    );
}

#[test]
fn should_start_a_segment_at_offset_zero_when_an_image_begins_on_a_block_boundary() {
    let mut block_segments = vec![Vec::new(); 2];

    super::push_image_block_segments(&mut block_segments, [6_u8; 32], 4, 4, 4);

    assert!(block_segments[0].is_empty());
    assert_eq!(block_segments[1].len(), 1);
    assert_eq!(block_segments[1][0].block_token_offset, 0);
    assert_eq!(block_segments[1][0].row_count, 4);
}

#[test]
fn should_match_the_previous_turns_prefix_causal_input_when_a_second_image_is_appended_in_the_same_block()
 {
    let turn_1_prompt = vec![1, 2, IMAGE, IMAGE, 3, 4];
    let turn_2_prompt = vec![1, 2, IMAGE, IMAGE, 3, 4, 5, IMAGE, IMAGE, 6];
    let turn_1_plan =
        plan_visual_block_causal_inputs(FAMILY, &turn_1_prompt, 16, &[[1; 32]], &[2], IMAGE)
            .expect("turn 1 planned");
    let turn_2_plan = plan_visual_block_causal_inputs(
        FAMILY,
        &turn_2_prompt,
        16,
        &[[1; 32], [2; 32]],
        &[2, 2],
        IMAGE,
    )
    .expect("turn 2 planned");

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
