//! Unit tests for the Qwen-Image-2.1 text-conditioning packaging pipeline.
//!
//! The oracle fixture (`tests/fixtures/qwen_image_21/conditioning_oracle.json`) records
//! the raw tokenized template ids + attention masks captured from the real
//! `mlx-community/Qwen-Image-2.1-MLX-4bit` processor tokenizer, alongside the reference
//! pipeline's packaged outputs. These tests feed the raw ids/mask through
//! [`build_prompt_conditioning`] and require the packaged `(B, L)` outputs to match the
//! reference element-for-element.

use super::*;
use serde_json::Value;
use std::num::NonZeroUsize;
use std::sync::OnceLock;

const ORACLE_FIXTURE_JSON: &str = test_harness::fixtures::QWEN_IMAGE_21_CONDITIONING_ORACLE_JSON;

struct OracleCase {
    raw_input_ids: Vec<Vec<u32>>,
    raw_attention_mask: Vec<Vec<u32>>,
    expected_condition_ids: Vec<Vec<u32>>,
    expected_attention_mask: Vec<Vec<u8>>,
    expected_image_pad_mask: Vec<Vec<u8>>,
}

struct OracleFixture {
    drop_idx: usize,
    image_pad_token_id: u32,
    pad_token_id: u32,
    t2i: OracleCase,
    ti2i: OracleCase,
}

fn u32_rows(json_node: &Value, field: &str) -> Vec<Vec<u32>> {
    json_node[field]
        .as_array()
        .unwrap_or_else(|| panic!("oracle fixture {field} must be an array"))
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap_or_else(|| panic!("oracle fixture {field} rows must be arrays"))
                .iter()
                .map(|element| {
                    element.as_u64().unwrap_or_else(|| {
                        panic!("oracle fixture {field} must hold unsigned integers")
                    }) as u32
                })
                .collect()
        })
        .collect()
}

fn u8_rows(json_node: &Value, field: &str) -> Vec<Vec<u8>> {
    u32_rows(json_node, field)
        .into_iter()
        .map(|row| row.into_iter().map(|element| element as u8).collect())
        .collect()
}

fn oracle_case(json_node: &Value, name: &str) -> OracleCase {
    let parsed_case = OracleCase {
        raw_input_ids: u32_rows(json_node, "raw_input_ids"),
        raw_attention_mask: u32_rows(json_node, "raw_attention_mask"),
        expected_condition_ids: u32_rows(json_node, "expected_condition_ids"),
        expected_attention_mask: u8_rows(json_node, "expected_attention_mask"),
        expected_image_pad_mask: u8_rows(json_node, "expected_image_pad_mask"),
    };
    assert_eq!(
        parsed_case.raw_input_ids.len(),
        parsed_case.raw_attention_mask.len(),
        "{name}: oracle raw ids and masks must have equal batch length"
    );
    assert_eq!(
        parsed_case.expected_condition_ids.len(),
        parsed_case.expected_attention_mask.len(),
        "{name}: oracle expected ids and masks must have equal batch length"
    );
    assert_eq!(
        parsed_case.expected_condition_ids.len(),
        parsed_case.expected_image_pad_mask.len(),
        "{name}: oracle expected ids and image-pad masks must have equal batch length"
    );
    parsed_case
}

fn oracle_fixture() -> &'static OracleFixture {
    static FIXTURE: OnceLock<OracleFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let fixture_json: Value = serde_json::from_str(ORACLE_FIXTURE_JSON)
            .expect("the oracle conditioning fixture must parse as JSON");
        OracleFixture {
            drop_idx: fixture_json["drop_idx"]
                .as_u64()
                .expect("drop_idx must be unsigned") as usize,
            image_pad_token_id: fixture_json["image_pad_token_id"]
                .as_u64()
                .expect("image_pad_token_id must be unsigned")
                as u32,
            pad_token_id: fixture_json["pad_token_id"]
                .as_u64()
                .expect("pad_token_id must be unsigned") as u32,
            t2i: oracle_case(&fixture_json["t2i"], "t2i"),
            ti2i: oracle_case(&fixture_json["ti2i"], "ti2i"),
        }
    })
}

fn assert_matches_reference(output: &PromptConditioningOutput, expected: &OracleCase, case: &str) {
    assert_eq!(
        output.condition_ids, expected.expected_condition_ids,
        "{case}: condition ids must match the oracle exactly"
    );
    assert_eq!(
        output.encoder_attention_mask, expected.expected_attention_mask,
        "{case}: encoder attention mask must match the oracle exactly"
    );
    assert_eq!(
        output.image_pad_mask, expected.expected_image_pad_mask,
        "{case}: image-pad mask must match the oracle exactly"
    );
    assert_eq!(output.seq_len(), expected.expected_condition_ids[0].len());
}

fn expected_image_block(image_number: usize) -> String {
    format!(
        "\u{3c}image{image_number}\u{3e}{}{}{}",
        special_tokens::VISION_START,
        special_tokens::IMAGE_PAD,
        special_tokens::VISION_END
    )
}

#[test]
fn should_match_oracle_t2i_packaging_system_drop_and_encoder_masks() {
    let fixture = oracle_fixture();
    let t2i_output = build_prompt_conditioning(
        &fixture.t2i.raw_input_ids,
        &fixture.t2i.raw_attention_mask,
        fixture.drop_idx,
        fixture.image_pad_token_id,
    )
    .expect("the oracle T2I batch must package successfully");
    assert_matches_reference(&t2i_output, &fixture.t2i, "t2i");

    for (sample_position, sample_ids) in t2i_output.condition_ids.iter().enumerate() {
        let encoder_mask = &t2i_output.encoder_attention_mask[sample_position];
        // After dropping the system block, the first kept token must be `<|im_start|>` (151644).
        let first_valid_token = sample_ids
            .iter()
            .zip(encoder_mask.iter())
            .find(|(_, mask_flag)| **mask_flag == 1)
            .map(|(&token_id, _)| token_id)
            .expect("every T2I sample keeps at least one valid token");
        assert_eq!(first_valid_token, 151_644);

        let raw_valid_count = fixture.t2i.raw_attention_mask[sample_position]
            .iter()
            .filter(|&&mask_entry| mask_entry > 0)
            .count();
        let kept_length = raw_valid_count - fixture.drop_idx;
        assert!(encoder_mask.iter().take(kept_length).all(|&flag| flag == 1));
        assert!(encoder_mask.iter().skip(kept_length).all(|&flag| flag == 0));
    }
}

#[test]
fn should_match_oracle_ti2i_packaging_image_pad_slots_and_raw_left_padding() {
    let fixture = oracle_fixture();
    for (case_name, case) in [("t2i", &fixture.t2i), ("ti2i", &fixture.ti2i)] {
        for (ids_row, mask_row) in case.raw_input_ids.iter().zip(&case.raw_attention_mask) {
            for (&token_id, &mask_entry) in ids_row.iter().zip(mask_row) {
                if mask_entry == 0 {
                    assert_eq!(token_id, fixture.pad_token_id, "{case_name} pad mismatch");
                }
            }
        }
    }

    let ti2i_output = build_prompt_conditioning(
        &fixture.ti2i.raw_input_ids,
        &fixture.ti2i.raw_attention_mask,
        fixture.drop_idx,
        fixture.image_pad_token_id,
    )
    .expect("the oracle ti2i batch must package successfully");
    assert_matches_reference(&ti2i_output, &fixture.ti2i, "ti2i");

    for (sample_position, image_mask) in ti2i_output.image_pad_mask.iter().enumerate() {
        let marked_positions: Vec<usize> = image_mask
            .iter()
            .enumerate()
            .filter(|(_, mask_flag)| **mask_flag == 1)
            .map(|(position, _)| position)
            .collect();
        assert_eq!(marked_positions.len(), 1);
        assert_eq!(
            ti2i_output.condition_ids[sample_position][marked_positions[0]],
            fixture.image_pad_token_id
        );
    }
}

#[test]
fn should_render_t2i_and_ti2i_templates_with_literal_brackets_and_empty_prompt_space() {
    // Guard against HTML-entity (`&lt;`) corruption that silently tokenizes into subword garbage.
    for token in [
        special_tokens::IM_START,
        special_tokens::IM_END,
        special_tokens::IMAGE_PAD,
        special_tokens::VISION_START,
        special_tokens::VISION_END,
    ] {
        let token_bytes = token.as_bytes();
        assert_eq!(token_bytes[0], 0x3C);
        assert_eq!(token_bytes[token_bytes.len() - 1], 0x3E);
        assert!(!token.contains('&'));
    }

    assert_eq!(normalize_empty_prompt(""), " ");
    assert_eq!(normalize_empty_prompt(" "), " ");
    assert_eq!(normalize_empty_prompt("Romeo"), "Romeo");
    assert!(render_t2i_prompt_template("").contains(&format!(
        "{}user\n {}",
        special_tokens::IM_START,
        special_tokens::IM_END
    )));

    let t2i_rendered = render_t2i_prompt_template("Romeo");
    assert!(t2i_rendered.starts_with(&format!("{}system\n", special_tokens::IM_START)));
    assert!(t2i_rendered.contains(QWEN_IMAGE_21_SYS_PROMPT));
    assert!(t2i_rendered.contains(&format!(
        "{}user\nRomeo{}",
        special_tokens::IM_START,
        special_tokens::IM_END
    )));
    assert!(t2i_rendered.ends_with(&format!("{}assistant\n", special_tokens::IM_START)));
    assert_eq!(t2i_rendered.matches(special_tokens::IM_START).count(), 3);
    assert_eq!(t2i_rendered.matches(special_tokens::IM_END).count(), 2);
    assert!(!t2i_rendered.contains('&'));

    let single_ti2i = render_ti2i_prompt_template("Juliet");
    assert!(single_ti2i.contains(&format!(
        "{}user\n{}Juliet",
        special_tokens::IM_START,
        expected_image_block(1)
    )));
    assert!(!single_ti2i.contains('&'));

    let three_images = render_ti2i_prompt_template_with_image_count(
        "Juliet",
        NonZeroUsize::new(3).expect("3 is non-zero"),
    );
    let expected_three = format!(
        "{}user\n{} {} {}Juliet",
        special_tokens::IM_START,
        expected_image_block(1),
        expected_image_block(2),
        expected_image_block(3)
    );
    assert!(three_images.contains(&expected_three));
    assert_eq!(three_images.matches(special_tokens::IMAGE_PAD).count(), 3);
}

#[test]
fn should_handle_boundary_conditioning_batches_and_reject_mismatched_or_overdropped_inputs() {
    let empty_output = build_prompt_conditioning(&[], &[], 0, 0).expect("empty batch is valid");
    assert_eq!(empty_output.batch_size(), 0);
    assert_eq!(empty_output.seq_len(), 0);

    // Dropping every valid token of a sample produces an all-padding row.
    let exact_drop = build_prompt_conditioning(
        &[vec![7, 8, 9], vec![1, 2, 3, 4]],
        &[vec![1, 1, 1], vec![1, 1, 1, 1]],
        3,
        0,
    )
    .expect("drop_idx equal to valid count is allowed");
    assert_eq!(exact_drop.seq_len(), 1);
    assert_eq!(exact_drop.condition_ids, vec![vec![0], vec![4]]);
    assert_eq!(exact_drop.encoder_attention_mask, vec![vec![0], vec![1]]);
    assert_eq!(exact_drop.image_pad_mask, vec![vec![0], vec![0]]);

    assert!(matches!(
        build_prompt_conditioning(&[vec![1]], &[], 0, 0),
        Err(TextConditioningError::InputMaskLengthMismatch)
    ));
    assert!(matches!(
        build_prompt_conditioning(&[vec![1, 2]], &[vec![1, 0, 1]], 0, 0),
        Err(TextConditioningError::SampleLengthMismatch)
    ));
    assert!(matches!(
        build_prompt_conditioning(&[vec![1, 2, 3, 4]], &[vec![1, 1, 1, 1]], 5, 0),
        Err(TextConditioningError::DropIndexExceedsValidCount {
            sample_index: 0,
            valid_count: 4,
            drop_idx: 5,
        })
    ));
}
