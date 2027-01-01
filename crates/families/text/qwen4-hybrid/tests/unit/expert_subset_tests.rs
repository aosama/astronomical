//! Direct-MLX contracts for selecting an expert subset out of a stacked page:
//! the subset keeps each representation's arrays and metadata, follows the
//! requested slot order, and rejects slots outside the page.

use engine_core::expert_paging::ExpertWeightPage;
use mlx_bridge::{MlxArray, MlxDtype};
use qwen4_hybrid::qwen3_5_core::model_math::decoder_layer_weights::Qwen3_5AffineWeights;
use qwen4_hybrid::qwen3_5_text::expert_streaming::expert_pager::Qwen3_5PagedExpertWeights;
use runtime_integration::{MlxMemoryLimits, MlxRuntime};
use serial_test::file_serial;

const PAGE_EXPERT_COUNT: usize = 4;
const OUTPUT_ROWS: usize = 2;
const PACKED_WORDS_PER_ROW: usize = 8;
const SCALE_GROUPS_PER_ROW: usize = 1;
const FOUR_BIT_WIDTH: i32 = 4;
const EIGHT_BIT_WIDTH: i32 = 8;
const GROUP_SIZE: i32 = 64;

fn test_runtime() -> MlxRuntime {
    MlxRuntime::initialize(
        MlxMemoryLimits::new(512 * 1024 * 1024, 512 * 1024 * 1024)
            .expect("the expert subset test memory limits should be valid"),
    )
    .expect("the direct MLX runtime should initialize")
}

/// One packed affine projection whose every word encodes its own expert and
/// row, tagged so the gate, up, and down pages carry distinct values.
fn tagged_affine_projection(
    runtime: &MlxRuntime,
    projection_tag: u32,
    quantization_bits: i32,
) -> Qwen3_5AffineWeights {
    let packed_words: Vec<u32> = (0..PAGE_EXPERT_COUNT * OUTPUT_ROWS * PACKED_WORDS_PER_ROW)
        .map(|word_index| projection_tag * 1_000 + word_index as u32)
        .collect();
    let packed_weight = MlxArray::from_u32(
        &packed_words,
        &[
            PAGE_EXPERT_COUNT as i32,
            OUTPUT_ROWS as i32,
            PACKED_WORDS_PER_ROW as i32,
        ],
    )
    .expect("the packed test page should upload");
    let scale_values: Vec<f32> = (0..PAGE_EXPERT_COUNT * OUTPUT_ROWS * SCALE_GROUPS_PER_ROW)
        .map(|group_index| projection_tag as f32 + group_index as f32 / 8.0)
        .collect();
    let scales_shape = [
        PAGE_EXPERT_COUNT as i32,
        OUTPUT_ROWS as i32,
        SCALE_GROUPS_PER_ROW as i32,
    ];
    let quantization_scales = runtime
        .astype(
            &runtime
                .array_from_f32(&scale_values, &scales_shape)
                .expect("the affine scales should upload"),
            MlxDtype::BFloat16,
        )
        .expect("the affine scales should convert to bfloat16");
    let quantization_biases = runtime
        .zeros(&scales_shape, MlxDtype::BFloat16)
        .expect("the affine biases should allocate");
    Qwen3_5AffineWeights::Quantized {
        packed_weight,
        quantization_scales,
        quantization_biases,
        quantization_bits,
        quantization_group_size: GROUP_SIZE,
    }
}

/// A packed affine page whose every word encodes its own expert and row.
fn packed_affine_page(runtime: &MlxRuntime, quantization_bits: i32) -> Qwen3_5PagedExpertWeights {
    Qwen3_5PagedExpertWeights {
        gate_projection: tagged_affine_projection(runtime, 1, quantization_bits),
        up_projection: tagged_affine_projection(runtime, 2, quantization_bits),
        down_projection: tagged_affine_projection(runtime, 3, quantization_bits),
        single_expert_views: std::rc::Rc::new(std::cell::OnceCell::new()),
    }
}

fn packed_words_of(projection: &Qwen3_5AffineWeights) -> (Vec<u32>, i32) {
    match projection {
        Qwen3_5AffineWeights::Quantized {
            packed_weight,
            quantization_bits,
            ..
        } => (
            packed_weight
                .to_vec_u32()
                .expect("the packed words should read back"),
            *quantization_bits,
        ),
        other => panic!("the subset must keep the packed affine representation, got {other:?}"),
    }
}

fn assert_matching_pages_concatenate_in_retained_then_appended_order(
    runtime: &MlxRuntime,
    page: &Qwen3_5PagedExpertWeights,
) {
    let expert_word_count = OUTPUT_ROWS * PACKED_WORDS_PER_ROW;
    let (page_down_words, _) = packed_words_of(&page.down_projection);
    let (page_gate_words, _) = packed_words_of(&page.gate_projection);

    let first_half = page.select_experts(runtime, &[0, 1]).expect("first half");
    let second_half = page.select_experts(runtime, &[2, 3]).expect("second half");
    let full_concatenated = first_half
        .concatenate_expert_pages(runtime, &second_half)
        .expect("halves sharing representation should concatenate");
    assert_eq!(
        packed_words_of(&full_concatenated.down_projection).0,
        page_down_words
    );
    assert_eq!(
        full_concatenated.resident_payload_byte_count(),
        page.resident_payload_byte_count()
    );

    let single_retained = page.select_experts(runtime, &[0]).expect("single retained");
    let single_miss = page.select_experts(runtime, &[3]).expect("single miss");
    let pair_concatenated = single_retained
        .concatenate_expert_pages(runtime, &single_miss)
        .expect("single retained and single missing expert should concatenate");
    let pair_words = packed_words_of(&pair_concatenated.gate_projection).0;
    assert_eq!(pair_concatenated.gate_projection.expert_count(), 2);
    assert_eq!(
        &pair_words[..expert_word_count],
        &page_gate_words[..expert_word_count]
    );
    assert_eq!(
        &pair_words[expert_word_count..],
        &page_gate_words[3 * expert_word_count..4 * expert_word_count]
    );
}

#[test]
#[file_serial]
fn should_select_ordered_single_or_full_expert_subsets_and_concatenate_matching_pages() {
    let runtime = test_runtime();
    let page = packed_affine_page(&runtime, FOUR_BIT_WIDTH);
    let expert_word_count = OUTPUT_ROWS * PACKED_WORDS_PER_ROW;

    let subset = page
        .select_experts(&runtime, &[3, 1])
        .expect("two ordered experts should select");
    let (subset_words, quantization_bits) = packed_words_of(&subset.down_projection);
    let (page_down_words, _) = packed_words_of(&page.down_projection);
    assert_eq!(quantization_bits, FOUR_BIT_WIDTH);
    assert_eq!(subset.gate_projection.expert_count(), 2);
    assert_eq!(
        &subset_words[..expert_word_count],
        &page_down_words[3 * expert_word_count..4 * expert_word_count]
    );
    assert_eq!(
        &subset_words[expert_word_count..],
        &page_down_words[expert_word_count..2 * expert_word_count]
    );
    assert_eq!(
        subset.resident_payload_byte_count(),
        page.resident_payload_byte_count() / 2
    );

    let single_retained = page
        .select_experts(&runtime, &[0])
        .expect("one expert should select");
    assert_eq!(single_retained.up_projection.expert_count(), 1);
    let whole_selection = page
        .select_experts(&runtime, &[0, 1, 2, 3])
        .expect("every expert should select");
    assert_eq!(
        packed_words_of(&whole_selection.gate_projection).0,
        packed_words_of(&page.gate_projection).0
    );

    assert_matching_pages_concatenate_in_retained_then_appended_order(&runtime, &page);
}

#[test]
#[file_serial]
fn should_reject_empty_or_out_of_range_selections_and_mismatched_page_concatenations() {
    let runtime = test_runtime();
    let page = packed_affine_page(&runtime, FOUR_BIT_WIDTH);

    let out_of_bounds_error = page
        .select_experts(&runtime, &[1, PAGE_EXPERT_COUNT])
        .expect_err("a slot past the expert axis cannot be gathered");
    assert!(out_of_bounds_error.to_string().contains("outside a page"));

    let empty_selection_error = page
        .select_experts(&runtime, &[])
        .expect_err("an empty subset has no page to build");
    assert!(
        empty_selection_error
            .to_string()
            .contains("at least one page slot")
    );

    let wider_affine = packed_affine_page(&runtime, EIGHT_BIT_WIDTH);
    let width_refusal = page
        .concatenate_expert_pages(&runtime, &wider_affine)
        .expect_err("different quantization widths cannot share one expert axis");
    assert!(
        width_refusal
            .to_string()
            .contains("quantization representation")
    );
}
